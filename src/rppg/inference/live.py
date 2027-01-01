"""Live heart rate: camera, face tracking, buffer and HR logic. No window code (see scripts/live_webcam.py).

Three threads share one lock:

  camera  reads every frame and notes its time at once
  face    finds the face, waits 15 frames for the smoothing, keeps only the 36x36 crop
  HR      calculates rolling readings, or processes one fixed --measure capture after it ends

Preprocessing, models and post-processing are imported from the recorded-video pipeline. What is new here is
only what a live program needs: following the face without knowing the future, repairing arrival times, and
deciding when a reading may be shown. A fixed capture is sent to the predictor once. Pictures stay in memory
and are never written to disk.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy import ndimage

from rppg.eval.postprocess import to_pulse

from .postprocess import AGREE_BPM
from .predictor import Result
from .preprocess import (BOX_SCALE, GAP_S, MAX_JUMP, MAX_MISSED, SIZE_RATIO, SMOOTH_FRAMES, TRAIN_FPS, FaceVideo,
                         crop_one, detect_faces, gamma_correct_crops, gamma_lookup_table, load_detector,
                         match_frame_rate, measured_fps, split_at_gaps, to_model_input, track_face)

# camera
CAMERA_SIZE = (640, 480)        # pixels, requested
CAMERA_FPS = 30                 # requested; the real rate is always measured
CAMERA_SILENT_S = 2.0           # no picture for this long = the camera has failed
FPS_SPAN_S = 3.0                # the shown frame rate is measured over this time
GAMMA_DEFAULT = 0.8             # experimental brightening; use 1.0 to disable

# face
HALF_SMOOTH = SMOOTH_FRAMES // 2        # frames needed on each side of the running median
FACE_LOST_S = 1.0               # longer without a face: start again
SKIP_BACKLOG = 3                # frames waiting; above this, detection is skipped on some frames
MAX_SKIPS = 3                   # frames in a row without detection
BOX_HISTORY = 300               # frames of box positions kept for the interpolation
MAX_QUEUE_BYTES = 600_000_000   # stop with an error above this. Frames are never dropped silently

# heart rate
BUFFER_S = 60.0                 # crops kept
FINAL_MARGIN_S = 5.0            # kept on top of the --measure time
WINDOW_S = 30.0                 # crops used for one live HR
MIN_MEASURE_S = 30.0            # shortest allowed fixed measurement
MIN_RELIABLE_FOLDS = 5 // 2 + 1 # same strict-majority rule used by overall_hr() for five folds
MIN_UNBROKEN_S = 20.0           # no HR before this much unbroken face data
FAST_UPDATE_S = 2.0             # used if a calculation takes no longer than this ...
SLOW_UPDATE_S = 4.0             # ... otherwise this. Missed updates are skipped
MAX_AGE_S = 20.0                # an older reading is removed from the screen
WAVE_S = 8.0                    # pulse wave shown
TORCH_THREADS = 2               # leaves processor time for the camera and face threads

# recording conditions. A warning never changes the HR, but it stops it from being shown in green
CONDITION_S = 2.0               # conditions are judged in pieces of this length
MOVE_LIMIT = 0.25               # movement of the face centre within one piece, in face widths
EDGE_LIMIT = 0.15               # share of the wanted crop that lies outside the picture
DARK, BRIGHT = 40.0, 225.0      # mean grey level of the face crop, 0-255
MIN_FPS = TRAIN_FPS[0] - 1      # same limit as the warning in predictor.py

WARNINGS = {                    # name: (headline, what to do), most important first
    "movement": ("MOVEMENT, NOT RELIABLE", "Too much movement: sit still"),
    "edge": ("FACE NEAR EDGE, NOT RELIABLE", "Face too near the edge: move to the middle or further back"),
    "dark": ("TOO DARK, NOT RELIABLE", "Too dark: add light on your face"),
    "bright": ("TOO BRIGHT, NOT RELIABLE", "Too bright: reduce the light on your face"),
    "low_fps": ("LOW FPS, NOT RELIABLE", f"Below {MIN_FPS:.0f} fps: add more light"),
}


class LiveError(RuntimeError):
    """Live measuring can't go on. The message is meant for the user."""


class _Stopped(Exception):
    """Raised inside a calculation when the program is closing."""


# ------------------------------------------------------------------ data
@dataclass
class Frame:
    bgr: np.ndarray
    time: float                 # seconds: arrival time, or the file's time in a replay
    arrived: float              # time.perf_counter() when it was read


@dataclass
class Crop:
    """What is kept of one frame."""
    rgb: np.ndarray             # (36, 36, 3) uint8
    time: float
    arrived: float
    accepted: bool              # a detected box was used
    tested: bool                # False: detection was skipped to keep up with the camera
    missed: int                 # frames in a row without the face
    centre: tuple[float, float]
    width: float                # face width, pixels
    outside: float              # share of the wanted crop outside the picture
    frame_size: tuple[int, int]     # (width, height)


@dataclass(frozen=True)
class LowLightConfig:
    enter_threshold: float = 65.0
    exit_threshold: float = 75.0
    history_frames: int = 5
    gamma: float = 0.8
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)

    def __post_init__(self) -> None:
        if (not np.isfinite(self.enter_threshold) or not np.isfinite(self.exit_threshold)
                or not 0 <= self.enter_threshold < self.exit_threshold <= 255):
            raise ValueError("low-light thresholds must satisfy 0 <= enter < exit <= 255")
        if self.history_frames < 1:
            raise ValueError("low-light history_frames must be at least 1")
        if not np.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("low-light gamma must be finite and greater than zero")
        if not np.isfinite(self.clahe_clip_limit) or self.clahe_clip_limit <= 0:
            raise ValueError("CLAHE clip limit must be finite and greater than zero")
        if (len(self.clahe_tile_grid_size) != 2
                or any(not isinstance(size, int) or size < 1 for size in self.clahe_tile_grid_size)):
            raise ValueError("CLAHE tile grid dimensions must be positive integers")


class LowLightState:
    """Hysteresis over a rolling average of original face-ROI RGB means."""

    def __init__(self, config: LowLightConfig):
        self.config = config
        self._brightness: deque[float] = deque(maxlen=config.history_frames)
        self.low_light = False

    @property
    def average_brightness(self) -> float | None:
        if len(self._brightness) < self.config.history_frames:
            return None
        return float(np.mean(self._brightness))

    def observe(self, brightness: float | None) -> None:
        if brightness is None or not np.isfinite(brightness):
            return
        self._brightness.append(float(brightness))
        average = self.average_brightness
        if average is None:
            return
        if not self.low_light and average <= self.config.enter_threshold:
            self.low_light = True
        elif self.low_light and average >= self.config.exit_threshold:
            self.low_light = False


@dataclass(frozen=True)
class LightingStatus:
    mode: str = "NORMAL LIGHT"
    face_roi_brightness: float | None = None
    rolling_brightness: float | None = None
    detector_enhancement_applied: bool = False
    gamma: float | None = None
    clahe_clip_limit: float | None = None
    clahe_tile_grid_size: tuple[int, int] | None = None
    detector_mode: str = "AUTO"


def enhance_detection_image(rgb: np.ndarray, config: LowLightConfig, clahe) -> np.ndarray:
    """Enhance a separate grayscale copy for face detection; never modify the source RGB frame."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corrected = cv2.LUT(gray, gamma_lookup_table(config.gamma))
    enhanced = clahe.apply(corrected)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


@dataclass
class Reading:
    result: Result              # fixed measurements expose the valid five-fold median here
    warnings: list[str]         # keys of WARNINGS seen in the frames that were used
    wave: np.ndarray            # last seconds of the predicted pulse
    fps: float
    seconds: float              # length of the data used
    data_end: float             # perf_counter time of the newest frame used
    calc_s: float
    final: bool = False
    measurement: MeasurementPrediction | None = None
    lighting_status: LightingStatus | None = None

    @property
    def clear(self) -> int:
        return sum(w.trusted for w in self.result.windows)

    @property
    def quality_db(self) -> float | None:
        windows = self.result.windows
        return float(np.median([w.quality_db for w in windows])) if windows else None


@dataclass
class GammaComparison:
    gamma_off: Reading
    gamma_on: Reading


@dataclass
class View:
    """Everything the window has to draw."""
    picture: np.ndarray | None = None
    box: np.ndarray | None = None       # x, y, side, side in picture pixels
    hr: float | None = None
    level: str = "none"                 # "good" (green), "low" (amber) or "none"
    headline: str = ""
    messages: list[str] = field(default_factory=list)
    age: float | None = None            # seconds since the newest frame in the reading
    fps: float = 0.0
    clear: int = 0
    windows: int = 0
    wave: np.ndarray | None = None
    countdown: float | None = None      # seconds until enough data
    final_countdown: float | None = None
    capture_elapsed: float = 0.0
    capture_duration: float | None = None
    measurement: MeasurementPrediction | None = None
    comparison: GammaComparison | None = None
    processing: bool = False
    is_final: bool = False
    error: str = ""
    lighting_status: LightingStatus | None = None


@dataclass
class MeasurementPrediction:
    predicted_hr: float | None = None
    validated_hr: float | None = None
    confidence: str = "none"
    quality_db: float | None = None
    reliable: bool = False
    status: str = "waiting"
    reason: str = ""
    prediction_status: str = "unavailable"
    fold_hr: dict[str, float | None] = field(default_factory=dict)
    fold_valid_count: int = 0
    reliable_fold_count: int = 0
    included_folds: list[str] = field(default_factory=list)
    excluded_folds: dict[str, str] = field(default_factory=dict)
    fold_mean_hr: float | None = None
    fold_median_hr: float | None = None
    fold_std_hr: float | None = None
    fold_agreement: int | None = None
    fold_count: int = 0
    fold_agreement_center: float | None = None
    valid_segments: int = 0
    camera_fps: float | None = None
    face_detected_pct: float | None = None
    detection_tested_pct: float | None = None
    mean_luma: float | None = None
    luma_variation: float | None = None
    edge_crop_pct: float | None = None
    max_face_movement: float | None = None

    @property
    def quality_status(self) -> str:
        return "Reliable" if self.reliable else "Low Confidence / Not Validated"


@dataclass
class Stats:
    """Can the computer keep up?"""
    frames: int = 0
    crops: int = 0
    camera_fps: float = 0.0             # frames per second of real time
    max_waiting: int = 0
    mean_waiting: float = 0.0
    skipped_share: float = 0.0          # frames cropped without their own face detection
    calc_s: list[float] = field(default_factory=list)


# ------------------------------------------------------------------ frame sources
class CameraSource:
    """The webcam. Opened and closed by the camera thread."""
    paced = True

    def __init__(self, index: int = 0):
        self.index, self.cap = index, None

    def open(self, stop: threading.Event) -> None:
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        if not self.cap.isOpened():
            raise LiveError(self._closed_message())
        self._last, self._any = time.perf_counter(), False

    def _closed_message(self) -> str:
        return f"Camera {self.index} did not open. Close Teams, Zoom or the Camera app, then start again."

    def read(self, stop: threading.Event) -> Frame | None:
        """Next frame, or None when stopping."""
        while not stop.is_set():
            ok, bgr = self.cap.read()
            now = time.perf_counter()
            if ok:
                self._last, self._any = now, True
                return Frame(bgr, now, now)
            if now - self._last > CAMERA_SILENT_S:
                raise LiveError("The camera stopped sending pictures." if self._any else self._closed_message())
            stop.wait(0.01)
        return None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class ReplaySource:
    """A recorded video, played at its own speed with the file's frame times."""
    paced = True

    def __init__(self, path: Path):
        self.path, self.cap = Path(path), None

    def open(self, stop: threading.Event) -> None:
        self._even = not self._has_times(stop)
        self.cap = self._capture()
        self._fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        if self._even and not (np.isfinite(self._fps) and self._fps > 0):
            raise LiveError("The file says neither its frame times nor its frame rate.")
        self._count, self._first = 0, None

    def _capture(self) -> "cv2.VideoCapture":
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise LiveError(f"Could not open the video: {self.path}")
        return cap

    def _has_times(self, stop: threading.Event) -> bool:
        """Same rule as read_faces(): the stored times are used only if every one is later than the one before."""
        cap, times = self._capture(), []
        while not stop.is_set() and cap.grab():
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        cap.release()
        if stop.is_set():
            raise _Stopped
        if not times:
            raise LiveError(f"The video has no readable frames: {self.path}")
        return bool(np.isfinite(times).all() and np.all(np.diff(times) > 0))

    def read(self, stop: threading.Event) -> Frame | None:
        ok, bgr = self.cap.read()
        if not ok:
            return None
        t = self._count / self._fps if self._even else self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        self._count += 1
        now = time.perf_counter()
        if self._first is None:
            self._first = now - t
        wait = self._first + t - now
        if wait > 0 and stop.wait(wait):
            return None
        return Frame(bgr, t, time.perf_counter())

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


# ------------------------------------------------------------------ frame times
def smooth_times(t: np.ndarray) -> np.ndarray:
    """Remove arrival jitter but keep real pauses.

    A frame that is only delivered late is a short bump against an even clock, which a running median
    removes. Lost frames shift all later times, a step, which a running median keeps.
    """
    if len(t) <= HALF_SMOOTH:       # SciPy's running median is wrong for so few values
        return t
    clock = np.arange(len(t)) * np.median(np.diff(t))
    return ndimage.median_filter(t - clock, size=SMOOTH_FRAMES, mode="nearest") + clock


def unbroken_start(crops: list[Crop]) -> int:
    """Index where the newest stretch without a pause or a long face loss begins."""
    if not crops:
        return 0
    t = smooth_times(np.array([c.time for c in crops]))
    broken = np.array([c.missed for c in crops]) > MAX_MISSED
    broken[:-1] |= np.diff(t) > GAP_S
    breaks = np.flatnonzero(broken)
    return int(breaks[-1]) + 1 if len(breaks) else 0


def last_seconds(crops: list[Crop], seconds: float) -> list[Crop]:
    """The newest crops that span at least `seconds` (all of them if there are fewer)."""
    for i in range(len(crops) - 1, -1, -1):
        if crops[-1].time - crops[i].time >= seconds:
            return crops[i:]
    return crops


# ------------------------------------------------------------------ face tracking
def choose_face(boxes: np.ndarray, previous: np.ndarray) -> np.ndarray | None:
    """The box that continues `previous`, by the rules and constants of track_face()."""
    centre = previous[:2] + previous[2:] / 2
    best, best_distance = None, np.inf
    for b in boxes:
        distance = np.hypot(*(b[:2] + b[2:] / 2 - centre)) / previous[2]
        ratio = b[2] / previous[2]
        if distance <= MAX_JUMP and SIZE_RATIO[0] <= ratio <= SIZE_RATIO[1] and distance < best_distance:
            best, best_distance = b.astype(float), distance
    return best


def square_crop(box: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Smoothed face box -> square crop inside the picture, calculated by track_face() itself.

    It gets the box 31 times: SciPy's running median returns 0 for inputs much shorter than its window.
    """
    return track_face([box[None]] * SMOOTH_FRAMES, shape)[0][0]


def share_outside(box: np.ndarray, shape: tuple[int, int]) -> float:
    """How much of the wanted crop lies outside the picture, as a share of its side."""
    side = BOX_SCALE * max(box[2], box[3])
    x, y = box[0] + box[2] / 2 - side / 2, box[1] + box[3] / 2 - side / 2
    return float(max(-x, -y, x + side - shape[1], y + side - shape[0], 0.0) / side)


@dataclass
class _Waiting:
    rgb: np.ndarray
    time: float
    arrived: float
    boxes: np.ndarray | None        # None = detection was skipped
    chosen: np.ndarray | None = None
    missed: int = 0


class FaceFollower:
    """track_face() + crop_one() for frames that arrive one at a time.

    A frame is cropped once 15 later frames are known, so the running median sees both sides as in
    training. track_face() starts from the typical face of the whole video. That is not known live, so the
    typical face of the first 16 frames is used.
    """

    def __init__(self):
        self.restart()

    def restart(self) -> None:
        self._waiting: deque[_Waiting] = deque()
        self._history: list[np.ndarray] = []        # one row per frame, NaN where no box was accepted
        self._previous: np.ndarray | None = None
        self._last_seen = 0.0
        self._missed = 0

    @property
    def active(self) -> bool:
        return bool(self._waiting)

    @property
    def box(self) -> np.ndarray | None:
        """Newest accepted box, or None while the face is not seen."""
        return self._previous if self._missed == 0 else None

    def add(self, rgb: np.ndarray, t: float, arrived: float, boxes: np.ndarray | None) -> tuple[list[Crop], bool]:
        """Returns (crops that are now complete, True if the face has been lost)."""
        if not self.active and (boxes is None or len(boxes) == 0):
            return [], False
        if not self.active:
            self._last_seen = t
        item = _Waiting(rgb, t, arrived, boxes)
        self._waiting.append(item)
        if self._previous is None:
            if len(self._waiting) <= HALF_SMOOTH:
                return [], False
            self._begin()
        else:
            self._follow(item)
        if self._missed and boxes is not None and t - self._last_seen > FACE_LOST_S:
            self.restart()
            return [], True
        return self._finished(HALF_SMOOTH), False

    def finish(self) -> list[Crop]:
        """End of a recording: crop the frames that are still waiting."""
        if self._waiting and self._previous is None:
            self._begin()
        return self._finished(0)

    def _begin(self) -> None:
        largest = [max(w.boxes, key=lambda b: b[2] * b[3]) for w in self._waiting
                   if w.boxes is not None and len(w.boxes)]
        self._previous = np.median(np.asarray(largest), axis=0).astype(float)
        for item in self._waiting:
            self._follow(item)

    def _follow(self, item: _Waiting) -> None:
        if item.boxes is not None:
            item.chosen = choose_face(item.boxes, self._previous)
        if item.chosen is not None:
            self._previous, self._last_seen, self._missed = item.chosen, item.time, 0
        elif item.boxes is not None or self._missed:        # a skipped frame alone does not count as missed
            self._missed += 1
        item.missed = self._missed
        self._history.append(np.full(4, np.nan) if item.chosen is None else item.chosen)
        del self._history[:-BOX_HISTORY]

    def _finished(self, keep: int) -> list[Crop]:
        out = []
        while len(self._waiting) > keep:
            box = self._smooth_box(len(self._history) - len(self._waiting))
            if box is None:                                 # no accepted box yet, nothing to crop
                break
            out.append(self._cut(self._waiting.popleft(), box))
        return out

    def _smooth_box(self, i: int) -> np.ndarray | None:
        """Straight line across missed frames, then the median of 31 frames, for frame i of the history."""
        raw = np.asarray(self._history)
        seen = np.flatnonzero(np.isfinite(raw[:, 0]))
        if not len(seen):
            return None
        span = np.clip(np.arange(i - HALF_SMOOTH, i + HALF_SMOOTH + 1), 0, len(raw) - 1)
        centre_size = np.c_[raw[:, :2] + raw[:, 2:] / 2, raw[:, 2:]]
        cx, cy, w, h = (np.median(np.interp(span, seen, column[seen])) for column in centre_size.T)
        return np.array([cx - w / 2, cy - h / 2, w, h])

    @staticmethod
    def _cut(item: _Waiting, box: np.ndarray) -> Crop:
        shape = item.rgb.shape[:2]
        return Crop(crop_one(item.rgb, square_crop(box, shape)), item.time, item.arrived, item.chosen is not None,
                    item.boxes is not None, item.missed, (box[0] + box[2] / 2, box[1] + box[3] / 2), box[2],
                    share_outside(box, shape), (shape[1], shape[0]))


# ------------------------------------------------------------------ conditions and HR
def find_warnings(crops: list[Crop]) -> list[str]:
    """Bad recording conditions anywhere in these frames, as keys of WARNINGS."""
    if len(crops) < 2:
        return []
    t = np.array([c.time for c in crops])
    centre, width = np.array([c.centre for c in crops]), np.array([c.width for c in crops])
    outside, grey = np.array([c.outside for c in crops]), np.array([c.rgb.mean() for c in crops])
    found = set()
    last = max(t[0], t[-1] - CONDITION_S)
    for start in np.r_[np.arange(t[0], last, CONDITION_S / 2), last]:
        i = (t >= start) & (t <= start + CONDITION_S)
        if np.hypot(*np.ptp(centre[i], axis=0)) / np.median(width[i]) > MOVE_LIMIT:
            found.add("movement")
        if np.median(outside[i]) > EDGE_LIMIT:
            found.add("edge")
        if grey[i].mean() < DARK:
            found.add("dark")
        if grey[i].mean() > BRIGHT:
            found.add("bright")
    if t[-1] - t[0] >= CONDITION_S / 2 and (len(t) - 1) / (t[-1] - t[0]) < MIN_FPS:
        found.add("low_fps")
    return [name for name in WARNINGS if name in found]


def build_face_video(crops: list[Crop], gamma: float = 1.0) -> FaceVideo:
    """Build model input from live crops; diagnostics continue to use the uncorrected crops."""
    t = smooth_times(np.array([c.time for c in crops]))
    usable = np.array([c.missed for c in crops]) <= MAX_MISSED
    tested = [c.accepted for c in crops if c.tested]
    fps = measured_fps(t)
    pictures, times, usable, changed = match_frame_rate(np.stack([c.rgb for c in crops]), t, usable)
    pictures = gamma_correct_crops(pictures, gamma)
    segment = split_at_gaps(times)
    return FaceVideo(to_model_input(pictures, segment), pictures, times, segment, usable, fps,
                     float(np.mean(tested)) if tested else 0.0, float(t[-1] - t[0]), crops[-1].frame_size, changed)


def pulse_wave(result: Result) -> np.ndarray:
    """The last seconds of the predicted pulse, for display."""
    if not result.parts:
        return np.zeros(0)
    t, change = result.parts[-1]
    if len(t) <= 30:                                        # too short for the filter
        return np.zeros(0)
    wave = to_pulse(change, (len(t) - 1) / (t[-1] - t[0]), is_diff=True)
    return wave[t >= t[-1] - WAVE_S]


def measure(predictor, crops: list[Crop], final: bool = False, gamma: float = 1.0) -> Reading:
    """One HR reading from these crops."""
    start = time.perf_counter()
    video = build_face_video(crops, gamma)
    result = predictor.predict_faces(video)
    wave = pulse_wave(result)
    return Reading(result, find_warnings(crops), wave, video.fps, video.seconds, crops[-1].arrived,
                   time.perf_counter() - start, final)


def capture_error(crops: list[Crop], duration_s: float) -> str:
    """Return why a fixed capture is incomplete or discontinuous, if applicable."""
    if not crops:
        return "the measurement contains no face frames"
    if duration_s <= 0:
        return "measurement duration must be positive"
    times = np.asarray([crop.time for crop in crops], dtype=float)
    if not np.isfinite(times).all():
        return "frame timestamps are not finite"
    if len(times) < 2:
        return "insufficient frames for a continuous measurement"
    intervals = np.diff(times)
    if np.any(intervals <= 0):
        return "frame timestamps are not increasing"
    if np.any(intervals > GAP_S):
        return "a camera pause interrupted the measurement"
    tolerance = max(2 * float(np.median(intervals)), GAP_S)
    if times[-1] - times[0] < 12.0:
        return "fewer than 12 seconds of valid frames"
    end = times[0] + duration_s
    if times[-1] >= end or end - times[-1] > tolerance:
        return f"the capture is missing frames at its {duration_s:.0f}-second boundary"
    return ""


def _window_quality(result: Result) -> float | None:
    qualities = [w.quality_db for w in result.windows if w.trusted and np.isfinite(w.quality_db)]
    return float(np.median(qualities)) if qualities else None


def _capture_fps(times: np.ndarray) -> float:
    intervals = np.diff(times)
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    return float(1.0 / np.median(intervals)) if len(intervals) else 0.0


def capture_diagnostics(crops: list[Crop]) -> dict[str, float | None]:
    """Summarize live capture conditions without changing or saving model input frames."""
    if not crops:
        return {}
    times = np.asarray([crop.time for crop in crops])
    grey = np.asarray([crop.rgb.mean() for crop in crops])
    camera_fps = _capture_fps(times) or None
    tested = [crop for crop in crops if crop.tested]
    centres = np.asarray([crop.centre for crop in crops], dtype=float)
    widths = np.asarray([crop.width for crop in crops], dtype=float)
    movement = []
    last = max(times[0], times[-1] - CONDITION_S)
    for start in np.r_[np.arange(times[0], last, CONDITION_S / 2), last]:
        indices = (times >= start) & (times <= start + CONDITION_S)
        if np.any(indices):
            movement.append(float(np.hypot(*np.ptp(centres[indices], axis=0)) / np.median(widths[indices])))
    return {
        "camera_fps": camera_fps,
        "face_detected_pct": (float(100.0 * np.mean([crop.accepted for crop in tested])) if tested else None),
        "detection_tested_pct": 100.0 * len(tested) / len(crops),
        "mean_luma": float(grey.mean()),
        "luma_variation": float(grey.std()),
        "edge_crop_pct": 100.0 * float(np.median([crop.outside for crop in crops])),
        "max_face_movement": max(movement, default=0.0),
    }


def _is_reliable(result: Result, warnings: list[str], quality_db: float | None) -> bool:
    trusted = sum(w.trusted for w in result.windows)
    enough_clear = bool(result.windows) and trusted >= int(np.ceil(len(result.windows) / 2))
    return (result.hr is not None and np.isfinite(result.hr) and result.confidence == "good"
            and enough_clear and quality_db is not None and quality_db >= 0 and not warnings)


def _valid_fold_predictions(fold_hr: dict, fold_count: int) -> tuple[dict[str, float], dict[str, str], list[str]]:
    expected = {f"tscan_fold{i}" for i in range(5)}
    values: dict[str, float] = {}
    excluded: dict[str, str] = {}
    issues = []
    if fold_count != 5:
        issues.append(f"predictor reported {fold_count} of 5 folds")
    missing = sorted(expected - fold_hr.keys())
    extra = sorted(fold_hr.keys() - expected)
    if missing:
        issues.append("missing " + ", ".join(missing))
        excluded.update({name: "missing HR prediction" for name in missing})
    if extra:
        issues.append("unexpected " + ", ".join(extra))
        excluded.update({name: "unexpected fold output" for name in extra})
    for name in sorted(expected & fold_hr.keys()):
        try:
            value = float(fold_hr[name])
        except (TypeError, ValueError, OverflowError):
            excluded[name] = "prediction is not numeric"
            issues.append(f"{name} is not a numeric HR")
            continue
        if not np.isfinite(value) or value <= 0:
            excluded[name] = "prediction is not finite and positive"
            issues.append(f"{name} is not finite and positive")
            continue
        values[name] = value
    return values, excluded, issues


def _classify_reliable_folds(valid_folds: dict[str, float], fold_agreement_hr: dict,
                             agreement_center: float | None, excluded: dict[str, str]) -> list[str]:
    if agreement_center is None or not np.isfinite(agreement_center):
        excluded.update({name: "no existing fold-agreement center is available"
                         for name in valid_folds})
        return []
    included = []
    for name in valid_folds:
        try:
            agreement_hr = float(fold_agreement_hr[name])
        except (KeyError, TypeError, ValueError, OverflowError):
            excluded[name] = "no valid per-fold agreement diagnostic is available"
            continue
        if not np.isfinite(agreement_hr):
            excluded[name] = "per-fold agreement diagnostic is not finite"
        elif abs(agreement_hr - agreement_center) <= AGREE_BPM:
            included.append(name)
        else:
            excluded[name] = (f"outside existing ±{AGREE_BPM:g} BPM agreement tolerance "
                              f"around {agreement_center:.1f} BPM")
    return included


def _validated_reading(reading: Reading, crops: list[Crop], started: float) -> Reading:
    result, warnings, wave = reading.result, reading.warnings, reading.wave
    quality = _window_quality(result)
    reliable = _is_reliable(result, warnings, quality)
    fold_hr = dict(result.fold_hr or {})
    valid_folds, excluded_folds, fold_issues = _valid_fold_predictions(fold_hr, result.fold_count)
    prediction_complete = not fold_issues
    included_folds = _classify_reliable_folds(
        valid_folds, result.fold_agreement_hr, result.fold_agreement_center, excluded_folds)
    reliable_fold_values = [valid_folds[name] for name in included_folds]
    reliable_fold_median = float(np.median(reliable_fold_values)) if reliable_fold_values else None
    prediction_ready = prediction_complete and len(included_folds) >= MIN_RELIABLE_FOLDS
    predicted_hr = reliable_fold_median if prediction_ready else None
    reason = result.reason
    if fold_issues:
        reason = f"Incomplete fold predictions: {'; '.join(fold_issues)}" + (
            f"; {reason}" if reason else "")
    elif len(included_folds) < MIN_RELIABLE_FOLDS:
        insufficient = (f"only {len(included_folds)} of 5 folds met the existing agreement rule; "
                        f"at least {MIN_RELIABLE_FOLDS} are required")
        reason = f"{reason}; {insufficient}" if reason else insufficient
    if not reliable and not result.reason:
        if warnings:
            quality_reason = "recording warnings: " + ", ".join(warnings)
        elif quality is None:
            quality_reason = "no clear signal-quality estimate was available"
        else:
            quality_reason = "measurement did not pass the existing signal-quality/confidence checks"
        reason = (f"{reason}; {quality_reason}" if (fold_issues or len(included_folds) < MIN_RELIABLE_FOLDS)
                  else quality_reason)
    result = Result(predicted_hr, result.confidence if prediction_ready else "none", reason,
                    result.warnings, result.windows, result.parts, fold_hr, result.video,
                    result.fold_count, len(included_folds), result.fold_agreement_center,
                    result.fold_agreement_hr)
    diagnostics = capture_diagnostics(crops)
    measurement = MeasurementPrediction(
        predicted_hr=predicted_hr, validated_hr=predicted_hr if reliable and prediction_ready else None,
        confidence=reading.result.confidence, quality_db=quality, reliable=reliable,
        status="reliable" if reliable else "unreliable", reason=reason,
        prediction_status=("incomplete" if fold_issues else
                           "complete" if prediction_ready else "insufficient_reliable_folds"),
        fold_hr=fold_hr,
        fold_valid_count=len(valid_folds),
        reliable_fold_count=len(included_folds),
        included_folds=included_folds,
        excluded_folds=excluded_folds,
        fold_mean_hr=float(np.mean(reliable_fold_values)) if reliable_fold_values else None,
        fold_median_hr=reliable_fold_median,
        fold_std_hr=float(np.std(reliable_fold_values)) if reliable_fold_values else None,
        fold_agreement=len(included_folds),
        fold_count=result.fold_count or len(fold_hr),
        fold_agreement_center=result.fold_agreement_center,
        valid_segments=len(result.parts),
        camera_fps=diagnostics.get("camera_fps"),
        face_detected_pct=diagnostics.get("face_detected_pct"),
        detection_tested_pct=diagnostics.get("detection_tested_pct"),
        mean_luma=diagnostics.get("mean_luma"),
        luma_variation=diagnostics.get("luma_variation"),
        edge_crop_pct=diagnostics.get("edge_crop_pct"),
        max_face_movement=diagnostics.get("max_face_movement"),
    )
    data_end = crops[-1].arrived if crops else reading.data_end
    return Reading(result, warnings, wave, reading.fps, reading.seconds, data_end,
                   time.perf_counter() - started, True, measurement)


def measure_face_video(predictor, video: FaceVideo, crops: list[Crop]) -> Reading:
    """Apply the live measurement's existing validation to a prebuilt segmented face video."""
    started = time.perf_counter()
    try:
        result = predictor.predict_faces(video)
    except _Stopped:
        raise
    except Exception as exc:
        reason = f"inference failed: {type(exc).__name__}: {exc}"
        measurement = MeasurementPrediction(status="error", reason=reason)
        return Reading(Result(None, "none", reason), [], np.zeros(0), video.fps, video.seconds,
                       crops[-1].arrived if crops else 0.0, time.perf_counter() - started, True, measurement)
    reading = Reading(result, find_warnings(crops), pulse_wave(result), video.fps, video.seconds,
                      crops[-1].arrived if crops else 0.0, 0.0)
    return _validated_reading(reading, crops, started)


def measure_capture(predictor, crops: list[Crop], duration_s: float, gamma: float = 1.0) -> Reading:
    """Predict one complete capture and expose the fold median separately from quality validation."""
    started = time.perf_counter()
    error = capture_error(crops, duration_s)
    if error:
        result = Result(None, "none", error)
        measurement = MeasurementPrediction(status="unavailable", reason=error)
        wave, warnings = np.zeros(0), []
        times = np.asarray([crop.time for crop in crops], dtype=float)
        fps = _capture_fps(times) if len(times) > 1 else 0.0
        seconds = max(0.0, times[-1] - times[0]) if len(times) > 1 else 0.0
        data_end = crops[-1].arrived if crops else 0.0
        return Reading(result, warnings, wave, fps, seconds, data_end,
                       time.perf_counter() - started, True, measurement)
    try:
        reading = measure(predictor, crops, gamma=gamma)
    except _Stopped:
        raise
    except Exception as exc:
        error = f"inference failed: {type(exc).__name__}: {exc}"
        result = Result(None, "none", error)
        measurement = MeasurementPrediction(status="error", reason=error)
        times = np.asarray([crop.time for crop in crops], dtype=float)
        return Reading(result, [], np.zeros(0), _capture_fps(times), times[-1] - times[0],
                       crops[-1].arrived, time.perf_counter() - started, True, measurement)
    return _validated_reading(reading, crops, started)


# ------------------------------------------------------------------ engine
class LiveEngine:
    """Runs the three threads. The window calls view() as often as it likes."""

    def __init__(self, source, predictor, measure_s: float | None = None, torch_threads: int = TORCH_THREADS,
                 detect: Callable[[np.ndarray], np.ndarray] | None = None,
                 on_reading: Callable[[Reading], None] | None = None, gamma: float = GAMMA_DEFAULT,
                 compare_gamma: bool = False, low_light_config: LowLightConfig | None = None,
                 detector_mode: str | None = None):
        gamma = float(gamma)
        gamma_lookup_table(gamma)
        detector_mode = str(detector_mode or (
            "AUTO" if low_light_config is not None or isinstance(source, CameraSource) else "OFF"
        )).upper()
        if detector_mode not in ("OFF", "ON", "AUTO"):
            raise ValueError("detector_mode must be OFF, ON, or AUTO")
        if compare_gamma and measure_s is None:
            raise ValueError("gamma comparison requires a fixed-duration measurement")
        self._source, self._predictor, self._measure_s = source, predictor, measure_s
        self._torch_threads, self._detect, self._on_reading, self._gamma = torch_threads, detect, on_reading, gamma
        self._compare_gamma = compare_gamma
        self._low_light_config = low_light_config or LowLightConfig()
        self._detector_mode = detector_mode
        self._keep_s = max(BUFFER_S, measure_s + FINAL_MARGIN_S) if measure_s else BUFFER_S
        self._lock = threading.Lock()
        self._frames: queue.Queue[Frame | None] = queue.Queue()
        self._stop, self._ended, self.done = threading.Event(), threading.Event(), threading.Event()
        self._threads: list[threading.Thread] = []
        self._hooks: list = []
        # shared, only touched with the lock
        self._error = ""
        self._picture: np.ndarray | None = None
        self._box: np.ndarray | None = None
        self._lighting_status: LightingStatus | None = None
        self._crops: list[Crop] = []
        self._run = 0                                       # goes up each time measuring starts again
        self._unbroken = 0                                  # index in _crops
        self._reading: Reading | None = None
        self._final_crops: list[Crop] | None = None
        self._final: Reading | None = None
        self._comparison: GammaComparison | None = None
        self._recent: deque[tuple[float, float]] = deque()
        self._first_arrival = self._last_arrival = 0.0
        self._count = self._cropped = self._skipped = self._waiting_sum = self._waiting_max = 0
        self._calc_s: list[float] = []

    # ---- start and stop
    def start(self) -> None:
        for fold in getattr(self._predictor, "folds", []):      # lets a long calculation end early on closing
            self._hooks.append(fold.model.register_forward_pre_hook(self._stop_hook))
        for name, work in (("camera", self._camera_loop), ("face", self._face_loop), ("HR", self._hr_loop)):
            self._threads.append(threading.Thread(target=self._guard, args=(name, work), name=name, daemon=True))
        for thread in self._threads:
            thread.start()

    def stop(self, timeout_s: float = 5.0) -> list[str]:
        """Stop everything and release the camera. Returns the names of threads that did not stop in time."""
        self._stop.set()
        deadline = time.perf_counter() + timeout_s
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.perf_counter()))
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        return [t.name for t in self._threads if t.is_alive()]

    def _stop_hook(self, *_) -> None:
        if self._stop.is_set():
            raise _Stopped

    def _guard(self, name: str, work: Callable[[], None]) -> None:
        """Run one thread. A failure is shown to the user, removes every HR and stops the other threads."""
        try:
            work()
        except _Stopped:
            pass
        except Exception as e:  # noqa: BLE001
            message = str(e) if isinstance(e, LiveError) else f"The {name} thread failed: {type(e).__name__}: {e}"
            with self._lock:
                self._error = self._error or message
                self._reading = self._final = self._final_crops = None
            self._stop.set()
            self.done.set()

    # ---- camera thread
    def _camera_loop(self) -> None:
        try:
            self._source.open(self._stop)
            while not self._stop.is_set():
                frame = self._source.read(self._stop)
                if frame is None:
                    break
                self._note_frame(frame)
                self._frames.put(frame)
                if self._frames.qsize() * frame.bgr.nbytes > MAX_QUEUE_BYTES:
                    raise LiveError("This computer can't keep up with the camera. Close other programs, then start again.")
                while not self._source.paced and self._frames.qsize() >= SKIP_BACKLOG and not self._stop.is_set():
                    time.sleep(0.0005)                      # tests only: a source without its own speed
        finally:
            self._source.close()
            self._frames.put(None)

    def _note_frame(self, frame: Frame) -> None:
        waiting = self._frames.qsize()
        with self._lock:
            self._picture = frame.bgr
            self._recent.append((frame.time, frame.arrived))
            while frame.time - self._recent[0][0] > FPS_SPAN_S:
                self._recent.popleft()
            if not self._count:
                self._first_arrival = frame.arrived
            self._last_arrival = frame.arrived
            self._count += 1
            self._waiting_sum += waiting
            self._waiting_max = max(self._waiting_max, waiting)

    # ---- face thread
    def _face_loop(self) -> None:
        detect = self._detect
        if detect is None:
            detector = load_detector()
            detect = lambda rgb: detect_faces(detector, rgb)  # noqa: E731
        config = self._low_light_config
        lighting = LowLightState(config) if self._detector_mode == "AUTO" else None
        clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=config.clahe_tile_grid_size)
        follower, skips = FaceFollower(), 0
        while not self._stop.is_set():
            try:
                frame = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            if frame is None:
                self._keep(follower.finish())
                self._ended.set()
                return
            rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
            skip = self._frames.qsize() > SKIP_BACKLOG and skips < MAX_SKIPS
            skips = skips + 1 if skip else 0
            detector_image = rgb
            enhancement_applied = (not skip and
                                   (self._detector_mode == "ON" or
                                    self._detector_mode == "AUTO" and lighting is not None and lighting.low_light))
            if enhancement_applied:
                detector_image = enhance_detection_image(rgb, config, clahe)
            boxes = None if skip else detect(detector_image)
            crops, lost = follower.add(rgb, frame.time, frame.arrived, boxes)
            if lost:
                self._start_again()
            self._keep(crops)
            box = follower.box
            brightness = None
            if not skip and box is not None:
                brightness = float(crop_one(rgb, square_crop(box, rgb.shape[:2])).mean())
                if lighting is not None:
                    lighting.observe(brightness)
            low_light = self._detector_mode == "ON" or (
                self._detector_mode == "AUTO" and lighting is not None and lighting.low_light)
            status = LightingStatus(
                mode="LOW LIGHT ENHANCEMENT" if low_light else "NORMAL LIGHT",
                face_roi_brightness=brightness,
                rolling_brightness=None if lighting is None else lighting.average_brightness,
                detector_enhancement_applied=enhancement_applied,
                gamma=config.gamma if low_light else None,
                clahe_clip_limit=config.clahe_clip_limit if low_light else None,
                clahe_tile_grid_size=config.clahe_tile_grid_size if low_light else None,
                detector_mode=self._detector_mode,
            )
            with self._lock:
                self._box = None if box is None else square_crop(box, rgb.shape[:2])
                self._lighting_status = status

    def _start_again(self) -> None:
        with self._lock:
            if self._measure_s and (self._final_crops is not None or self._final is not None):
                return
            self._crops, self._unbroken, self._reading = [], 0, None
            self._run += 1

    def _keep(self, new: list[Crop]) -> None:
        if not new:
            return
        with self._lock:
            if self._measure_s and (self._final_crops is not None or self._final is not None):
                return
            crops = self._crops + new
        cut = 0
        while crops[-1].time - crops[cut + 1 if cut + 1 < len(crops) else cut].time >= self._keep_s:
            cut += 1
        crops = crops[cut:]
        start = unbroken_start(crops)
        with self._lock:
            self._crops, self._unbroken = crops, start
            self._cropped += len(new)
            self._skipped += sum(not c.tested for c in new)
            if crops[-1].time - crops[start].time < MIN_UNBROKEN_S:
                self._reading = None                        # also after a camera pause
            if self._measure_s and self._final_crops is None and self._final is None \
                    and crops[-1].time - crops[start].time >= self._measure_s:
                end = crops[start].time + self._measure_s
                self._final_crops = [crop for crop in crops[start:] if crop.time < end]

    # ---- HR thread
    def _hr_loop(self) -> None:
        torch.set_num_threads(self._torch_threads)          # must be set in the thread that calculates
        due = time.perf_counter()
        while not self._stop.is_set():
            ended = self._ended.is_set()
            with self._lock:
                final_crops, final = self._final_crops, self._final
            if self._measure_s:
                if final_crops is not None and final is None:
                    self._finish_measurement(final_crops)
                    continue
                if ended:
                    if final is None:
                        self._finish_incomplete_measurement()
                    self.done.set()
                    return
                self._stop.wait(0.05)
                continue
            if final_crops is not None and final is None:
                self._finish_measurement(final_crops)
                continue
            if final is None and (ended or time.perf_counter() >= due):
                calc_s = self._update()
                if calc_s is not None:
                    due = next_update(due, time.perf_counter(), calc_s)
                else:
                    due = time.perf_counter()
            if ended:
                self.done.set()
                return
            self._stop.wait(0.05)

    def _update(self) -> float | None:
        """One live reading. Returns the calculation time, or None if there is not enough data yet."""
        with self._lock:
            crops, start, run = self._crops, self._unbroken, self._run
        if not crops or crops[-1].time - crops[start].time < MIN_UNBROKEN_S:
            return None
        reading = measure(self._predictor, last_seconds(crops, WINDOW_S), gamma=self._gamma)
        with self._lock:
            self._calc_s.append(reading.calc_s)
            reading.lighting_status = self._lighting_status
            still_valid = (run == self._run and not self._stop.is_set()
                           and self._crops[-1].time - self._crops[self._unbroken].time >= MIN_UNBROKEN_S)
            if still_valid:
                self._reading = reading
        if still_valid and self._on_reading:
            self._on_reading(reading)
        return reading.calc_s

    def _finish_measurement(self, crops: list[Crop]) -> None:
        if self._compare_gamma:
            gamma_off = measure_capture(self._predictor, crops, self._measure_s or 0.0, gamma=1.0)
            if self._stop.is_set():
                return
            gamma_on = measure_capture(self._predictor, crops, self._measure_s or 0.0, gamma=0.8)
            comparison = GammaComparison(gamma_off, gamma_on)
            with self._lock:
                if self._stop.is_set():
                    return
                gamma_off.lighting_status = gamma_on.lighting_status = self._lighting_status
                self._comparison, self._final = comparison, gamma_on
            if self._on_reading:
                self._on_reading(gamma_off)
                self._on_reading(gamma_on)
            return
        reading = measure_capture(self._predictor, crops, self._measure_s or 0.0, gamma=self._gamma)
        with self._lock:
            if self._stop.is_set():
                return
            reading.lighting_status = self._lighting_status
            self._final = reading
        if self._on_reading:
            self._on_reading(reading)

    def _finish_incomplete_measurement(self) -> None:
        duration = self._measure_s or MIN_MEASURE_S
        reason = f"Unable to measure: capture ended before {duration:.0f} seconds of uninterrupted face data."
        result = Result(None, reason=reason)
        with self._lock:
            if self._stop.is_set():
                return
            last = self._crops[-1] if self._crops else None
            seconds = self._crops[-1].time - self._crops[0].time if len(self._crops) > 1 else 0.0
            reading = Reading(result, [], np.zeros(0), 0.0, seconds, last.arrived if last else 0.0,
                              0.0, True, MeasurementPrediction(status="unavailable", reason=reason))
            reading.lighting_status = self._lighting_status
            self._final = reading
        if self._on_reading:
            self._on_reading(reading)

    # ---- for the window
    def view(self) -> View:
        """What to show now."""
        with self._lock:
            error, picture, box, crops, start = self._error, self._picture, self._box, self._crops, self._unbroken
            reading, final = self._reading, self._final
            comparison = self._comparison
            lighting_status = self._lighting_status
            finishing = self._final_crops is not None and final is None
            recent = list(self._recent)
        view = View(picture=picture, box=box, fps=_rate([r[0] for r in recent]),
                    lighting_status=lighting_status)
        if error:
            view.error, view.headline = error, "STOPPED"
            return view
        now_warnings = find_warnings(last_seconds(crops, CONDITION_S))
        if len(recent) > 1 and recent[-1][0] - recent[0][0] >= CONDITION_S and view.fps < MIN_FPS:
            now_warnings = [w for w in WARNINGS if w in now_warnings or w == "low_fps"]
        if final is not None:
            if comparison is None:
                show_reading(view, final, [])
            else:
                show_comparison(view, comparison)
            view.measurement = final.measurement
            view.capture_duration = self._measure_s
            view.capture_elapsed = min(final.seconds, self._measure_s or 0.0)
            return view
        unbroken = crops[-1].time - crops[start].time if crops else 0.0
        if self._measure_s and not finishing:
            view.final_countdown = max(0.0, self._measure_s - unbroken)
        if self._measure_s:
            view.capture_duration = self._measure_s
            view.capture_elapsed = min(unbroken, self._measure_s)
            view.processing = finishing
            status = "processing" if finishing else ("capturing" if unbroken > 0 else "waiting")
            view.measurement = MeasurementPrediction(status=status)
            if finishing:
                view.headline = "Processing TS-CAN models"
            elif unbroken <= 0:
                view.headline = "Looking for your face"
            else:
                view.headline = f"Capturing continuous {self._measure_s:.0f}-second measurement"
        else:
            age = time.perf_counter() - reading.data_end if reading else None
            if unbroken < MIN_UNBROKEN_S:
                view.countdown = MIN_UNBROKEN_S - unbroken
                view.headline = "Measuring, sit still" if crops or box is not None else "Looking for your face"
            elif reading is None:
                view.headline = "Calculating"
            elif age > MAX_AGE_S:
                view.headline = "The last reading is too old"
            else:
                view.age = age
                show_reading(view, reading, now_warnings)
        if picture is not None and box is None:
            too_dark = picture[::8, ::8].mean() < DARK
            view.messages.insert(0, WARNINGS["dark"][1] if too_dark else "No face: look at the camera")
        view.messages += [WARNINGS[w][1] for w in now_warnings if WARNINGS[w][1] not in view.messages]
        return view

    def stats(self) -> Stats:
        with self._lock:
            span = self._last_arrival - self._first_arrival
            return Stats(self._count, self._cropped, (self._count - 1) / span if span > 0 else 0.0,
                         self._waiting_max, self._waiting_sum / max(self._count, 1),
                         self._skipped / max(self._cropped, 1), list(self._calc_s))


def next_update(due: float, now: float, calc_s: float) -> float:
    """Next planned update that is still ahead. Missed ones are skipped."""
    interval = FAST_UPDATE_S if calc_s <= FAST_UPDATE_S else SLOW_UPDATE_S
    due += interval
    while due <= now:
        due += interval
    return due


def show_reading(view: View, reading: Reading, now_warnings: list[str]) -> None:
    """Fill in the HR part. Green needs confidence "good" and no warning now or in the frames that were used."""
    result = reading.result
    view.is_final, view.wave = reading.final, reading.wave
    view.measurement = reading.measurement
    view.clear, view.windows = reading.clear, len(result.windows)
    if result.hr is None:
        view.headline = "Unable to measure" if reading.final else "Can't measure"
        view.messages = [result.reason]
        return
    warnings = [w for w in WARNINGS if w in now_warnings or w in reading.warnings]
    view.hr = result.hr
    view.level = "good" if result.confidence == "good" and not warnings else "low"
    if warnings:
        view.headline = WARNINGS[warnings[0]][0]
        view.messages = [WARNINGS[w][1] if w in now_warnings else f"{WARNINGS[w][1]} (seen in the data used)"
                         for w in warnings]
    elif result.confidence != "good":
        view.headline = "LOW CONFIDENCE"
    if result.reason:
        view.messages.append(result.reason)


def gamma_comparison_differences(comparison: GammaComparison) -> dict[str, float | int | None]:
    """Return Gamma ON minus Gamma OFF without treating brightness as an HR-quality measure."""
    off, on = comparison.gamma_off.measurement, comparison.gamma_on.measurement

    def difference(a, b):
        return None if a is None or b is None else b - a

    return {
        "predicted_hr_bpm": difference(
            None if off is None else off.predicted_hr, None if on is None else on.predicted_hr),
        "validated_hr_bpm": difference(
            None if off is None else off.validated_hr, None if on is None else on.validated_hr),
        "quality_db": difference(
            None if off is None else off.quality_db, None if on is None else on.quality_db),
        "clear_windows": comparison.gamma_on.clear - comparison.gamma_off.clear,
        "fold_agreement": difference(
            None if off is None else off.fold_agreement, None if on is None else on.fold_agreement),
    }


def gamma_comparison_conclusion(comparison: GammaComparison) -> str:
    off = comparison.gamma_off.measurement
    on = comparison.gamma_on.measurement
    off_valid = off is not None and off.validated_hr is not None
    on_valid = on is not None and on.validated_hr is not None
    if not off_valid and not on_valid:
        return "INCONCLUSIVE: neither run passed validation."
    if off_valid != on_valid:
        passed = "Gamma OFF" if off_valid else "Gamma ON"
        failed = "Gamma ON" if off_valid else "Gamma OFF"
        return f"Only {passed} validated; {failed} did not. No like-for-like HR comparison."
    return "Both validated; compare deltas. Brightness alone does not identify the better result."


def show_comparison(view: View, comparison: GammaComparison) -> None:
    """Set the shared view state for the paired fixed-measurement result."""
    view.comparison = comparison
    view.is_final = True
    view.headline = gamma_comparison_conclusion(comparison)
    view.level = "good" if all(
        reading.measurement is not None and reading.measurement.validated_hr is not None
        for reading in (comparison.gamma_off, comparison.gamma_on)) else "low"
    view.wave = comparison.gamma_on.wave
    view.clear = comparison.gamma_on.clear
    view.windows = len(comparison.gamma_on.result.windows)
    measurement = comparison.gamma_on.measurement
    view.hr = None if measurement is None else measurement.predicted_hr
    view.messages = [reason for reason in (
        None if comparison.gamma_off.measurement is None else comparison.gamma_off.measurement.reason,
        None if comparison.gamma_on.measurement is None else comparison.gamma_on.measurement.reason,
    ) if reason]


def _rate(times: list[float]) -> float:
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
