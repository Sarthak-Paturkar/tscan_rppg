"""Live heart rate: camera, face tracking, buffer and HR logic. No window code (see scripts/live_webcam.py).

Three threads share one lock:

  camera  reads every frame and notes its time at once
  face    finds the face, waits 15 frames for the smoothing, keeps only the 36x36 crop
  HR      takes the last 30 s of crops and runs the unchanged recorded-video code on them

Preprocessing, models and post-processing are imported from the recorded-video pipeline. What is new here is
only what a live program needs: following the face without knowing the future, repairing arrival times, and
deciding when a reading may be shown. Pictures stay in memory and are never written to disk.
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

from .frame_modes import Shift5Predictor
from .postprocess import AGREE_BPM, BREATHING_BPM, MIN_TRUSTED, WEAK_QUALITY_DB, WindowHR, window_hrs
from .postprocess import WINDOW_S as PART_S     # a shorter unbroken part can't give an HR
from .predictor import HeartRatePredictor, Result
from .preprocess import (BOX_SCALE, GAP_S, MAX_JUMP, MAX_MISSED, SIZE_RATIO, SMOOTH_FRAMES, TRAIN_FPS, FaceVideo,
                         crop_one, detect_faces, load_detector, match_frame_rate, measured_fps, split_at_gaps,
                         to_model_input, track_face)

# camera
CAMERA_SIZE = (640, 480)        # pixels, requested
CAMERA_FPS = 30                 # requested; the real rate is always measured
CAMERA_SILENT_S = 2.0           # no picture for this long = the camera has failed
FPS_SPAN_S = 3.0                # the shown frame rate is measured over this time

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
WINDOW_S = 30.0                 # crops used for one live HR, unless the engine is given another length
MIN_UNBROKEN_S = 20.0           # no HR before this much unbroken face data
FAST_UPDATE_S = 2.0             # used if a calculation takes no longer than this ...
SLOW_UPDATE_S = 4.0             # ... otherwise this. Missed updates are skipped
MAX_AGE_S = 20.0                # an older reading is removed from the screen
WAVE_S = 8.0                    # pulse wave shown
MIN_GROUP = 3                   # a measurement needs this many folds that agree
MIN_USABLE_S = 30.0             # a measurement with less usable video is never shown as "good"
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


@dataclass
class FoldReading:
    """What one fold alone says. In live mode for checking only; a measurement uses the folds that agree."""
    number: int                 # 0-4, shown as Fold 1-5
    hr: float
    quality_db: float           # median of its windows
    clear: int
    windows: int
    wave: np.ndarray            # last seconds of its own pulse

    @property
    def weak(self) -> bool:
        return self.clear < MIN_TRUSTED * self.windows


@dataclass
class FinalHR:
    """Final HR of a measurement, from the largest group of folds that agree. See final_from_folds()."""
    hr: float | None
    confidence: str             # "good", "low" or "none"
    reasons: list[str]
    used: list[int]             # numbers of the folds that made the HR; empty without an HR
    agree: int                  # size of the largest group, also if it is too small
    old_hr: float | None        # HR of the averaged wave, for comparison
    old_agree: int              # of all folds, near old_hr


@dataclass
class Reading:
    result: Result              # exactly what HeartRatePredictor returned
    warnings: list[str]         # keys of WARNINGS seen in the frames that were used
    wave: np.ndarray            # last seconds of the predicted pulse
    fps: float
    seconds: float              # length of the data used
    data_end: float             # perf_counter time of the newest frame used
    calc_s: float
    final: bool = False
    folds: list[FoldReading] = field(default_factory=list)
    # only for a measurement (MeasureEngine)
    method: str = ""            # key of METHODS
    recorded_s: float = 0.0
    usable_s: float = 0.0
    from_folds: FinalHR | None = None       # replaces the HR of `result`

    @property
    def hr(self) -> float | None:
        return self.from_folds.hr if self.from_folds else self.result.hr

    @property
    def limited(self) -> bool:
        """Too little usable video to be shown as "good"."""
        return bool(self.method) and self.usable_s < MIN_USABLE_S

    @property
    def confidence(self) -> str:
        """Confidence to show. result.confidence stays as the predictor gave it."""
        if self.hr is not None and (self.limited or self.from_folds and self.warnings):
            return "low"
        return self.from_folds.confidence if self.from_folds else self.result.confidence

    @property
    def reasons(self) -> list[str]:
        own = self.from_folds.reasons if self.from_folds else [self.result.reason] if self.result.reason else []
        if self.limited and self.hr is not None:
            return [f"only {whole(self.usable_s)} of {whole(self.recorded_s)} s were usable", *own]
        return own

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)

    @property
    def clear(self) -> int:
        return sum(w.trusted for w in self.result.windows)

    @property
    def quality_db(self) -> float | None:
        windows = self.result.windows
        return float(np.median([w.quality_db for w in windows])) if windows else None


@dataclass
class Measurement:
    """State of one continuous measurement, for the window."""
    phase: str                          # "waiting", "recording", "processing" or "done"
    seconds: float                      # planned length
    elapsed: float
    methods: list[str]
    now: str = ""                       # method being calculated
    processing_s: float = 0.0
    finals: list[Reading] = field(default_factory=list)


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
    is_final: bool = False
    folds: list[FoldReading] = field(default_factory=list)      # belongs to the shown reading, else empty
    error: str = ""
    measurement: Measurement | None = None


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


def recording_warnings(crops: list[Crop]) -> list[str]:
    """find_warnings() of every unbroken part, so that a pause does not count as movement or as a slow camera."""
    cuts = np.flatnonzero(np.diff(smooth_times(np.array([c.time for c in crops]))) > GAP_S) + 1
    edges = [0, *cuts.tolist(), len(crops)]
    found = {w for a, b in zip(edges[:-1], edges[1:]) for w in find_warnings(crops[a:b])}
    return [name for name in WARNINGS if name in found]


def build_face_video(crops: list[Crop]) -> FaceVideo:
    """The last steps of preprocess_video(), on live crops with repaired times."""
    t = smooth_times(np.array([c.time for c in crops]))
    usable = np.array([c.missed for c in crops]) <= MAX_MISSED
    tested = [c.accepted for c in crops if c.tested]
    fps = measured_fps(t)
    pictures, times, usable, changed = match_frame_rate(np.stack([c.rgb for c in crops]), t, usable)
    segment = split_at_gaps(times)
    return FaceVideo(to_model_input(pictures, segment), pictures, times, segment, usable, fps,
                     float(np.mean(tested)) if tested else 0.0, float(t[-1] - t[0]), crops[-1].frame_size, changed)


def whole(seconds: float) -> int:
    """Full seconds, rounded down (59.99 from rounding of frame times counts as 60)."""
    return int(seconds + 0.05)


class FoldRecorder(HeartRatePredictor):
    """HeartRatePredictor that also remembers what each fold said. The models run once, results are unchanged."""

    def predict_faces(self, video: FaceVideo) -> Result:
        self.outputs: list[np.ndarray] = []                 # (folds, n) for each entry of Result.parts
        return super().predict_faces(video)

    def model_output(self, inputs: np.ndarray) -> np.ndarray:
        out = super().model_output(inputs)
        self.outputs.append(out)
        return out


class Shift5Recorder(FoldRecorder, Shift5Predictor):
    """FoldRecorder whose folds use the existing "shift5" frame mode. Everything after the model is the same."""


METHODS = {"NORMAL": FoldRecorder, "SHIFT 5": Shift5Recorder}


def fold_windows(outputs: list[np.ndarray], parts: list, k: int) -> list[WindowHR]:
    """12 s windows of fold k alone, scaled as in predict_faces()."""
    return [w for out, (t, _) in zip(outputs, parts) for w in window_hrs(out[k] / max(float(out[k].std()), 1e-9), t)]


def fold_agreement(windows: list[WindowHR], per_fold: list[list[WindowHR]]) -> tuple[list[float], int]:
    """The fold HRs that overall_hr() compares, and how many of them are near the combined HR."""
    if not windows or not per_fold:
        return [], 0
    trusted = np.array([w.trusted for w in windows])
    use = trusted if trusted.mean() >= MIN_TRUSTED else np.ones(len(windows), bool)
    hr = float(np.median(np.array([w.hr for w in windows])[use]))
    folds = [float(np.median(np.array([w.hr for w in ws])[use])) for ws in per_fold]
    return folds, sum(abs(f - hr) <= AGREE_BPM for f in folds)


def combined_hr(windows: list[WindowHR]) -> float | None:
    """HR of the averaged wave as in overall_hr(), also when that refuses to show it."""
    if not windows:
        return None
    clear = [w.hr for w in windows if w.trusted]
    return float(np.median(clear if len(clear) >= MIN_TRUSTED * len(windows) else [w.hr for w in windows]))


def largest_group(folds: list[FoldReading]) -> list[FoldReading]:
    """The most folds whose HRs all lie within AGREE_BPM of each other (highest minus lowest).

    Equal sizes: the smallest spread, then the higher average quality, then the lower HR.
    """
    by_hr = sorted(folds, key=lambda f: f.hr)
    groups = [by_hr[a:b] for a in range(len(by_hr)) for b in range(a + 1, len(by_hr) + 1)
              if by_hr[b - 1].hr - by_hr[a].hr <= AGREE_BPM]
    return min(groups, default=[], key=lambda g: (-len(g), g[-1].hr - g[0].hr,
                                                  -float(np.mean([f.quality_db for f in g])), g[0].hr))


def final_from_folds(result: Result, folds: list[FoldReading], old_agree: int) -> FinalHR:
    """The final HR of a measurement: the median of the largest group of folds that agree. No model runs here.

    Every fold may take part, also one with few clear windows. The averaged wave is only a safety check: below
    WEAK_QUALITY_DB there is no HR, and with fewer than half of its windows clear the confidence is low.
    Folds can also agree on noise or on a movement, so agreement alone does not prove a pulse.
    """
    old_hr, windows = combined_hr(result.windows), result.windows
    if not windows:                     # no face, or a picture that never changes: the reason is already known
        return FinalHR(None, "none", [result.reason], [], 0, old_hr, old_agree)
    group, failed = largest_group(folds), []
    if float(np.median([w.quality_db for w in windows])) < WEAK_QUALITY_DB:
        failed.append("no clear pulse")
    if len(group) < MIN_GROUP:
        failed.append("the folds do not agree")
    if failed:
        return FinalHR(None, "none", failed, [], len(group), old_hr, old_agree)

    hr, clear, low = float(np.median([f.hr for f in group])), sum(w.trusted for w in windows), []
    if clear < MIN_TRUSTED * len(windows):
        low.append(f"the pulse signal is weak (only {clear} of {len(windows)} windows are clear)")
    if abs(hr - old_hr) > AGREE_BPM:
        low.append(f"differs from the combined-wave HR ({old_hr:.0f} bpm)")
    if hr < BREATHING_BPM:
        low.append(f"below {BREATHING_BPM:.0f} bpm this may be breathing or movement, check with an oximeter")
    return FinalHR(hr, "low" if low else "good", low, sorted(f.number for f in group), len(group), old_hr, old_agree)


def usable_seconds(video: FaceVideo) -> float:
    """Length of all unbroken parts with a visible face that are long enough for an HR."""
    label = np.where(video.usable, video.segment, -1)
    edges = np.r_[0, np.flatnonzero(np.diff(label)) + 1, len(label)]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if label[a] < 0 or b - a < 2:
            continue
        seconds = float(video.times[b - 1] - video.times[a]) * (b - a) / (b - a - 1)
        total += seconds if seconds >= PART_S else 0.0
    return total


def fold_readings(outputs: list[np.ndarray], parts: list, numbers: list[int]) -> list[FoldReading]:
    """HR, quality and wave of every fold alone.

    outputs: (folds, n) per unbroken part; parts: Result.parts, whose times belong to them. As in
    overall_hr(), the HR is the median of the clear windows if at least half are clear, else of all windows.
    """
    found = []
    for k, number in enumerate(numbers):
        windows = fold_windows(outputs, parts, k)
        if not windows:
            continue
        clear = [w for w in windows if w.trusted]
        used = clear if len(clear) >= MIN_TRUSTED * len(windows) else windows
        found.append(FoldReading(number, float(np.median([w.hr for w in used])),
                                 float(np.median([w.quality_db for w in windows])), len(clear), len(windows),
                                 pulse_wave(parts[-1][0], outputs[-1][k])))
    return found


def recorded_folds(predictor, result: Result) -> list[FoldReading]:
    """fold_readings() of the prediction just made, or [] if the predictor does not record its folds."""
    if not isinstance(predictor, FoldRecorder):
        return []
    numbers = [i if f.number is None else f.number for i, f in enumerate(predictor.folds)]
    return fold_readings(predictor.outputs, result.parts, numbers)


def pulse_wave(t: np.ndarray, change: np.ndarray) -> np.ndarray:
    """The last seconds of a predicted pulse, for display."""
    if len(t) <= 30:                                        # too short for the filter
        return np.zeros(0)
    wave = to_pulse(change, (len(t) - 1) / (t[-1] - t[0]), is_diff=True)
    return wave[t >= t[-1] - WAVE_S]


def measure(predictor, crops: list[Crop], final: bool = False) -> Reading:
    """One HR reading from these crops."""
    start = time.perf_counter()
    video = build_face_video(crops)
    result = predictor.predict_faces(video)
    wave = pulse_wave(*result.parts[-1]) if result.parts else np.zeros(0)
    folds = recorded_folds(predictor, result)
    return Reading(result, find_warnings(crops), wave, video.fps, video.seconds, crops[-1].arrived,
                   time.perf_counter() - start, final, folds)


def measure_final(predictor, video: FaceVideo, crops: list[Crop], method: str, recorded_s: float) -> Reading:
    """The one final HR of a measurement, for one method. `video` was prepared once for all methods."""
    start = time.perf_counter()
    result = predictor.predict_faces(video)
    calc_s = time.perf_counter() - start
    folds = recorded_folds(predictor, result)
    per_fold = [fold_windows(predictor.outputs, result.parts, k) for k in range(len(folds))]
    old_agree = fold_agreement(result.windows, per_fold)[1]
    wave = pulse_wave(*result.parts[-1]) if result.parts else np.zeros(0)
    return Reading(result, recording_warnings(crops), wave, video.fps, video.seconds, crops[-1].arrived, calc_s, True,
                   folds, method, recorded_s, min(usable_seconds(video), recorded_s),
                   final_from_folds(result, folds, old_agree))


# ------------------------------------------------------------------ engine
class LiveEngine:
    """Runs the three threads. The window calls view() as often as it likes."""

    def __init__(self, source, predictor, measure_s: float | None = None, torch_threads: int = TORCH_THREADS,
                 detect: Callable[[np.ndarray], np.ndarray] | None = None,
                 on_reading: Callable[[Reading], None] | None = None, window_s: float = WINDOW_S):
        self._source, self._predictor, self._measure_s = source, predictor, measure_s
        self._torch_threads, self._detect, self._on_reading = torch_threads, detect, on_reading
        self._window_s = window_s
        self._keep_s = max(BUFFER_S, measure_s + FINAL_MARGIN_S) if measure_s else BUFFER_S
        self._lock = threading.Lock()
        self._frames: queue.Queue[Frame | None] = queue.Queue()
        self._stop, self._ended, self.done = threading.Event(), threading.Event(), threading.Event()
        self._camera_off = threading.Event()                # stops only the camera thread
        self._threads: list[threading.Thread] = []
        self._hooks: list = []
        # shared, only touched with the lock
        self._error = ""
        self._picture: np.ndarray | None = None
        self._box: np.ndarray | None = None
        self._crops: list[Crop] = []
        self._run = 0                                       # goes up each time measuring starts again
        self._unbroken = 0                                  # index in _crops
        self._reading: Reading | None = None
        self._final_crops: list[Crop] | None = None
        self._final: Reading | None = None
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
        self._camera_off.set()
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
            self._camera_off.set()
            self.done.set()

    # ---- camera thread
    def _camera_loop(self) -> None:
        try:
            self._source.open(self._camera_off)
            while not self._camera_off.is_set():
                frame = self._source.read(self._camera_off)
                if frame is None:
                    break
                self._note_frame(frame)
                self._frames.put(frame)
                if self._frames.qsize() * frame.bgr.nbytes > MAX_QUEUE_BYTES:
                    raise LiveError("This computer can't keep up with the camera. Close other programs, then start again.")
                while not self._source.paced and self._frames.qsize() >= SKIP_BACKLOG and not self._camera_off.is_set():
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
        follower, skips = FaceFollower(), 0
        while not self._stop.is_set():
            try:
                frame = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            complete = frame is not None and self._is_complete(frame)
            if frame is None or complete:
                self._keep(follower.finish())
                self._end_recording(complete)
                return
            rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
            skip = self._frames.qsize() > SKIP_BACKLOG and skips < MAX_SKIPS
            skips = skips + 1 if skip else 0
            crops, lost = follower.add(rgb, frame.time, frame.arrived, None if skip else detect(rgb))
            if lost:
                self._start_again()
            self._keep(crops)
            box = follower.box
            with self._lock:
                self._box = None if box is None else square_crop(box, rgb.shape[:2])

    def _is_complete(self, frame: Frame) -> bool:
        """Live measuring has no planned end."""
        return False

    def _end_recording(self, complete: bool) -> None:
        self._ended.set()

    def _start_again(self) -> None:
        with self._lock:
            self._crops, self._unbroken, self._reading = [], 0, None
            self._run += 1

    def _keep(self, new: list[Crop]) -> None:
        if not new:
            return
        with self._lock:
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
                self._final_crops = crops[start:]           # set aside at once, so nothing can be lost

    # ---- HR thread
    def _hr_loop(self) -> None:
        torch.set_num_threads(self._torch_threads)          # must be set in the thread that calculates
        due = time.perf_counter()
        while not self._stop.is_set():
            ended = self._ended.is_set()
            with self._lock:
                final_crops, final = self._final_crops, self._final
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
        reading = measure(self._predictor, last_seconds(crops, self._window_s))
        with self._lock:
            self._calc_s.append(reading.calc_s)
            still_valid = (run == self._run and not self._stop.is_set()
                           and self._crops[-1].time - self._crops[self._unbroken].time >= MIN_UNBROKEN_S)
            if still_valid:
                self._reading = reading
        if still_valid and self._on_reading:
            self._on_reading(reading)
        return reading.calc_s

    def _finish_measurement(self, crops: list[Crop]) -> None:
        reading = measure(self._predictor, crops, final=True)
        with self._lock:
            if self._stop.is_set():
                return
            self._final = reading
        if self._on_reading:
            self._on_reading(reading)

    # ---- for the window
    def view(self) -> View:
        """What to show now."""
        with self._lock:
            error, picture, box, crops, start = self._error, self._picture, self._box, self._crops, self._unbroken
            reading, final = self._reading, self._final
            finishing = self._final_crops is not None and final is None
            recent = list(self._recent)
        view = View(picture=picture, box=box, fps=_rate([r[0] for r in recent]))
        if error:
            view.error, view.headline = error, "STOPPED"
            return view
        now_warnings = find_warnings(last_seconds(crops, CONDITION_S))
        if len(recent) > 1 and recent[-1][0] - recent[0][0] >= CONDITION_S and view.fps < MIN_FPS:
            now_warnings = [w for w in WARNINGS if w in now_warnings or w == "low_fps"]
        if final is not None:
            show_reading(view, final, [])
            return view
        unbroken = crops[-1].time - crops[start].time if crops else 0.0
        if self._measure_s and not finishing:
            view.final_countdown = max(0.0, self._measure_s - unbroken)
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
        if finishing:
            view.messages.insert(0, "Calculating final result")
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


class MeasureEngine(LiveEngine):
    """One continuous measurement: record first, then calculate one final HR per method.

    Camera, face tracking and error handling are those of LiveEngine. No model runs while recording. The clock
    starts when a face is found and does not start again: seconds without a face are missing in the result.
    """

    def __init__(self, source, predictors: dict, seconds: float, torch_threads: int = TORCH_THREADS,
                 detect: Callable[[np.ndarray], np.ndarray] | None = None,
                 on_reading: Callable[[Reading], None] | None = None):
        super().__init__(source, next(iter(predictors.values())), torch_threads=torch_threads, detect=detect,
                         on_reading=on_reading)
        self._predictors, self._seconds = predictors, seconds
        # shared, only touched with the lock
        self._started: float | None = None                  # time of the first recorded frame
        self._newest = 0.0
        self._now, self._processing_since = "", 0.0
        self._finals: list[Reading] = []

    # ---- recording (face thread)
    def _is_complete(self, frame: Frame) -> bool:
        with self._lock:
            self._newest = frame.time
            return self._started is not None and frame.time - self._started > self._seconds + 1e-6

    def _start_again(self) -> None:
        """The face was lost. Before the start: forget it. While recording: the gap stays visible in the times."""
        with self._lock:
            if self._started is None:
                self._crops = []

    def _keep(self, new: list[Crop]) -> None:
        with self._lock:
            self._cropped += len(new)
            self._skipped += sum(not c.tested for c in new)
            self._crops = self._crops + new
            while self._started is None and len(self._crops) > HALF_SMOOTH:
                first = self._crops[:HALF_SMOOTH + 1]
                if sum(c.accepted for c in first) > HALF_SMOOTH // 2:   # not just one false detection
                    self._started = first[0].time
                else:
                    self._crops = self._crops[1:]

    def _end_recording(self, complete: bool) -> None:
        if complete:
            self._camera_off.set()
            with self._lock:
                self._picture = self._box = None
            self._ended.set()
            return
        self._threads[0].join(CAMERA_SILENT_S)              # a camera error explains more than "it ended"
        if not self._stop.is_set():
            raise LiveError(f"The recording ended after {whole(self._elapsed())} of {self._seconds:.0f} s.")

    def _elapsed(self) -> float:
        return 0.0 if self._started is None else min(max(self._newest - self._started, 0.0), self._seconds)

    # ---- calculation (HR thread)
    def _hr_loop(self) -> None:
        torch.set_num_threads(self._torch_threads)
        while not self._ended.wait(0.05):
            if self._stop.is_set():
                return
        with self._lock:
            crops, self._processing_since = self._crops, time.perf_counter()
        video = build_face_video(crops)
        for method, predictor in self._predictors.items():
            with self._lock:
                self._now = method
            reading = measure_final(predictor, video, crops, method, self._seconds)
            if self._stop.is_set():
                return
            with self._lock:
                self._finals = self._finals + [reading]
                self._calc_s.append(reading.calc_s)
            if self._on_reading:
                self._on_reading(reading)
        self.done.set()

    # ---- for the window
    def view(self) -> View:
        with self._lock:
            picture, box, error, recent = self._picture, self._box, self._error, list(self._recent)
            crops, elapsed, finals = self._crops[-BOX_HISTORY:], self._elapsed(), self._finals
            started, now, since = self._started is not None, self._now, self._processing_since
        view = View(picture=picture, box=box, fps=_rate([r[0] for r in recent]))
        if len(finals) == len(self._predictors):
            phase = "done"
        elif self._ended.is_set():
            phase = "processing"
        else:
            phase = "recording" if started else "waiting"
        view.measurement = Measurement(phase, self._seconds, elapsed, list(self._predictors), now,
                                       time.perf_counter() - since if since else 0.0, finals if phase == "done" else [])
        if error:
            view.error, view.headline = error, "NO FINAL HR"
            view.measurement.finals = []
        elif phase in ("waiting", "recording"):
            view.messages = self._hints(view, last_seconds(crops, CONDITION_S), recent)
        return view

    @staticmethod
    def _hints(view: View, crops: list[Crop], recent: list) -> list[str]:
        """What the user should change now."""
        found = find_warnings(crops)
        if len(recent) > 1 and recent[-1][0] - recent[0][0] >= CONDITION_S and view.fps < MIN_FPS:
            found = [w for w in WARNINGS if w in found or w == "low_fps"]
        hints = [WARNINGS[w][1] for w in found]
        if view.picture is not None and view.box is None:
            too_dark = view.picture[::8, ::8].mean() < DARK
            hints.insert(0, WARNINGS["dark"][1] if too_dark else "No face: look at the camera")
        return list(dict.fromkeys(hints))

    def unfinished(self) -> str:
        """Why there is no final HR although no error happened, or ""."""
        if len(self._finals) == len(self._predictors) or self._error:
            return ""
        if self._ended.is_set():
            return "Closed before the calculation was finished. No final HR."
        return f"Closed after {whole(self._elapsed())} of {self._seconds:.0f} s. No final HR."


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
    view.is_final, view.wave, view.folds = reading.final, reading.wave, reading.folds
    view.clear, view.windows = reading.clear, len(result.windows)
    if reading.hr is None:
        view.headline, view.messages = "Can't measure", [reading.reason]
        return
    warnings = [w for w in WARNINGS if w in now_warnings or w in reading.warnings]
    view.hr = reading.hr
    view.level = "good" if reading.confidence == "good" and not warnings else "low"
    if warnings:
        view.headline = WARNINGS[warnings[0]][0]
        view.messages = [WARNINGS[w][1] if w in now_warnings else f"{WARNINGS[w][1]} (seen in the data used)"
                         for w in warnings]
    elif reading.confidence != "good":
        view.headline = "LOW CONFIDENCE"
    if reading.reason:
        view.messages.append(reading.reason)


def _rate(times: list[float]) -> float:
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
