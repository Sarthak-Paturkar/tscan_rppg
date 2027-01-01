"""One 60 s webcam measurement: camera, face tracking, recording and calculation. The window is in window.py.

Three threads share one lock:

  camera  reads every frame and notes its time at once
  face    finds the face, waits 15 frames for the smoothing, keeps only the 36x36 crop
  HR      starts after the recording and runs the same code as for recorded videos, once

Preprocessing, models and the final HR rule are those of recorded videos. What is new here is only what a camera
needs: following the face without knowing the future, repairing arrival times, and warnings about the recording.
Pictures stay in memory and are never written to disk.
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

from .final_hr import whole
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

# measurement
MEASURE_S = 60.0                # length of the recording
WAVE_S = 8.0                    # pulse wave shown
TORCH_THREADS = 2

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
    """The measurement can't go on. The message is meant for the user."""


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
class Reading:
    """The result of a measurement, with what was seen while recording."""
    result: Result
    warnings: list[str]         # keys of WARNINGS seen in the recording
    wave: np.ndarray            # last seconds of the combined pulse
    fps: float
    calc_s: float
    recorded_s: float

    @property
    def hr(self) -> float | None:
        return self.result.hr

    @property
    def confidence(self) -> str:
        """The confidence of the final HR rule, but never "good" with a warning."""
        return "low" if self.result.confidence == "good" and self.warnings else self.result.confidence


@dataclass
class View:
    """Everything the window has to draw."""
    phase: str = "waiting"              # "waiting", "recording", "processing" or "done"
    seconds: float = MEASURE_S          # planned length
    elapsed: float = 0.0
    picture: np.ndarray | None = None
    box: np.ndarray | None = None       # x, y, side, side in picture pixels
    fps: float = 0.0
    messages: list[str] = field(default_factory=list)
    processing_s: float = 0.0
    final: Reading | None = None
    error: str = ""


@dataclass
class Stats:
    """Can the computer keep up?"""
    frames: int = 0
    crops: int = 0
    camera_fps: float = 0.0             # frames per second of real time
    max_waiting: int = 0
    mean_waiting: float = 0.0
    skipped_share: float = 0.0          # frames cropped without their own face detection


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


def pulse_wave(t: np.ndarray, change: np.ndarray) -> np.ndarray:
    """The last seconds of a predicted pulse, for display."""
    if len(t) <= 30:                                        # too short for the filter
        return np.zeros(0)
    wave = to_pulse(change, (len(t) - 1) / (t[-1] - t[0]), is_diff=True)
    return wave[t >= t[-1] - WAVE_S]


def measure(predictor: HeartRatePredictor, crops: list[Crop], recorded_s: float) -> Reading:
    """The final HR of a recording. The models run once."""
    start = time.perf_counter()
    video = build_face_video(crops)
    result = predictor.predict_faces(video, recorded_s)
    wave = pulse_wave(*result.parts[-1]) if result.parts else np.zeros(0)
    return Reading(result, recording_warnings(crops), wave, video.fps, time.perf_counter() - start, recorded_s)


# ------------------------------------------------------------------ engine
class MeasureEngine:
    """One continuous measurement: record first, then calculate the final HR. No model runs while recording.

    The clock starts when a face is found and does not start again: seconds without a face are missing in the
    result. The window calls view() as often as it likes.
    """

    def __init__(self, source, predictor: HeartRatePredictor, seconds: float = MEASURE_S, torch_threads: int = TORCH_THREADS,
                 detect: Callable[[np.ndarray], np.ndarray] | None = None):
        self._source, self._predictor, self._seconds = source, predictor, seconds
        self._torch_threads, self._detect = torch_threads, detect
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
        self._started: float | None = None                  # time of the first recorded frame
        self._newest = 0.0
        self._processing_since = 0.0
        self._final: Reading | None = None
        self._recent: deque[tuple[float, float]] = deque()
        self._first_arrival = self._last_arrival = 0.0
        self._count = self._cropped = self._skipped = self._waiting_sum = self._waiting_max = 0

    # ---- start and stop
    def start(self) -> None:
        for fold in self._predictor.folds:      # lets a long calculation end early on closing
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
                self._final = None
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

    # ---- HR thread
    def _hr_loop(self) -> None:
        torch.set_num_threads(self._torch_threads)          # must be set in the thread that calculates
        while not self._ended.wait(0.05):
            if self._stop.is_set():
                return
        with self._lock:
            crops, self._processing_since = self._crops, time.perf_counter()
        final = measure(self._predictor, crops, self._seconds)
        if self._stop.is_set():
            return
        with self._lock:
            self._final = final
        self.done.set()

    # ---- for the window
    def view(self) -> View:
        """What to show now."""
        with self._lock:
            picture, box, error, recent = self._picture, self._box, self._error, list(self._recent)
            crops, elapsed, final = self._crops[-BOX_HISTORY:], self._elapsed(), self._final
            started, since = self._started is not None, self._processing_since
        phase = "done" if final else "processing" if self._ended.is_set() else "recording" if started else "waiting"
        view = View(phase, self._seconds, elapsed, picture, box, _rate([r[0] for r in recent]), final=final, error=error)
        if since and not final:
            view.processing_s = time.perf_counter() - since
        if not error and phase in ("waiting", "recording"):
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

    def stats(self) -> Stats:
        with self._lock:
            span = self._last_arrival - self._first_arrival
            return Stats(self._count, self._cropped, (self._count - 1) / span if span > 0 else 0.0,
                         self._waiting_max, self._waiting_sum / max(self._count, 1),
                         self._skipped / max(self._cropped, 1))

    def unfinished(self) -> str:
        """Why there is no final result although no error happened, or ""."""
        if self._final or self._error:
            return ""
        if self._ended.is_set():
            return "Closed before the calculation was finished. No final HR."
        return f"Closed after {whole(self._elapsed())} of {self._seconds:.0f} s. No final HR."


def _rate(times: list[float]) -> float:
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
