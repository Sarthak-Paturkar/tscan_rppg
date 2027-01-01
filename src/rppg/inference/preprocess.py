"""Preprocessing: a recorded face video -> TS-CAN input, made the same way as the training data.

The model only works on input that looks like what it was trained on, so every step and every number
below is copied from ubfc_tscan_prep.py (the script that prepared UBFC-rPPG).

  1. read_faces      go through the video once; for each frame store its time and all face boxes
  2. track_face      follow one face, fill missed frames, smooth the box so the crop does not shake
  3. crop_faces      go through the video again; cut the face out and shrink it to 36x36 pixels
  4. to_model_input  6 numbers per pixel: 3 for motion (change to the next frame), 3 for appearance

The video is read twice so that full-size frames never have to be kept in memory.

Two things training did not need, because UBFC is always 640x480 at 23-30 fps:
  * any picture size, also portrait: the face detector gets a copy whose SHORTER side is 240 px. For
    640x480 this is exactly the 320x240 copy used in training.
  * fast videos (e.g. 60 fps phones) are brought to 30 fps, because "change to the next frame" means
    something else when the next frame comes twice as early. See match_frame_rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

SIZE = 36                   # model input is 36x36 pixels
DETECT_SHORT_SIDE = 240     # face detector works on a small copy
BOX_SCALE = 1.5             # crop = 1.5 x face size
SMOOTH_FRAMES = 31          # running median over the box position
MAX_JUMP = 0.5              # a box further away than half a face width is another face or a mistake
SIZE_RATIO = (0.67, 1.5)    # so is a box of a very different size
GAP_S = 0.10                # a longer pause between two frames cuts the video into separate parts
MAX_MISSED = 30             # more missed face frames than this in a row: that part is not used
EPS = 1e-7
TRAIN_FPS = (23.0, 30.5)    # frame rates in the training data
STILL_CHANGE = 0.05         # grey levels. Real faces changed 0.26 or more per frame, a photo saved as MP4 0.003
MAX_FPS = 33.0              # above this the video is brought down to TARGET_FPS
TARGET_FPS = 30.0


class VideoError(RuntimeError):
    """The video can't be used. The message says why, in words meant for the user."""


@dataclass
class FaceVideo:
    """Everything the next steps need. n = number of frames (after match_frame_rate)."""
    inputs: np.ndarray          # (n, 6, 36, 36) float32: channels 0-2 motion, 3-5 appearance
    crops: np.ndarray           # (n, 36, 36, 3) the small RGB face pictures
    times: np.ndarray           # (n,) seconds
    segment: np.ndarray         # (n,) part number; a new part starts after a time gap
    usable: np.ndarray          # (n,) False where the face was lost for too long
    fps: float                  # frames per second as recorded
    face_found: float           # share of recorded frames with an accepted face, 0..1
    seconds: float
    frame_size: tuple           # (width, height) as shown
    resampled: bool             # True if match_frame_rate changed the frame rate


@lru_cache(maxsize=16)
def _gamma_lookup_table(gamma: float) -> np.ndarray:
    values = np.arange(256, dtype=np.float64) / 255.0
    return np.rint(255.0 * np.power(values, gamma)).clip(0, 255).astype(np.uint8).reshape(256, 1)


def gamma_lookup_table(gamma: float) -> np.ndarray:
    """Return the cached 8-bit LUT for a finite, positive gamma value."""
    value = float(gamma)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("gamma must be a finite number greater than zero")
    return _gamma_lookup_table(value)


def gamma_correct_rgb(rgb: np.ndarray, gamma: float) -> np.ndarray:
    """Apply the same OpenCV LUT to each RGB channel without changing order or shape."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("gamma correction expects an HxWx3 uint8 RGB image")
    lookup = gamma_lookup_table(gamma)
    return rgb if float(gamma) == 1.0 else cv2.LUT(rgb, lookup)


def gamma_correct_crops(crops: np.ndarray, gamma: float) -> np.ndarray:
    """Apply one cached gamma LUT to every (height, width, RGB) crop."""
    if crops.dtype != np.uint8 or crops.ndim != 4 or crops.shape[3] != 3:
        raise ValueError("gamma correction expects an NxHxWx3 uint8 RGB array")
    lookup = gamma_lookup_table(gamma)
    if float(gamma) == 1.0 or len(crops) == 0:
        return crops
    return np.stack([cv2.LUT(crop, lookup) for crop in crops])


def gamma_correct_video(video: FaceVideo, gamma: float) -> FaceVideo:
    """Create model inputs from the same cropped frames and timeline using another gamma value."""
    crops = gamma_correct_crops(video.crops, gamma)
    return FaceVideo(to_model_input(crops, video.segment), crops, video.times, video.segment, video.usable,
                     video.fps, video.face_found, video.seconds, video.frame_size, video.resampled)


# ------------------------------------------------------------------ step 1
def load_detector() -> "cv2.CascadeClassifier":
    if not hasattr(cv2, "CascadeClassifier"):
        raise VideoError(f"OpenCV {cv2.__version__} has no CascadeClassifier (the face detector). "
                         "Run: pip install opencv-python-headless==4.10.0.84")
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if det.empty():
        raise VideoError("The face detector file did not load. Reinstall opencv-python-headless==4.10.0.84")
    return det


def detect_faces(detector, rgb: np.ndarray) -> np.ndarray:
    """All face boxes in one frame as (k, 4) integers: x, y, width, height in full-size pixels."""
    h, w = rgb.shape[:2]
    k = DETECT_SHORT_SIDE / min(h, w)
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (int(round(w * k)), int(round(h * k))),
                       interpolation=cv2.INTER_AREA)
    boxes = detector.detectMultiScale(small, 1.1, 5, minSize=(30, 30))
    return (np.asarray(boxes, dtype=float).reshape(-1, 4) / k).astype(int)


def read_faces(path: Path, progress=None):
    """First pass. Returns (boxes per frame, times in s, (height, width))."""
    detector = load_detector()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"Could not open the video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    boxes, times, shape = [], [], None
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
        boxes.append(detect_faces(detector, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        shape = bgr.shape[:2]
        if progress and len(boxes) % 100 == 0:
            progress(len(boxes), total)
    cap.release()
    if not boxes:
        raise VideoError(f"The video has no readable frames: {path}")
    t = np.asarray(times)
    if len(t) > 1 and (not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        # the file stores no usable frame times: assume evenly spaced frames
        if not (np.isfinite(fps) and fps > 0):
            raise VideoError("The file says neither its frame times nor its frame rate, so BPM can't be calculated.")
        t = np.arange(len(boxes)) / fps
    return boxes, t, shape


# ------------------------------------------------------------------ step 2
def track_face(boxes: list, shape: tuple):
    """One smooth square crop per frame.

    Returns (crop, accepted, missed): crop (n, 4) x, y, side, side; accepted: True where a detected box
    was used; missed: how many frames in a row the face has been missing.
    """
    n = len(boxes)
    largest = [max(b, key=lambda z: z[2] * z[3]) for b in boxes if len(b)]
    if not largest:
        raise VideoError("No face was found in the video.")
    prev = np.median(np.asarray(largest), axis=0).astype(float)      # typical face, not thrown off by a few mistakes
    raw = np.full((n, 4), np.nan)
    for i, frame_boxes in enumerate(boxes):
        centre = prev[:2] + prev[2:] / 2
        best, best_dist = None, np.inf
        for b in frame_boxes:
            dist = np.hypot(*(b[:2] + b[2:] / 2 - centre)) / prev[2]
            if dist <= MAX_JUMP and SIZE_RATIO[0] <= b[2] / prev[2] <= SIZE_RATIO[1] and dist < best_dist:
                best, best_dist = b, dist
        if best is not None:
            raw[i] = best
            prev = best.astype(float)
    accepted = np.isfinite(raw[:, 0])
    if not accepted.any():
        raise VideoError("A face was seen, but it could not be followed through the video.")

    idx = np.arange(n)

    def smooth(v):      # straight line across missed frames, then running median
        return ndimage.median_filter(np.interp(idx, idx[accepted], v[accepted]), size=SMOOTH_FRAMES, mode="nearest")

    cx, cy = smooth(raw[:, 0] + raw[:, 2] / 2), smooth(raw[:, 1] + raw[:, 3] / 2)
    w, h = smooth(raw[:, 2]), smooth(raw[:, 3])
    height, width = shape
    side = np.minimum(BOX_SCALE * np.maximum(w, h), min(width, height))
    x0 = np.clip(cx - side / 2, 0, width - side)
    y0 = np.clip(cy - side / 2, 0, height - side)
    missed, run = np.zeros(n, int), 0
    for i in range(n):
        run = 0 if accepted[i] else run + 1
        missed[i] = run
    return np.c_[x0, y0, side, side], accepted, missed


# ------------------------------------------------------------------ step 3
def crop_one(rgb: np.ndarray, box: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    side = max(2, min(int(round(box[2])), w, h))
    x = min(max(int(round(box[0])), 0), w - side)
    y = min(max(int(round(box[1])), 0), h - side)
    return cv2.resize(rgb[y:y + side, x:x + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def crop_faces(path: Path, crop: np.ndarray) -> np.ndarray:
    """Second pass. Returns (n, 36, 36, 3) uint8 RGB."""
    out = np.empty((len(crop), SIZE, SIZE, 3), np.uint8)
    cap = cv2.VideoCapture(str(path))
    for i, box in enumerate(crop):
        ok, bgr = cap.read()
        if not ok:
            raise VideoError(f"The video stopped at frame {i} of {len(crop)} when it was read the second time.")
        out[i] = crop_one(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), box)
    cap.release()
    return out


# ------------------------------------------------------------------ frame rate
def split_at_gaps(t: np.ndarray) -> np.ndarray:
    seg = np.zeros(len(t), int)
    seg[1:] = np.cumsum(np.diff(t) > GAP_S)
    return seg


def measured_fps(t: np.ndarray) -> float:
    return float(1.0 / np.median(np.diff(t))) if len(t) > 1 else 0.0


def match_frame_rate(crops, t, usable):
    """Bring a fast video (above MAX_FPS) to 30 fps by averaging the frames that fall into each 1/30 s.

    Slow videos are left alone: frames that were never recorded can't be brought back.
    Returns (crops, times, usable, changed).
    """
    if measured_fps(t) <= MAX_FPS:
        return crops, t, usable, False
    seg = split_at_gaps(t)
    c_out, t_out, u_out = [], [], []
    for s in np.unique(seg):
        i = np.flatnonzero(seg == s)
        slot = np.floor((t[i] - t[i[0]]) * TARGET_FPS + 1e-6).astype(int)
        slots, inverse, count = np.unique(slot, return_inverse=True, return_counts=True)
        total = np.zeros((len(slots), *crops.shape[1:]), np.float32)
        np.add.at(total, inverse, crops[i].astype(np.float32))
        c_out.append(total / count[:, None, None, None])
        t_out.append(np.bincount(inverse, weights=t[i]) / count)
        u_out.append(np.bincount(inverse, weights=usable[i]) == count)
    return np.concatenate(c_out), np.concatenate(t_out), np.concatenate(u_out), True


def is_still(crops: np.ndarray) -> bool:
    """True for a photo or a frozen video. MP4 compression redraws such a picture at a steady rhythm, which
    looked like a clear pulse of 150 bpm in a test, so it has to be caught before the model."""
    if len(crops) < 2:
        return True
    x = crops.astype(np.float32)
    return bool(np.median(np.abs(x[1:] - x[:-1]).mean(axis=(1, 2, 3))) < STILL_CHANGE)


# ------------------------------------------------------------------ step 4
def to_model_input(crops: np.ndarray, segment: np.ndarray) -> np.ndarray:
    """(n, 36, 36, 3) -> (n, 6, 36, 36) float32.

    motion      (next - this) / (next + this), then divided by its standard deviation. This is where the
                pulse is. The last frame of each part has no next frame and gets 0.
    appearance  (frame - mean) / standard deviation, over the whole video. Shows the model where the skin is.
    """
    x = crops.astype(np.float32)
    appearance = (x - x.mean()) / max(float(x.std()), EPS)
    motion = np.zeros_like(x)
    has_next = np.zeros(len(x), bool)
    has_next[:-1] = segment[1:] == segment[:-1]
    i = np.flatnonzero(has_next)
    motion[i] = (x[i + 1] - x[i]) / (x[i + 1] + x[i] + EPS)
    if len(i):
        sd = float(motion[i].std())
        motion[i] = motion[i] / sd if sd > EPS else 0.0
    out = np.concatenate([motion, appearance], axis=3).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(np.nan_to_num(out), dtype=np.float32)


def preprocess_video(path, times: np.ndarray | None = None, progress=None) -> FaceVideo:
    """All steps. times: true frame times, if they are known better than from the file (UBFC ground truth)."""
    path = Path(path)
    if not path.exists():
        raise VideoError(f"File not found: {path}")
    boxes, t, shape = read_faces(path, progress)
    if times is not None:
        if len(times) != len(boxes):
            raise VideoError(f"{len(times)} frame times were given for {len(boxes)} frames.")
        t = np.asarray(times, dtype=float)
    crop, accepted, missed = track_face(boxes, shape)
    crops = crop_faces(path, crop)
    fps, seconds = measured_fps(t), float(t[-1] - t[0])
    crops, t, usable, changed = match_frame_rate(crops, t, missed <= MAX_MISSED)
    segment = split_at_gaps(t)
    return FaceVideo(to_model_input(crops, segment), crops, t, segment, usable, fps, float(accepted.mean()),
                     seconds, (shape[1], shape[0]), changed)
