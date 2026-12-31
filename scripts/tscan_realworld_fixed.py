"""Your overlapping-window TS-CAN script (tscan_realworld.py) with the preprocessing corrected.

    python scripts/tscan_realworld_fixed.py --checkpoint checkpoints/tscan_fold1.pth --mode video --video input_videos/a.mp4
    python scripts/tscan_realworld_fixed.py --checkpoint checkpoints/tscan_fold1.pth --mode webcam        (Q = quit)

NOT changed: one checkpoint, 180-frame windows, stride 90, averaging of overlaps, cumulative sum, detrend
lambda 100, 0.6-3.3 Hz band-pass, strongest frequency = heart rate.

Corrected, so that the model gets the same kind of input as in training (preprocess.py does steps 1-7):
  1. Face detection keeps the picture's shape. Before, every frame was squashed to 320x240 and portrait faces were missed.
  2. The video is read twice and only the 36x36 crops are kept. Before, all full-size frames stayed in memory.
  3. Frame times are measured. Before, the fps written in the file or reported by the camera was trusted.
  4. Pauses above 0.1 s split the signal. Before, the jump across a pause was treated as motion.
  5. Videos above 33 fps are brought to 30 fps, because the model was trained on 23-30 fps.
  6. The face to follow is chosen from the whole video. Before, one false box in the first frame could be followed.
  7. Box smoothing at the start and end repeats the edge value. Before, it filled in zeros, which made the box too small.
  8. Every window starts on a multiple of 10 frames, the group size of TS-CAN. Before, the last window did not.
     Up to 9 frames at the end are not used.
  9. Webcam: the picture keeps running while the heart rate is calculated. Before, frames were lost each time.

This method has no signal quality check, so it can also show a number when there is no usable pulse.
Research software, not a medical device.
"""
from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rppg.eval.postprocess import fft_hr, to_pulse  # noqa: E402
from rppg.inference import preprocess as pre  # noqa: E402
from rppg.models.tscan import TSCAN  # noqa: E402

WINDOW = 180
STRIDE = 90
FRAME_DEPTH = 10
HR_BAND = (0.6, 3.3)
DETREND_LAMBDA = 100.0
LIVE_FRAMES = 360           # the webcam mode uses the newest 360 frames, as before
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    state = next((checkpoint[k] for k in ("model_state_dict", "state_dict", "model") if k in checkpoint), checkpoint)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model = TSCAN(img_size=pre.SIZE, frame_depth=FRAME_DEPTH)
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


# ------------------------------------------------------------------ your method
def window_starts(n):
    """Starts of the 180-frame windows for n frames (n is a multiple of 10); the last window ends at frame n."""
    starts = list(range(0, n - WINDOW + 1, STRIDE))
    if starts[-1] != n - WINDOW:
        starts.append(n - WINDOW)
    return starts


@torch.inference_mode()
def predict_overlapping(model, inputs):
    n = len(inputs)
    total, count = np.zeros(n), np.zeros(n)
    for a in window_starts(n):
        x = torch.from_numpy(inputs[a:a + WINDOW]).to(DEVICE)
        total[a:a + WINDOW] += model(x).reshape(-1).cpu().numpy()
        count[a:a + WINDOW] += 1
    return total / count


def estimate_hr(prediction, fs):
    if HR_BAND[1] >= fs / 2:
        raise pre.VideoError(f"{fs:.1f} fps is too slow to measure up to {HR_BAND[1] * 60:.0f} bpm.")
    pulse = to_pulse(prediction, fs, is_diff=True, lam=DETREND_LAMBDA, band=HR_BAND)
    return fft_hr(pulse, fs, band=HR_BAND), pulse


def heart_rate(model, inputs, times, segment, usable):
    """Model input of a whole video -> (HR in bpm, list of (times, prediction, pulse), one per unbroken part).

    With several unbroken parts, the HR is their average, weighted by length.
    """
    if not usable.all():
        raise pre.VideoError(f"The face was missing for more than {pre.MAX_MISSED} frames in a row.")
    parts, hrs = [], []
    for s in np.unique(segment):
        i = np.flatnonzero(segment == s)
        i = i[:len(i) // FRAME_DEPTH * FRAME_DEPTH]
        if len(i) < WINDOW:
            continue
        prediction = predict_overlapping(model, inputs[i])
        t = times[i]
        hr, pulse = estimate_hr(prediction, (len(t) - 1) / (t[-1] - t[0]))
        hrs.append(hr)
        parts.append((t, prediction, pulse))
    if not parts:
        raise pre.VideoError(f"No unbroken part of at least {WINDOW} frames (about 6 seconds).")
    return float(np.average(hrs, weights=[len(p[0]) for p in parts])), parts


def predict_faces(model, video):
    """HR for a video that preprocess_video() has already prepared."""
    if pre.is_still(video.crops):
        raise pre.VideoError("The picture never changes (a photo or a frozen video).")
    return heart_rate(model, video.inputs, video.times, video.segment, video.usable)


# ------------------------------------------------------------------ recorded video
def run_video(model, path, output):
    print("Reading the video and finding the face ...", flush=True)
    video = pre.preprocess_video(path)
    hr, parts = predict_faces(model, video)
    out = Path(output) / Path(path).stem
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "signal.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["part", "time_s", "predicted_change", "pulse"])
        for k, part in enumerate(parts):
            w.writerows([k, f"{t:.4f}", f"{p:.6f}", f"{b:.6f}"] for t, p, b in zip(*part))
    text = (f"Video: {path}\nMeasured fps: {video.fps:.2f}\nFace found: {100 * video.face_found:.0f}% of frames\n"
            f"Unbroken parts used: {len(parts)}\nEstimated HR: {hr:.1f} bpm\n")
    (out / "result.txt").write_text(text, encoding="utf-8")
    print(text + f"Saved in: {out}")


# ------------------------------------------------------------------ webcam
def live_heart_rate(model, detector, frames):
    """frames: list of [picture, time, boxes or None]. Boxes are remembered, so each frame is searched only once."""
    for f in frames:
        if f[2] is None:
            f[2] = pre.detect_faces(detector, cv2.cvtColor(f[0], cv2.COLOR_BGR2RGB))
    crop, _, missed = pre.track_face([f[2] for f in frames], frames[0][0].shape[:2])
    crops = np.stack([pre.crop_one(cv2.cvtColor(f[0], cv2.COLOR_BGR2RGB), c) for f, c in zip(frames, crop)])
    crops, t, usable, _ = pre.match_frame_rate(crops, np.array([f[1] for f in frames]), missed <= pre.MAX_MISSED)
    if pre.is_still(crops):
        raise pre.VideoError("The picture never changes.")
    segment = np.zeros(len(crops), int)         # run_webcam() starts again after a pause, so this is one part
    return heart_rate(model, pre.to_model_input(crops, segment), t, segment, usable)[0]


class LiveEngine:
    """Collects frames and calculates in a second thread, so that the camera never has to wait."""

    def __init__(self, model):
        self.model, self.detector = model, pre.load_detector()
        self.frames = deque(maxlen=LIVE_FRAMES)
        self.new = 0
        self.worker = None
        self.text = "Collecting frames ..."

    def add(self, picture, t):
        if self.frames and t - self.frames[-1][1] > pre.GAP_S:
            self.frames.clear()                 # the camera paused: do not join the two sides
            self.new = 0
            self.text = "Camera paused, collecting again ..."
        self.frames.append([picture, t, None])
        self.new += 1
        busy = self.worker is not None and self.worker.is_alive()
        if len(self.frames) >= WINDOW + FRAME_DEPTH and self.new >= STRIDE and not busy:
            self.new = 0
            self.worker = threading.Thread(target=self._calculate, args=(list(self.frames),), daemon=True)
            self.worker.start()

    def _calculate(self, frames):
        try:
            fps = (len(frames) - 1) / (frames[-1][1] - frames[0][1])
            hr = live_heart_rate(self.model, self.detector, frames)
            self.text = f"Estimated HR: {hr:.0f} bpm  ({fps:.0f} fps)"
        except Exception as e:  # noqa: BLE001  shown in the window; the next calculation may work
            self.text = str(e)
        print(self.text, flush=True)


def run_webcam(model, camera):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise pre.VideoError("Could not open the webcam. Close other programs that use it.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)      # same size as the training videos
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    engine = LiveEngine(model)
    print("Webcam started. Press Q in the window to quit.")
    try:
        while True:
            ok, picture = cap.read()
            t = time.perf_counter()
            if not ok:
                print("The webcam stopped sending pictures.")
                break
            engine.add(picture, t)
            shown = picture.copy()
            cv2.putText(shown, engine.text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("TS-CAN overlapping windows", shown)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode", choices=["video", "webcam"], required=True)
    ap.add_argument("--video")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--output", default=str(ROOT / "results" / "realworld"))
    args = ap.parse_args()
    if args.mode == "video" and not args.video:
        ap.error("--video is required for video mode")
    try:
        model = load_model(args.checkpoint)
        if args.mode == "video":
            run_video(model, args.video, args.output)
        else:
            run_webcam(model, args.camera)
    except pre.VideoError as e:
        print(f"No result: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
