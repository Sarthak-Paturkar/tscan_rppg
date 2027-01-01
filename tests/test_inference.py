"""Checks of the video -> heart rate code on input whose answer is known. Runs without pytest:

    python tests/test_inference.py

These are simulated pulses. They show that the code does what it should, not how accurate it is on people.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rppg.eval import fft_hr, to_pulse  # noqa: E402
from rppg.inference import preprocess as pre  # noqa: E402
from rppg.inference.final_hr import final_hr, fold_reading  # noqa: E402
from rppg.inference.postprocess import window_hrs  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, load_folds  # noqa: E402

FS = 30.0
FOLDS = None


class SkipTest(Exception):
    pass


def pulse_change(bpm, seconds=40, noise=0.0, slow_bpm=0, slow=0.0, seed=0):
    """What a perfect model would give for this heart rate (plus noise and a slow disturbance), and the times."""
    t = np.arange(int(seconds * FS)) / FS
    phase = 2 * np.pi * bpm / 60 * t
    change = np.diff(np.sin(phase) + 0.3 * np.sin(2 * phase + 0.9), append=0.0)
    change[-1] = change[-2]
    change /= change.std()
    rng = np.random.default_rng(seed)
    return change + noise * rng.standard_normal(len(t)) + slow * np.sqrt(2) * np.sin(2 * np.pi * slow_bpm / 60 * t), t


def predictor():
    global FOLDS
    if FOLDS is None:
        FOLDS = load_folds(ROOT / "checkpoints")
    return HeartRatePredictor(FOLDS)


def result(windows, seconds=40.0):
    """(HR, confidence, reason) when all five folds and the combined wave show these windows."""
    r = final_hr(windows, [fold_reading(k, windows) for k in range(5)] if windows else [], seconds, seconds)
    return r.hr, r.confidence, "; ".join(r.reasons)


def face_video(crops, fps=FS):
    n = len(crops)
    seg = np.zeros(n, int)
    return pre.FaceVideo(pre.to_model_input(crops, seg), crops, np.arange(n) / fps, seg, np.ones(n, bool),
                         fps, 1.0, n / fps, (640, 480), False)


# ------------------------------------------------------------------ post-processing
def test_known_heart_rates():
    for noise in (0.0, 1.0):
        for bpm in (45, 60, 90, 120, 150):
            hr, conf, why = result(window_hrs(*pulse_change(bpm, noise=noise)))
            assert hr is not None and abs(hr - bpm) <= 2, (bpm, noise, hr, why)
            assert conf == ("low" if bpm < 50 else "good"), (bpm, noise, conf)


def test_high_hr_is_not_read_as_breathing():
    """The 40-45 bpm problem: a 120 bpm pulse with a weaker 42 per minute rhythm on top."""
    change, t = pulse_change(120, slow_bpm=42, slow=0.6)
    old = fft_hr(to_pulse(change, FS, is_diff=True), FS)
    new, _, _ = result(window_hrs(change, t))
    assert abs(old - 42) <= 3, f"the old method was expected to fail here but gave {old:.0f}"
    assert abs(new - 120) <= 2, new


def test_noise_is_never_good():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        hr, conf, _ = result(window_hrs(rng.standard_normal(1200), np.arange(1200) / FS))
        assert conf != "good", (seed, hr)


def test_changing_heart_rate_is_followed():
    t = np.arange(1800) / FS
    bpm = 140 - 0.5 * t                      # 140 falls to 110 in one minute, as after exercise
    change = np.diff(np.sin(2 * np.pi * np.cumsum(bpm) / 60 / FS), append=0.0)
    ws = window_hrs(change + 0.1 * np.random.default_rng(0).standard_normal(1800), t)
    err = [abs(w.hr - (140 - 0.5 * (w.start + w.end) / 2)) for w in ws]
    assert max(err) <= 4, max(err)


def test_too_short():
    change, t = pulse_change(80, seconds=8)
    hr, conf, why = result(window_hrs(change, t))
    assert hr is None and conf == "none" and "12 seconds" in why


# ------------------------------------------------------------------ preprocessing
def test_model_input_matches_training_formula():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 256, (50, 36, 36, 3), dtype=np.uint8)
    seg = np.r_[np.zeros(20, int), np.ones(30, int)]
    x = pre.to_model_input(c, seg)
    roi = c.astype(np.float32)
    app = ((roi - roi.mean()) / roi.std()).transpose(0, 3, 1, 2)
    mot, valid = np.zeros_like(roi), np.zeros(50, bool)
    same = seg[1:] == seg[:-1]                  # same lines as stage_inputs() in ubfc_tscan_prep.py
    mot[:-1][same] = ((roi[1:] - roi[:-1]) / (roi[1:] + roi[:-1] + 1e-7))[same]
    valid[:-1] = same
    mot[valid] /= mot[valid].std()
    assert np.allclose(x[:, 3:], app, atol=1e-5) and np.allclose(x[:, :3], mot.transpose(0, 3, 1, 2), atol=1e-5)
    assert not x[19, :3].any() and not x[49, :3].any()


def test_time_gap_splits_the_video():
    t = np.r_[np.arange(10) / 30, 1 + np.arange(10) / 30]
    assert pre.split_at_gaps(t).tolist() == [0] * 10 + [1] * 10


def test_tracking_ignores_other_faces_and_fills_misses():
    boxes = [np.array([[100, 100, 80, 80]]) for _ in range(100)]
    boxes[40] = np.zeros((0, 4), int)                                   # missed
    boxes[50] = np.array([[400, 300, 60, 60], [102, 100, 80, 80]])      # second person
    boxes[60] = np.array([[400, 300, 80, 80]])                          # only a wrong box
    crop, ok, missed = pre.track_face(boxes, (480, 640))
    assert not ok[40] and not ok[60] and ok[50] and missed[40] == 1
    assert np.allclose(crop, [80, 80, 120, 120], atol=1)


def test_60_fps_becomes_30():
    t = np.arange(600) / 60
    c = np.broadcast_to(np.arange(600)[:, None, None, None] % 200, (600, 36, 36, 3)).astype(np.uint8)
    c2, t2, u2, changed = pre.match_frame_rate(c, t, np.ones(600, bool))
    assert changed and len(c2) == 300 and u2.all() and abs(pre.measured_fps(t2) - 30) < 0.1
    c3, _, _, changed = pre.match_frame_rate(c, np.arange(600) / 30, np.ones(600, bool))
    assert not changed and c3 is c


def test_video_without_a_face():
    (ROOT / "results").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as d:        # stays inside the project folder
        p = Path(d) / "grey.avi"
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
        if not w.isOpened():
            raise SkipTest("this OpenCV can't write a test video")
        for i in range(40):
            w.write(np.full((240, 320, 3), 100 + i % 3, np.uint8))
        w.release()
        r = predictor().predict(p)
        assert r.hr is None and "No face" in r.reason, r.reason


# ------------------------------------------------------------------ with the trained models
def test_checkpoints():
    p = predictor()
    assert len({f.name for f in p.folds}) == len(p.folds)
    x = np.random.default_rng(0).standard_normal((20, 6, 36, 36)).astype(np.float32)
    out = p.model_output(x)
    assert out.shape == (len(p.folds), 20) and np.array_equal(out, p.model_output(x))
    if len(p.folds) > 1:
        assert not np.allclose(out[0], out[1])


def test_still_picture():
    rng = np.random.default_rng(0)
    one = cv2.GaussianBlur(rng.integers(60, 220, (36, 36, 3), dtype=np.uint8), (9, 9), 3)
    still = np.repeat(one[None], 900, 0)
    r = predictor().predict_faces(face_video(still))
    assert r.hr is None and "never changes" in r.reason
    mp4 = still.copy()                          # what MP4 compression does: a few pixels change every 12th frame
    for i in range(0, 900, 12):
        mp4[i:i + 12, 10:20, 10 + (i // 12) % 2] += 1
    r = predictor().predict_faces(face_video(mp4))
    assert r.hr is None and "never changes" in r.reason
    noisy = np.clip(still + rng.normal(0, 1.5, still.shape), 0, 255).round().astype(np.uint8)    # photo + camera noise
    r = predictor().predict_faces(face_video(noisy))
    assert r.confidence != "good", (r.hr, r.reason)


def test_low_frame_rate_uses_both_passes():
    """12 fps: a 12 s window has fewer than 180 frames. The old code ran one normal pass here."""
    p, seen = predictor(), []
    crops = np.random.default_rng(0).integers(0, 256, (160, 36, 36, 3), dtype=np.uint8)
    hooks = [f.model.register_forward_pre_hook(lambda _, a: seen.append(len(a[0]))) for f in p.folds]
    r = p.predict_faces(face_video(crops, fps=12.0))
    for h in hooks:
        h.remove()
    assert seen == [160, 150] * 5 and r.windows and any("12.0 fps" in w for w in r.warnings)


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except SkipTest as e:
            skipped += 1
            print(f"SKIP  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e!r}")
    print(f"\n{len(tests) - failed - skipped}/{len(tests)} passed, {skipped} skipped")
    sys.exit(1 if failed else 0)
