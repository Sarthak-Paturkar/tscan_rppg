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
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rppg.eval import fft_hr, to_pulse  # noqa: E402
from rppg.inference import preprocess as pre  # noqa: E402
from rppg.inference.postprocess import WindowHR, fold_diagnostics, overall_hr, window_hrs  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, find_folds  # noqa: E402
from compare_window_durations import duration_metrics, reference_hr, slice_face_video  # noqa: E402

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
        FOLDS, _ = find_folds(ROOT / "checkpoints")
    if not FOLDS:
        raise SkipTest("no trained checkpoint in checkpoints/")
    return HeartRatePredictor(FOLDS)


def face_video(crops, fps=FS):
    n = len(crops)
    seg = np.zeros(n, int)
    return pre.FaceVideo(pre.to_model_input(crops, seg), crops, np.arange(n) / fps, seg, np.ones(n, bool),
                         fps, 1.0, n / fps, (640, 480), False)


# ------------------------------------------------------------------ post-processing
def test_known_heart_rates():
    for noise in (0.0, 1.0):
        for bpm in (45, 60, 90, 120, 150):
            hr, conf, why = overall_hr(window_hrs(*pulse_change(bpm, noise=noise)))
            assert hr is not None and abs(hr - bpm) <= 2, (bpm, noise, hr, why)
            assert conf == ("low" if bpm < 50 else "good"), (bpm, noise, conf)


def test_high_hr_is_not_read_as_breathing():
    """The 40-45 bpm problem: a 120 bpm pulse with a weaker 42 per minute rhythm on top."""
    change, t = pulse_change(120, slow_bpm=42, slow=0.6)
    old = fft_hr(to_pulse(change, FS, is_diff=True), FS)
    new, _, _ = overall_hr(window_hrs(change, t))
    assert abs(old - 42) <= 3, f"the old method was expected to fail here but gave {old:.0f}"
    assert abs(new - 120) <= 2, new


def test_noise_is_never_good():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        hr, conf, _ = overall_hr(window_hrs(rng.standard_normal(1200), np.arange(1200) / FS))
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
    hr, conf, why = overall_hr(window_hrs(change, t))
    assert hr is None and conf == "none" and "12 seconds" in why


def test_fold_diagnostics_match_existing_agreement_rule():
    windows = [WindowHR(0.0, 12.0, 88.0, 3.0, True)]
    agreeing = [[88.0], [89.0], [90.0], [101.0], [112.0]]
    center, medians, count, total = fold_diagnostics(windows, agreeing)
    assert center == 88.0 and medians == [88.0, 89.0, 90.0, 101.0, 112.0]
    assert (count, total) == (3, 5)
    assert overall_hr(windows, agreeing) == (88.0, "good", "")

    disagreeing = [[88.0], [89.0], [100.0], [110.0], [120.0]]
    _, _, count, total = fold_diagnostics(windows, disagreeing)
    hr, confidence, reason = overall_hr(windows, disagreeing)
    assert (count, total) == (2, 5)
    assert hr is None and confidence == "none" and "only 2 of 5" in reason


def test_duration_metrics_expose_failures_and_small_sample_limits():
    rows = [
        {"prediction_hr": 72.0, "reference_hr": 70.0, "accepted": True,
         "within_window_hr_std_bpm": 2.0, "processing_s": 1.0},
        {"prediction_hr": 80.0, "reference_hr": 80.0, "accepted": False,
         "within_window_hr_std_bpm": 4.0, "processing_s": 2.0},
        {"prediction_hr": None, "reference_hr": 75.0, "accepted": False,
         "within_window_hr_std_bpm": None, "processing_s": 3.0},
    ]
    metrics = duration_metrics(rows)
    assert metrics["predictions"] == 2 and metrics["accepted"] == 1
    assert metrics["mae_bpm"] == 1.0 and np.isclose(metrics["rmse_bpm"], np.sqrt(2))
    assert metrics["pearson"] is None
    assert np.isclose(metrics["within_5_bpm_percent"], 200 / 3)
    assert np.isclose(metrics["coverage_percent"], 200 / 3)
    assert metrics["within_window_hr_std_mean_bpm"] == 3.0
    assert metrics["mean_processing_s"] == 2.0
    assert metrics["accepted_only"]["segments"] == 1
    assert metrics["accepted_only"]["predictions"] == 1
    assert metrics["accepted_only"]["within_5_bpm_percent"] == 100.0


def test_reference_hr_uses_the_synchronized_interval():
    times = np.arange(6000) / 100.0
    wave = np.sin(2 * np.pi * 72.0 / 60.0 * times)
    assert abs(reference_hr(wave, times, 20.0, 40.0) - 72.0) < 1.0


def test_duration_comparison_reuses_non_overlapping_frames():
    times = np.arange(1800) / FS
    crops = np.zeros((len(times), 36, 36, 3), dtype=np.uint8)
    video = pre.FaceVideo(np.empty((0, 6, 36, 36), np.float32), crops, times,
                          np.zeros(len(times), int), np.ones(len(times), bool), FS, 1.0, 60.0,
                          (640, 480), False)
    for duration, count in ((20, 3), (30, 2), (60, 1)):
        captured = []
        for index in range(count):
            start, end = index * duration, (index + 1) * duration
            sliced, issue = slice_face_video(video, start, end)
            assert issue == "" and sliced is not None
            assert len(sliced.times) == duration * FS
            assert sliced.times[0] == start and sliced.times[-1] < end
            assert sliced.inputs.shape == (len(sliced.times), 6, 36, 36)
            captured.extend(sliced.times.tolist())
        assert np.array_equal(captured, times)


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
        r = HeartRatePredictor.predict(predictor(), p)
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
