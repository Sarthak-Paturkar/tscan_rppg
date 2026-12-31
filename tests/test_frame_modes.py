"""Checks of the frame modes with the trained checkpoints and random input. Runs without pytest:

    python tests/test_frame_modes.py
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import live_webcam_shift5 as live5  # noqa: E402
import predict_video_shift5 as video5  # noqa: E402
import test_live as T  # noqa: E402
from rppg.inference import predictor as predictor_module  # noqa: E402
from rppg.inference.live import build_face_video, measure  # noqa: E402
from rppg.inference.frame_modes import (MODES, STRIDES, WINDOW, Shift5Predictor, find_five_folds,  # noqa: E402
                                        predict_frames, window_starts)
from rppg.inference.postprocess import overall_hr, window_hrs  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, find_folds  # noqa: E402

LENGTHS = (180, 190, 270, 450, 900)
SAME = 1e-4
FOLDS, OUTPUTS = None, {}


def folds():
    global FOLDS
    if FOLDS is None:
        FOLDS, _ = find_folds(ROOT / "checkpoints")
        assert len(FOLDS) == 5, f"{len(FOLDS)} of 5 checkpoints found"
    return FOLDS


def random_input(n):
    return np.random.default_rng(n).standard_normal((n, 6, 36, 36)).astype(np.float32)


def output(k, n, mode):
    if (k, n, mode) not in OUTPUTS:
        OUTPUTS[k, n, mode] = predict_frames(folds()[k].model, random_input(n), mode)
    return OUTPUTS[k, n, mode]


def largest(a, b):
    return float(np.abs(a - b).max())


class FrameNumber(torch.nn.Module):
    """Stands in for a model: answers with the number written into each frame."""
    frame_depth = 10

    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        assert len(x) % self.frame_depth == 0
        return x[:, 0, 0, 0]


def test_every_prediction_returns_to_its_own_frame():
    for n in (10, 170) + LENGTHS:
        x = np.zeros((n, 6, 36, 36), np.float32)
        x[:, 0, 0, 0] = np.arange(n)
        for mode in MODES:
            out = predict_frames(FrameNumber(), x, mode)
            assert out.shape == (n,) and largest(out, np.arange(n)) < 1e-3, (n, mode)


def test_windows_cover_all_frames():
    for n in LENGTHS:
        for stride in STRIDES.values():
            starts, seen = window_starts(n, stride), np.zeros(n, int)
            for a in starts:
                seen[a:a + WINDOW] += 1
            assert seen.min() >= 1 and starts[-1] == n - WINDOW and len(set(starts)) == len(starts)
    assert window_starts(190, 45) == [0, 10] and window_starts(450, 90) == [0, 90, 180, 270]


def test_wrong_lengths_are_refused():
    for n in (0, 185):
        try:
            predict_frames(FrameNumber(), np.zeros((n, 6, 36, 36), np.float32), "none")
        except ValueError:
            continue
        raise AssertionError(n)


def test_real_models_predict_every_frame_and_none_is_the_present_pipeline():
    for n in LENGTHS:
        now = HeartRatePredictor(folds()).model_output(random_input(n))
        for k in range(5):
            for mode in MODES:
                assert output(k, n, mode).shape == (n,) and np.isfinite(output(k, n, mode)).all()
            assert np.array_equal(output(k, n, "none"), now[k]), (k, n)


def test_stride90_equals_none():
    d = max(largest(output(k, n, "stride90"), output(k, n, "none")) for k in range(5) for n in LENGTHS)
    print(f"      largest difference {d:.1e}")
    assert d < SAME


def test_stride45_and_shift5_against_none():
    for mode in ("stride45", "shift5"):
        for n in LENGTHS:
            d = [largest(output(k, n, mode), output(k, n, "none")) for k in range(5)]
            same_groups = mode == "stride45" and n in (180, 190)       # only windows that start at 0 and 10
            print(f"      {mode} n={n}: largest difference per fold {min(d):.1e} to {max(d):.1e}")
            assert max(d) < SAME if same_groups else min(d) > 100 * SAME, (mode, n, d)


def test_stride45_equals_shift5_in_the_middle():
    n = 900
    d = max(largest(output(k, n, "stride45")[135:n - 135], output(k, n, "shift5")[135:n - 135]) for k in range(5))
    print(f"      frames 135 to {n - 136}: largest difference {d:.1e}")
    assert d < SAME


def test_shift5_predictor_gives_every_fold():
    n = 270
    out = Shift5Predictor(folds()).model_output(random_input(n))
    assert out.shape == (5, n) and all(np.array_equal(out[k], output(k, n, "shift5")) for k in range(5))


def test_a_missing_checkpoint_stops_the_program():
    assert len(find_five_folds(ROOT / "checkpoints")[0]) == 5
    assert len(find_five_folds(ROOT / "checkpoints", 2)[0]) == 1
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as empty:
        try:
            find_five_folds(Path(empty))
        except SystemExit as e:
            assert "tscan_fold0.pth" in str(e) and "tscan_fold4.pth" in str(e)
            return
    raise AssertionError("no error for missing checkpoints")


def shift5_result(video):
    """The HR calculated step by step: scale every fold, average the waves, then the HR. One unbroken part."""
    n = len(video.inputs) // 10 * 10
    out = np.stack([predict_frames(f.model, video.inputs[:n], "shift5") for f in folds()])
    scaled = out / out.std(axis=1, keepdims=True)
    t = video.times[:n]
    windows = window_hrs(scaled.mean(axis=0), t)
    return windows, overall_hr(windows, [[w.hr for w in window_hrs(s, t)] for s in scaled])


def test_webcam_script_live_normal_final_shift5():
    crops = T.pulse_crops(T.even_times(22))
    recorder = live5.SwitchRecorder(folds())
    normal, now = measure(recorder, crops), HeartRatePredictor(folds()).predict_faces(build_face_video(crops))
    assert (normal.result.hr, normal.result.windows) == (now.hr, now.windows)
    recorder.shift5 = True
    final = measure(recorder, crops, final=True)
    windows, expected = shift5_result(build_face_video(crops))
    r = final.result
    print(f"      simulated 75 bpm: normal {normal.result.hr}, shift5 {r.hr} ({r.confidence})")
    assert r.windows == windows and (r.hr, r.confidence, r.reason) == expected
    assert len(final.folds) == 5 and r.windows != normal.result.windows


def test_webcam_engine_switches_only_for_the_final_result():
    class Spy(T.FakePredictor):
        shift5, seen = False, []

        def predict_faces(self, video):
            self.seen.append((round(video.seconds) >= 60, self.shift5))
            return super().predict_faces(video)
    model = Spy()
    engine = live5.Shift5FinalEngine(T.FakeSource(T.even_times(70), hold=True), model, detect=lambda rgb: T.FACE, measure_s=60)
    engine.start()
    assert T.wait_for(lambda: engine.view().is_final, 60)
    engine.stop()
    assert model.seen[-1] == (True, True) and len(model.seen) > 1 and not model.shift5
    assert all(seen == (False, False) for seen in model.seen[:-1]), model.seen


def test_webcam_script_measures_with_shift5_and_keeps_the_live_mode():
    """--measure gives one SHIFT 5 result. Without it: live HRs, and a shift5 final result after 60 s."""
    kept = dict(vars(T.gui))
    try:
        code, text, title, screen = T.run_command(live5.main, ["--measure", "60"])
        assert code == 0 and title.endswith("SHIFT 5") and "NORMAL" not in title
        assert text.count("FINAL RESULT") == 1 and "SHIFT 5" in screen and "72" in screen
        args = argparse.Namespace(replay=None, camera=99, measure=None, compare=False, seconds=None)
        engine, title = T.gui.make_engine(args, folds(), None)          # not started: no camera is opened
        assert isinstance(engine, live5.Shift5FinalEngine) and engine._measure_s == 60.0 and title == live5.TITLE
        assert isinstance(engine._predictor, live5.SwitchRecorder) and not engine._predictor.shift5
        args.measure, args.compare = 60.0, True
        both, title = T.gui.make_engine(args, folds(), None)
        assert list(both._predictors) == ["NORMAL", "SHIFT 5"] and "NORMAL and SHIFT 5" in title
        assert not isinstance(both._predictors["NORMAL"], Shift5Predictor)
        assert isinstance(both._predictors["SHIFT 5"], Shift5Predictor)
    finally:
        vars(T.gui).clear()
        vars(T.gui).update(kept)


def test_video_script_from_start_to_saved_file():
    """The whole script on simulated face crops: only reading the video file is replaced."""
    faces = build_face_video(T.pulse_crops(T.even_times(22)))
    _, (hr, confidence, _) = shift5_result(faces)
    original, argv = predictor_module.preprocess_video, sys.argv
    predictor_module.preprocess_video = lambda *_: faces
    try:
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as out:
            sys.argv = ["predict_video_shift5.py", str(ROOT / "README.md"), "--out", out]
            assert video5.main() == 0
            saved = json.loads((Path(out) / "README" / "summary.json").read_text(encoding="utf-8"))
    finally:
        predictor_module.preprocess_video, sys.argv = original, argv
    assert (saved["hr_bpm"], saved["confidence"], len(saved["models"])) == (hr, confidence, 5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[""], help="parts of test names")
    only = ap.parse_args().only
    tests = [(k, v) for k, v in dict(globals()).items()
             if k.startswith("test_") and callable(v) and any(o in k for o in only)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}", flush=True)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e!r}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
