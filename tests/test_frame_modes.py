"""Checks of shift 5, with the trained folds and random input. Runs without pytest:

    python tests/test_frame_modes.py
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import predict_video_shift5 as program  # noqa: E402
import test_live as T  # noqa: E402
from rppg.inference import predictor as predictor_module  # noqa: E402
from rppg.inference.frame_modes import predict_shift5  # noqa: E402
from rppg.inference.live import build_face_video  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, load_folds  # noqa: E402

LENGTHS = (20, 100, 170, 180, 190, 370)


def random_input(n):
    return np.random.default_rng(n).standard_normal((n, 6, 36, 36)).astype(np.float32)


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
    for n in LENGTHS:
        x = np.zeros((n, 6, 36, 36), np.float32)
        x[:, 0, 0, 0] = np.arange(n)
        assert np.abs(predict_shift5(FrameNumber(), x) - np.arange(n)).max() < 1e-3


def test_wrong_lengths_are_refused():
    for n in (0, 10, 185):
        try:
            predict_shift5(FrameNumber(), np.zeros((n, 6, 36, 36), np.float32))
        except ValueError:
            continue
        raise AssertionError(n)


def test_both_passes_run_on_every_part_also_below_180_frames():
    """Every fold sees frames 0 to n, then 5 to n-5. The two are averaged; the first and last 5 use pass 1 only."""
    for n in LENGTHS:
        x = random_input(n)
        for f in T.predictor().folds:
            seen = []
            hook = f.model.register_forward_pre_hook(lambda _, a: seen.append(a[0].numpy().copy()))
            out = predict_shift5(f.model, x)
            hook.remove()
            assert np.array_equal(np.concatenate(seen), np.concatenate([x, x[5:n - 5]])), (f.name, n)
            with torch.inference_mode():
                one, two = (np.concatenate([f.model(c).reshape(-1).numpy() for c in torch.from_numpy(p).split(180)])
                            for p in (x, x[5:n - 5]))
            assert np.array_equal(out[:5], one[:5]) and np.array_equal(out[-5:], one[-5:])
            assert np.array_equal(out[5:-5], (one[5:-5] + two) / 2) and np.abs(out - one).max() > 0.01


def test_predictor_gives_every_fold():
    x = random_input(270)
    out = T.predictor().model_output(x)
    assert out.shape == (5, 270) and all(np.array_equal(out[f.number], predict_shift5(f.model, x)) for f in T.predictor().folds)


def test_all_five_folds_are_required():
    folds = load_folds(ROOT / "checkpoints")
    assert [(f.name, f.number) for f in folds] == [(f"tscan_fold{k}", k) for k in range(5)]
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as d:
        for case, text in (("missing", "tscan_fold3.pth"), ("twice", "same fold")):
            for k in range(5):
                shutil.copy(ROOT / "checkpoints" / f"tscan_fold{k}.pth", d)
            (Path(d) / "tscan_fold3.pth").unlink()
            if case == "twice":
                shutil.copy(ROOT / "checkpoints" / "tscan_fold2.pth", Path(d) / "tscan_fold3.pth")
            try:
                load_folds(Path(d))
            except SystemExit as e:
                assert text in str(e), e
                continue
            raise AssertionError(case)
    try:
        HeartRatePredictor(folds[:4])
    except ValueError:
        return
    raise AssertionError("four folds were accepted")


def test_video_script_from_start_to_saved_file():
    """The whole script on simulated face crops: only reading the video file is replaced."""
    faces = build_face_video(T.pulse_crops(T.even_times(32)))
    want = T.predictor().predict_faces(faces)
    original, argv = predictor_module.preprocess_video, sys.argv
    predictor_module.preprocess_video = lambda *_: faces
    try:
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as out:
            sys.argv = ["predict_video_shift5.py", str(ROOT / "README.md"), "--out", out, "--oximeter", "76"]
            assert program.main() == 0
            saved = json.loads((Path(out) / "README" / "summary.json").read_text(encoding="utf-8"))
            rows = (Path(out) / "README" / "hr_over_time.csv").read_text(encoding="utf-8").splitlines()
            assert (Path(out) / "README" / "plot.png").exists()
            with open(Path(out) / "README" / "result.csv", newline="", encoding="utf-8") as f:
                row, = csv.DictReader(f)
    finally:
        predictor_module.preprocess_video, sys.argv = original, argv
    assert (saved["hr_bpm"], saved["status"], len(saved["models"]), saved["method"]) == (want.hr, "good", 5, "shift5")
    assert (float(row["hr_bpm"]), row["status"], row["oximeter_bpm"], row["folds_agree"]) == (want.hr, "good", "76.0", "5")
    assert [float(row[f"fold{k + 1}_hr_bpm"]) for k in range(5)] == [f.hr for f in want.folds]
    assert abs(float(row["quality_db"]) - want.quality_db) < 0.01
    assert abs(saved["hr_bpm"] - 75) <= 2 and saved["folds_used"] == [1, 2, 3, 4, 5]
    assert len(rows) == 1 + 5 * len(want.windows) and {r[0] for r in rows[1:]} == set("12345")      # no combined-wave HR


def test_nothing_normal_is_left():
    files = [*(ROOT / "src" / "rppg" / "inference").glob("*.py"), *(ROOT / "scripts").glob("*_shift5.py")]
    text = "\n".join(p.read_text(encoding="utf-8") for p in files)
    for word in ('"NORMAL"', "--compare", "--fold", "old_hr", "overall_hr", "combined_hr", "stride90", "import live_webcam", "import predict_video"):
        assert word not in text, word


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}", flush=True)
        except (Exception, SystemExit):  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}\n{traceback.format_exc()}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
