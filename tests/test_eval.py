"""Checks of the HR code on signals whose answer is known. Runs without pytest:

    python tests/test_eval.py

(pytest also finds and runs these functions if it is installed.)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import spdiags  # noqa: E402

from rppg.baselines import chrom, pos  # noqa: E402
from rppg.eval import detrend, evaluate, fft_hr, hr_metrics, snr_db, to_pulse  # noqa: E402

FS = 30.0


def toolbox_detrend(x, lam):
    """The toolbox's dense-matrix version, copied, to prove ours gives the same numbers."""
    n = len(x)
    H = np.identity(n)
    ones = np.ones(n)
    D = spdiags(np.array([ones, -2 * ones, ones]), np.array([0, 1, 2]), n - 2, n).toarray()
    return (H - np.linalg.inv(H + lam ** 2 * D.T @ D)) @ x


def test_detrend_matches_toolbox():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=400)) + np.sin(np.arange(400) / 5)
    assert np.allclose(detrend(x, 100), toolbox_detrend(x, 100), atol=1e-8)


def test_fft_hr_on_sine():
    t = np.arange(0, 60, 1 / FS)                      # 60 s: nfft 2048, bins 0.88 bpm apart
    for bpm in (55, 72, 98, 130):
        x = np.sin(2 * np.pi * bpm / 60 * t) + 0.3 * np.sin(2 * np.pi * 0.1 * t)   # + slow drift
        hr = fft_hr(to_pulse(x, FS, is_diff=False), FS)
        assert abs(hr - bpm) < 1.0, (bpm, hr)


def test_diff_signal_gives_same_hr():
    t = np.arange(0, 30, 1 / FS)
    x = np.sin(2 * np.pi * 1.5 * t)                   # 90 bpm
    d = np.diff(x, prepend=x[0])
    assert abs(fft_hr(to_pulse(d, FS, is_diff=True), FS) - 90) < 2.0


def test_snr_clean_beats_noisy():
    rng = np.random.default_rng(1)
    t = np.arange(0, 30, 1 / FS)
    clean = np.sin(2 * np.pi * 1.2 * t)
    noisy = clean + 2 * rng.normal(size=len(t))
    s_clean = snr_db(to_pulse(clean, FS, False), 72, FS)
    s_noisy = snr_db(to_pulse(noisy, FS, False), 72, FS)
    assert s_clean > 10 and s_clean > s_noisy + 5, (s_clean, s_noisy)


def test_metrics_zero_error():
    m = hr_metrics([60, 80, 100], [60, 80, 100])
    assert m["MAE"] == 0 and m["RMSE"] == 0 and abs(m["Pearson"] - 1) < 1e-12


def synthetic_face(bpm, seconds=40, seed=0):
    """Mean face colour: skin tone + small pulse (strongest in green) + lighting drift + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / FS)
    pulse = np.sin(2 * np.pi * bpm / 60 * t)
    light = 1 + 0.02 * np.sin(2 * np.pi * 0.05 * t)
    base = np.array([180.0, 120.0, 100.0])
    amp = np.array([0.3, 1.0, 0.5]) * 0.6
    rgb = (base[None] + amp[None] * pulse[:, None]) * light[:, None] + rng.normal(0, 0.2, (len(t), 3))
    return rgb


def test_pos_chrom_recover_hr():
    for bpm in (62, 85, 115):
        rgb = synthetic_face(bpm)
        for name, f in (("POS", pos), ("CHROM", chrom)):
            hr = fft_hr(to_pulse(f(rgb, FS), FS, False), FS)
            assert abs(hr - bpm) < 2.0, (name, bpm, hr)


def test_evaluate_perfect_prediction():
    """Prediction = label gives zero error at every level, including runs split by a gap."""
    rng = np.random.default_rng(2)
    rows, labels = [], []
    for k, (seg, start) in enumerate([(0, 0), (0, 180), (1, 540), (1, 720)]):
        t = np.arange(start, start + 180) / FS
        x = np.sin(2 * np.pi * 1.3 * t) + 0.05 * rng.normal(size=180)
        labels.append(np.diff(x, prepend=x[0]))
        rows.append(dict(window_id=f"w{k}", subject="subject1", segment_id=seg, start=start, end=start + 180,
                         t_start=t[0], t_end=t[-1], fs_est=FS, hr_bvp_beats_bpm=78.0,
                         n_label_masked=0, n_motion_masked=0))
    meta = pd.DataFrame(rows)
    y = np.stack(labels)
    res = evaluate(y.copy(), y, np.ones_like(y, bool), meta, pred_is_diff=True)
    assert res["runs"].shape[0] == 2
    for level in ("subject", "run", "window"):
        assert res["metrics"][level]["vs_label_fft"]["MAE"] == 0, level


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
