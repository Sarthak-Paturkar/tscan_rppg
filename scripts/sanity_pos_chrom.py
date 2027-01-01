"""Step A2: sanity check of labels, frame rates and HR code with two training-free methods (POS, CHROM).

    python scripts/sanity_pos_chrom.py
    python scripts/sanity_pos_chrom.py --data-root D:/datasets/UBFC_TS_CAN_Ready

Input: the mean face colour of every frame, from two regions (both stored during data preparation, on the
laptop only; not copied to the server, not needed there):
  box       the whole 1.5x face box (quality_flags/<subject>/frame_quality.npz, roi_mean_rgb), the same box
            the network inputs are cut from; includes hair and background
  center50  the central 50% of that box (from face_rois/72), roughly the face skin only

For every subject, over the same valid non-overlapping windows the network will be tested on:
  1. join consecutive windows into runs (never across a timing gap)
  2. run POS and CHROM on each run's colours, cut the result back into windows
  3. score with rppg.eval.evaluate (the same code that will score TS-CAN)
Also reports how well the label-derived HR agrees with the independent beat-to-beat HR: if that is not
close, the HR code or the labels are wrong, whatever the method.

Results: <results>/sanity/pos_chrom_<time>/ (metrics.json, per-subject and per-window CSV, scatter plot).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rppg.baselines import chrom, pos  # noqa: E402
from rppg.data import get_split, load_reference_loader  # noqa: E402
from rppg.data.ubfc_dataset import META_COLUMNS  # noqa: E402
from rppg.eval import evaluate, find_runs, format_metrics, hr_metrics  # noqa: E402
from rppg.utils.config import load_config, resolve_data_root, resolve_results_root  # noqa: E402

METHODS = {"POS": pos, "CHROM": chrom}


def colour_box(root: Path, sid: str) -> np.ndarray:
    """Mean colour of the whole 1.5x face box (the same box the 36x36 network inputs are cut from)."""
    return np.load(root / "quality_flags" / sid / "frame_quality.npz")["roi_mean_rgb"]


def colour_center50(root: Path, sid: str) -> np.ndarray:
    """Mean colour of the central 50% (width and height) of the box, from the 72x72 face crops: about the
    face itself, with little hair or background. Unsupervised methods need this because they average
    every pixel with equal weight; TS-CAN instead learns where to look (its attention masks)."""
    r = np.load(root / "face_rois" / "72" / f"{sid}.npy", mmap_mode="r")
    return np.asarray(r[:, 18:54, 18:54], dtype=np.float64).reshape(len(r), -1, 3).mean(axis=1)


COLOUR_SOURCES = {"box": colour_box, "center50": colour_center50}


def build_inputs(root: Path, reader, colour_fn=colour_box):
    w = reader.windows(kind="nonoverlap", valid_only=True)
    w = w.assign(_n=w.subject.str.replace("subject", "").astype(int)).sort_values(["_n", "start"])
    meta = w[META_COLUMNS].reset_index(drop=True)
    meta["run"] = find_runs(meta)
    n, L = len(meta), int((meta.end - meta.start).iloc[0])
    labels, masks = np.zeros((n, L)), np.zeros((n, L), bool)
    preds = {m: np.zeros((n, L)) for m in METHODS}
    for sid, g in meta.groupby("subject", sort=False):
        sig = np.load(root / "processed_signals" / sid / "signals.npz")
        rgb = colour_fn(root, sid)
        if not np.isfinite(rgb).all():
            raise ValueError(f"{sid}: roi_mean_rgb has NaN/Inf")
        for i, r in g.iterrows():
            labels[i] = sig["bvp_diffnormalized"][r.start:r.end]
            masks[i] = sig["label_valid"][r.start:r.end]
        for _, gr in g.groupby("run"):
            s, e = int(gr.start.min()), int(gr.end.max())
            fs = float(np.average(gr.fs_est, weights=gr.end - gr.start))
            for name, f in METHODS.items():
                p = f(rgb[s:e], fs)
                for i, r in gr.iterrows():
                    preds[name][i] = p[r.start - s:r.end - s]
    return meta, labels, masks, preds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="tscan_ubfc_cv5.json")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ev = cfg["eval"]
    root = resolve_data_root(cfg, args.data_root)
    if not (root / "quality_flags").exists():
        print(f"{root / 'quality_flags'} not found: run this on the laptop (D:), where that folder is.")
        return 1
    reader = load_reference_loader(root)
    print(f"data root: {root}\nband {ev['band_hz']} Hz, detrend lambda {ev['detrend_lambda']}\n")

    out_dir = resolve_results_root(cfg, args.out) / "sanity" / f"pos_chrom_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = {r: get_split(root, "cv5", r)["test"] for r in range(5)}
    summary = {"data_root": str(root), "eval": ev, "methods": {}}
    plots = []

    for src_i, (src, colour_fn) in enumerate(COLOUR_SOURCES.items()):
        meta, labels, masks, preds = build_inputs(root, reader, colour_fn)
        if src_i == 0:
            print(f"{len(meta)} windows, {meta.subject.nunique()} subjects, {meta.run.nunique()} runs\n")
            # label check: HR from the label pulse (our post-processing) vs independent beat-to-beat HR
            res0 = evaluate(labels, labels, masks, meta, pred_is_diff=True, ev=ev)
            lab_chk = {lvl: hr_metrics(res0[k].hr_label_fft, res0[k].hr_beats)
                       for lvl, k in (("subject", "subjects"), ("window", "windows"))}
            summary["label_fft_vs_beats"] = lab_chk
            print("Label check: label-FFT HR vs beat-to-beat HR (should be small)")
            for lvl, m in lab_chk.items():
                print(f"  {lvl:8s} {format_metrics(m)}")

        for name in METHODS:
            key = f"{name}_{src}"
            res = evaluate(preds[name], labels, masks, meta, pred_is_diff=False, ev=ev)
            m = res["metrics"]
            per_fold = {}
            for r, subj in folds.items():
                sd = res["subjects"][res["subjects"].subject.isin(subj)]
                per_fold[f"round{r}"] = hr_metrics(sd.hr_pred, sd.hr_label_fft, sd.snr)
            summary["methods"][key] = {"all": m, "cv5_test_folds": per_fold}
            res["subjects"].to_csv(out_dir / f"{key}_subjects.csv", index=False)
            res["windows"].to_csv(out_dir / f"{key}_windows.csv", index=False)
            plots.append(key)
            print(f"\n{name}, colour from: {src}")
            for lvl in ("subject", "window"):
                print(f"  {lvl:8s} vs label-FFT  {format_metrics(m[lvl]['vs_label_fft'])}")
                print(f"  {lvl:8s} vs beats      {format_metrics(m[lvl]['vs_beats'])}")
            print("  per cv5 test fold (subject level, MAE): "
                  + "  ".join(f"r{r}: {v['MAE']:.2f}" for r, v in enumerate(per_fold.values())))
            worst = res["subjects"].assign(err=lambda d: (d.hr_pred - d.hr_label_fft).abs()) \
                                   .sort_values("err", ascending=False).head(5)
            print("  largest subject errors: " + ", ".join(f"{r.subject} {r.err:.1f}" for r in worst.itertuples()))

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 2, figsize=(10, 9.5))
        for ax, key in zip(axs.ravel(), plots):
            sd = pd.read_csv(out_dir / f"{key}_subjects.csv")
            ax.scatter(sd.hr_label_fft, sd.hr_pred, s=18)
            lo, hi = 45, 145
            ax.plot([lo, hi], [lo, hi], lw=1, color="grey")
            ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="reference HR (bpm)", ylabel="predicted HR (bpm)",
                   title=f"{key}, one point per subject")
        fig.tight_layout()
        fig.savefig(out_dir / "scatter_subject_hr.png", dpi=150)
    except ImportError:
        pass
    print(f"\nsaved: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
