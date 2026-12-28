"""Heart rate from a recorded face video, with the trained TS-CAN folds.

    python scripts/predict_video.py input_videos/my_video.mp4                  all folds in checkpoints/, averaged
    python scripts/predict_video.py input_videos/my_video.mp4 --fold 1         only fold 1
    python scripts/predict_video.py input_videos/my_video.mp4 --oximeter 118   also show the difference to your oximeter

--oximeter is only compared with the finished result. It never changes it.
A UBFC video (a folder subjectN with vid.avi and ground_truth.txt) is also compared with its ground truth,
using only the fold that has never seen that subject, so the comparison is fair.

Saved in results/predictions/VIDEO_NAME/: hr_over_time.csv, plot.png, summary.json. No picture of the face.
Research software, not a medical device.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from rppg.eval.postprocess import fft_hr, to_pulse  # noqa: E402
from rppg.inference import HeartRatePredictor  # noqa: E402
from rppg.inference.predictor import find_folds  # noqa: E402


def ubfc_truth(video: Path):
    """(subject, frame times, pulse wave) if this is a UBFC DATASET_2 video, else None."""
    gt = video.with_name("ground_truth.txt")
    if not (re.fullmatch(r"subject\d+", video.parent.name) and gt.exists()):
        return None
    wave, _, times = np.loadtxt(gt)         # row 2 (oximeter HR) overflows above 127 bpm, so it is not used
    return video.parent.name, times, wave


def true_hr_per_window(windows, times, wave):
    """HR of the real finger pulse in the same 12 s windows (old HR code: the finger signal is clean)."""
    out = []
    for w in windows:
        i = (times >= w.start - 1e-6) & (times <= w.end + 1e-6)
        fs = (i.sum() - 1) / (times[i][-1] - times[i][0])
        out.append(fft_hr(to_pulse(wave[i], fs, is_diff=False), fs, nfft=8192))
    return np.array(out)


def save_plot(path: Path, res, name: str, truth=None, oximeter=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(no plot: matplotlib is not installed)")
        return
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6))
    if res.parts:
        t, change = max(res.parts, key=lambda p: len(p[0]))
        if len(t) > 30:
            fs = (len(t) - 1) / (t[-1] - t[0])
            pulse = to_pulse(change, fs, is_diff=True)
            mid = (t[0] + t[-1]) / 2
            i = np.abs(t - mid) <= 7.5
            a.plot(t[i], pulse[i], lw=1.2, color="#2a6fbb")
    a.set(title=f"{name}: predicted pulse wave (15 s from the middle)", xlabel="time (s)", ylabel="pulse (no unit)")
    mid = np.array([(w.start + w.end) / 2 for w in res.windows])
    hr, good = np.array([w.hr for w in res.windows]), np.array([w.trusted for w in res.windows], dtype=bool)
    if len(mid):
        b.plot(mid[good], hr[good], "o", color="#2a6fbb", label="clear")
        b.plot(mid[~good], hr[~good], "o", mfc="none", color="#999999", label="weak")
    if truth is not None:
        b.plot(mid, truth, "-", color="#d1495b", lw=1, label="finger pulse (ground truth)")
    if oximeter is not None:
        b.axhline(oximeter, color="#d1495b", lw=1, label="your oximeter value")
    title = f"HR {res.hr:.0f} bpm" + (" (low confidence)" if res.confidence == "low" else "") if res.hr is not None else "Can't measure"
    b.set(title=f"Heart rate over time. Result: {title}", xlabel="time (s)", ylabel="HR (bpm)", ylim=(36, 200))
    if b.get_legend_handles_labels()[0]:
        b.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--fold", type=int, default=None, help="use one fold only (0-4)")
    ap.add_argument("--checkpoints", default=str(ROOT / "checkpoints"), help="a folder or one .pth file")
    ap.add_argument("--oximeter", type=float, default=None, help="oximeter HR, only for comparison")
    ap.add_argument("--out", default=str(ROOT / "results" / "predictions"))
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        print(f"File not found: {video.resolve()}")
        return 2
    folds, notes = find_folds(Path(args.checkpoints), args.fold)
    for n in notes:
        print(n)
    truth = ubfc_truth(video)
    if truth and args.fold is None:
        fair = [f for f in folds if f.unseen and truth[0] in f.unseen]
        if not fair:
            print(f"No checkpoint is known to have never seen {truth[0]} (its split.json is needed next to it).")
            return 2
        folds = fair
    elif truth and any(not f.unseen or truth[0] not in f.unseen for f in folds):
        print(f"WARNING: this fold is not known to be new to {truth[0]}. The comparison is NOT a fair test.")
    if not folds:
        print(f"No trained TS-CAN checkpoint found in {args.checkpoints}"
              + (f" for fold {args.fold}" if args.fold is not None else "") + ". See README_PIPELINE.md.")
        return 2
    print(f"Models: {', '.join(f.name for f in folds)}")
    print("Reading the video and finding the face (about as long as the video itself) ...", flush=True)

    def progress(i, total):
        print(f"\r  frame {i}" + (f" of {total}" if total > 0 else ""), end="", flush=True)

    res = HeartRatePredictor(folds).predict(video, times=truth[1] if truth else None, progress=progress)
    print()
    v, trusted = res.video, [w for w in res.windows if w.trusted]
    if res.hr is not None:
        print(f"Heart rate:      {res.hr:.0f} bpm" + ("" if res.confidence == "good" else "   LOW CONFIDENCE, do not rely on it"))
        if res.reason:
            print(f"  why:           {res.reason}")
        if len(trusted) > 1:
            print(f"  over time:     {min(w.hr for w in trusted):.0f} to {max(w.hr for w in trusted):.0f} bpm")
    else:
        print(f"Can't measure:   {res.reason}")
    if res.windows:
        print(f"Signal quality:  {len(trusted)} of {len(res.windows)} windows clear, "
              f"middle value {np.median([w.quality_db for w in res.windows]):.1f} dB (0 or more is clear)")
    if res.fold_hr:
        print("Each fold alone: " + ", ".join(f"{x:.0f}" for x in res.fold_hr.values()) + " bpm")
    if v:
        print(f"Face found:      {100 * v.face_found:.0f}% of frames")
        print(f"Video:           {v.frame_size[0]}x{v.frame_size[1]}, {v.fps:.1f} fps, {v.seconds:.0f} s")
    for w in res.warnings:
        print(f"Warning: {w}")

    summary = dict(video=str(video), hr_bpm=res.hr, confidence=res.confidence, reason=res.reason, warnings=res.warnings,
                   models=[f.name for f in folds], hr_per_fold=res.fold_hr,
                   windows=len(res.windows), windows_trusted=len(trusted))
    if v:
        summary.update(face_found=v.face_found, fps=v.fps, seconds=v.seconds, frame_size=v.frame_size)
    real = None
    if truth and res.windows:
        real = true_hr_per_window(res.windows, truth[1], truth[2])
        summary["true_hr_bpm"] = float(np.median(real))
        print(f"Ground truth:    {np.median(real):.0f} bpm (finger pulse, same windows)")
        ok = np.array([w.trusted for w in res.windows])
        if ok.any():
            err = np.abs(np.array([w.hr for w in res.windows]) - real)[ok]
            summary["mean_abs_error_trusted_windows"] = float(err.mean())
            print(f"  mean error:    {err.mean():.1f} bpm over the {ok.sum()} clear windows")
    if args.oximeter is not None:
        summary["oximeter_bpm"] = args.oximeter
        if res.hr is not None:
            print(f"Your oximeter:   {args.oximeter:.0f} bpm, difference {res.hr - args.oximeter:+.0f} bpm")

    name = f"{truth[0]}_{video.stem}" if truth else video.stem
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "hr_over_time.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "hr_bpm", "quality_db", "trusted"] + (["true_hr_bpm"] if real is not None else []))
        for i, x in enumerate(res.windows):
            w.writerow([f"{x.start:.2f}", f"{x.end:.2f}", f"{x.hr:.1f}", f"{x.quality_db:.2f}", int(x.trusted)]
                       + ([f"{real[i]:.1f}"] if real is not None else []))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_plot(out / "plot.png", res, name, real, args.oximeter)
    print(f"Saved in:        {out}")
    return 0 if res.hr is not None else 1


if __name__ == "__main__":
    sys.exit(main())
