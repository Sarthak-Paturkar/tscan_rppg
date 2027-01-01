"""Terminal text and saved files for the result of a recorded video. No measuring happens here."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from rppg.eval.postprocess import to_pulse

from .final_hr import TOO_WEAK, whole
from .predictor import FOLDS, Result
from .records import VIDEO_COLUMNS, VIDEO_FILE, append_row, fold_values, number


def fold_status(res: Result, number: int) -> str:
    return "used" if number in res.final.used else "too far from the group" if res.final.used else "not used"


def print_result(res: Result, oximeter: float | None = None) -> None:
    if res.hr is not None:
        print(f"Heart rate:      {res.hr:.0f} bpm" + ("" if res.confidence == "good" else "   LOW CONFIDENCE, do not rely on it"))
        if res.reason:
            print(f"  why:           {res.reason}")
    else:
        print(f"Can't measure: {res.reason}")
    if res.folds:
        print(f"Agreement:       {res.final.agree} of {FOLDS} folds agree")
        for f in res.folds:
            print(f"  Fold {f.number + 1}:        {'--' if res.confidence == 'rejected' else f'{f.hr:.1f} bpm'}, {f.quality_db:.1f} dB, {f.clear}/{f.windows} windows clear, "
                  f"{fold_status(res, f.number)}")
    if res.windows:
        print(f"Signal check:    combined wave {res.quality_db:.1f} dB, {res.clear} of {len(res.windows)} windows clear")
    v = res.video
    if v:
        print(f"Face found:      {100 * v.face_found:.0f}% of frames")
        print(f"Video:           {v.frame_size[0]}x{v.frame_size[1]}, {v.fps:.1f} fps, {whole(res.usable_s)} of {v.seconds:.0f} s usable")
    for w in res.warnings:
        print(f"Warning: {w}")
    if oximeter is not None and res.hr is not None:
        print(f"Your oximeter:   {oximeter:.0f} bpm, difference {res.hr - oximeter:+.0f} bpm")


def save_plot(path: Path, res: Result, name: str, oximeter: float | None = None) -> None:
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
            pulse = to_pulse(change, (len(t) - 1) / (t[-1] - t[0]), is_diff=True)
            i = np.abs(t - (t[0] + t[-1]) / 2) <= 7.5
            a.plot(t[i], pulse[i], lw=1.2, color="#2a6fbb")
    a.set(title=f"{name}: combined pulse wave (15 s from the middle)", xlabel="time (s)", ylabel="pulse (no unit)")
    for k, ws in enumerate([] if res.confidence == "rejected" else res.fold_windows):       # a rejected HR is shown nowhere
        used = k in res.final.used
        b.plot([(w.start + w.end) / 2 for w in ws], [w.hr for w in ws], "o-", ms=3, lw=0.8, color=f"C{k}" if used else "#bbbbbb",
               label=f"Fold {k + 1}, {fold_status(res, k)}")
    if res.hr is not None:
        b.axhline(res.hr, color="black", lw=1, label="final HR")
    if oximeter is not None:
        b.axhline(oximeter, color="#d1495b", lw=1, label="your oximeter value")
    title = f"Can't measure: {TOO_WEAK}" if res.confidence == "rejected" else "Can't measure" if res.hr is None else \
        f"{res.hr:.0f} bpm" + (" (low confidence)" if res.confidence == "low" else "")
    b.set(title=f"HR of each fold in 12 s windows. Result: {title}", xlabel="time (s)", ylabel="HR (bpm)", ylim=(36, 200))
    if b.get_legend_handles_labels()[0]:
        b.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_result(out: Path, res: Result, video: Path, models: list[str], oximeter: float | None = None) -> None:
    """result.csv (one row per run), hr_over_time.csv, summary.json and plot.png. No picture of the face."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "hr_over_time.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fold", "start_s", "end_s", "hr_bpm", "quality_db", "clear"])
        for k, ws in enumerate(res.fold_windows):
            w.writerows([k + 1, f"{x.start:.2f}", f"{x.end:.2f}", f"{x.hr:.1f}", f"{x.quality_db:.2f}", int(x.trusted)] for x in ws)
    summary = dict(video=str(video), method="shift5", hr_bpm=res.hr, status=res.confidence, reason=res.reason,
                   warnings=res.warnings, models=models, folds_agree=res.final.agree, folds_used=[k + 1 for k in res.final.used],
                   folds=[dict(fold=x.number + 1, hr_bpm=x.hr, quality_db=x.quality_db, clear=x.clear, windows=x.windows)
                          for x in res.folds],
                   combined_quality_db=res.quality_db, windows=len(res.windows), windows_clear=res.clear, usable_s=res.usable_s)
    if res.video:
        v = res.video
        summary.update(face_found=v.face_found, fps=v.fps, seconds=v.seconds, frame_size=v.frame_size)
    if oximeter is not None:
        summary["oximeter_bpm"] = oximeter
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append_row(out, VIDEO_FILE, VIDEO_COLUMNS, dict(
        time=datetime.now().isoformat(timespec="milliseconds"), hr_bpm=number(res.hr), status=res.confidence,
        quality_db=number(res.quality_db), oximeter_bpm=number(oximeter), video=str(video),
        fps=number(res.video.fps if res.video else None), clear_windows=res.clear, windows=len(res.windows),
        usable_s=f"{res.usable_s:.1f}", reason=res.reason, model_warnings="; ".join(res.warnings),
        **fold_values(res.final, res.folds)))
    save_plot(out / "plot.png", res, video.stem, oximeter)
