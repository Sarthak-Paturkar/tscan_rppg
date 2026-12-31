"""Runs both heart rate methods on every video in a folder and compares them with your oximeter.

    python scripts/compare_methods.py                    all videos in input_videos/
    python scripts/compare_methods.py --fold 1           fold for the overlapping-window method (default 1)

Methods
  A  pipeline         predict_video.py: all folds averaged, 12 s windows, quality check, may say "can't measure"
  A1 pipeline, 1 fold the same with only the fold that B uses. A1 against B compares the methods alone, because A
                      also has the advantage of more models
  B  overlap          tscan_realworld_fixed.py: one fold, 180-frame windows, stride 90, strongest frequency

Each video is prepared once and all three get exactly the same face crops.

Oximeter values go into input_videos/oximeter.csv (columns: video, oximeter_bpm). The first run creates it with
your video names. They are only compared with the finished results and never change them.

Saved in results/method_comparison/: per_video.csv and summary.csv. No picture of a face is saved.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import tscan_realworld_fixed as overlap  # noqa: E402
from rppg.inference import preprocess as pre  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, find_folds  # noqa: E402

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
METHODS = {"A": "A  pipeline, all folds", "A1": "A1 pipeline, 1 fold", "B": "B  overlap, 1 fold"}


def read_oximeter(path: Path, names: list) -> dict:
    """{video name: bpm}. Creates the file, or adds rows for new videos, without touching values already typed in."""
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            text = f.read()
        rows = list(csv.DictReader(text.splitlines(), delimiter=";" if ";" in text.split("\n")[0] else ","))
        if rows and not {"video", "oximeter_bpm"} <= set(rows[0]):
            raise SystemExit(f"{path} needs the columns: video,oximeter_bpm")
    values, known = {}, {r["video"].strip() for r in rows}
    for r in rows:
        text = (r["oximeter_bpm"] or "").strip()
        if text:
            try:
                value = float(text)
            except ValueError:
                value = 0
            if not 30 <= value <= 230:
                raise SystemExit(f"{path}: '{text}' for {r['video']} is not a heart rate in bpm.")
            values[r["video"].strip()] = value
    new = [n for n in names if n not in known]
    if new:
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["video", "oximeter_bpm"])
                w.writerows([r["video"], r["oximeter_bpm"]] for r in rows)
                w.writerows([n, ""] for n in new)
        except PermissionError:
            raise SystemExit(f"Close {path.name} in Excel, then run this again.")
        print(f"Added {len(new)} video name(s) to {path}")
    for n in known - set(names):
        print(f"Note: {n} is in {path.name} but not in the folder.")
    return values


def measure(path: Path, all_folds, one_fold, model) -> dict:
    row = dict(video=path.name, fps="", seconds="", face_found="", note="")
    for m in METHODS:
        row[f"{m}_bpm"], row[f"{m}_confidence"] = None, "none"
    try:
        video = pre.preprocess_video(path)
    except pre.VideoError as e:
        row["note"] = str(e)
        return row
    row.update(fps=f"{video.fps:.1f}", seconds=f"{video.seconds:.0f}", face_found=f"{video.face_found:.2f}")
    notes = []
    for m, predictor in (("A", all_folds), ("A1", one_fold)):
        r = predictor.predict_faces(video)
        row[f"{m}_bpm"], row[f"{m}_confidence"] = r.hr, r.confidence
        if m == "A":
            notes += ([f"A: {r.reason}"] if r.reason else []) + r.warnings
    try:
        row["B_bpm"], row["B_confidence"] = overlap.predict_faces(model, video)[0], "not checked"
    except pre.VideoError as e:
        notes.append(f"B: {e}")
    row["note"] = " | ".join(notes)
    return row


def scores(rows, m, use=None) -> dict:
    """use: only these videos (None = every video with an oximeter value)."""
    known = [r for r in rows if r["oximeter_bpm"] is not None and (use is None or r["video"] in use)]
    got = [r for r in known if r[f"{m}_bpm"] is not None]
    e = np.array([r[f"{m}_bpm"] - r["oximeter_bpm"] for r in got])
    n = len(e)
    return dict(videos=len(known), measured=n, no_result=len(known) - n,
                low_confidence=sum(r[f"{m}_confidence"] == "low" for r in got),
                MAE=np.abs(e).mean() if n else np.nan, RMSE=np.sqrt((e ** 2).mean()) if n else np.nan,
                bias=e.mean() if n else np.nan, within_5_bpm=int((np.abs(e) <= 5).sum()))


def show(value, digits=0):
    return "-" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=str(ROOT / "input_videos"))
    ap.add_argument("--fold", type=int, default=1, help="fold for methods A1 and B (0-4)")
    ap.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    ap.add_argument("--out", default=str(ROOT / "results" / "method_comparison"))
    args = ap.parse_args()

    folder = Path(args.folder)
    videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_TYPES) if folder.is_dir() else []
    if not videos:
        print(f"No videos found in {folder}")
        return 2
    folds, notes = find_folds(Path(args.checkpoints))
    print("\n".join(notes), end="\n" if notes else "")
    one = [f for f in folds if f.number == args.fold]
    if not one:
        print(f"No trained checkpoint for fold {args.fold} in {args.checkpoints}. Found: {[f.name for f in folds]}")
        return 2
    oximeter = read_oximeter(folder / "oximeter.csv", [p.name for p in videos])
    predictor, single, model = HeartRatePredictor(folds), HeartRatePredictor(one), one[0].model
    model.to(overlap.DEVICE)
    predictor.device = single.device = overlap.DEVICE
    for f in folds:
        f.model.to(overlap.DEVICE)
    print(f"Method A: {len(folds)} folds. Methods A1 and B: {one[0].name}.\n")

    rows = []
    for k, p in enumerate(videos, 1):
        print(f"[{k}/{len(videos)}] {p.name} ...", flush=True)
        try:
            row = measure(p, predictor, single, model)
        except Exception as e:  # noqa: BLE001  one bad video must not stop the others
            row = dict(video=p.name, fps="", seconds="", face_found="", note=f"ERROR {e!r}",
                       **{f"{m}_{x}": v for m in METHODS for x, v in (("bpm", None), ("confidence", "none"))})
        row["oximeter_bpm"] = oximeter.get(p.name)
        rows.append(row)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    columns = ["video", "oximeter_bpm"] + [f"{m}_{x}" for m in METHODS for x in ("bpm", "confidence")] \
        + ["fps", "seconds", "face_found", "note"]
    with open(out / "per_video.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows({k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    width = max(len(r["video"]) for r in rows) + 2
    print(f"\n{'video':{width}}{'oximeter':>9}{'A':>8}{'A1':>8}{'B':>8}   (? = low confidence, - = no result)")
    for r in rows:
        cells = [show(r[f"{m}_bpm"]) + ("?" if r[f"{m}_confidence"] == "low" else "") for m in METHODS]
        print(f"{r['video']:{width}}{show(r['oximeter_bpm']):>9}" + "".join(f"{c:>8}" for c in cells))
    for r in rows:
        if r["note"]:
            print(f"  {r['video']}: {r['note']}")

    if not oximeter.keys() & {r["video"] for r in rows}:
        print(f"\nNo errors can be calculated yet. Type your oximeter values into {folder / 'oximeter.csv'} and run again.")
    else:
        both = {r["video"] for r in rows if all(r[f"{m}_bpm"] is not None for m in METHODS)}
        table = [dict(on=label, method=name, **scores(rows, m, use))
                 for label, use in (("all videos", None), ("videos where every method gave a number", both))
                 for m, name in METHODS.items()]
        with open(out / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, table[0].keys())
            w.writeheader()
            w.writerows({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()} for r in table)
        for label in dict.fromkeys(r["on"] for r in table):
            print(f"\nOn {label}, against the oximeter:")
            print(f"{'method':26}{'measured':>10}{'no result':>11}{'low conf.':>11}{'MAE':>8}{'RMSE':>8}{'within 5':>10}")
            for r in (r for r in table if r["on"] == label):
                print(f"{r['method']:26}{r['measured']:>7}/{r['videos']:<2}{r['no_result']:>11}{r['low_confidence']:>11}"
                      f"{show(float(r['MAE']), 1):>8}{show(float(r['RMSE']), 1):>8}{r['within_5_bpm']:>10}")
        print("\nRead MAE together with 'no result': B has no quality check, so it nearly always gives a number.")
    print(f"\nSaved in: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
