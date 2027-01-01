"""Summary of the saved shift 5 results: how many, and how far from the oximeter. Only reads files.

    python scripts/summarize_results.py

Webcam:  results/live_shift5/webcam_results*.csv
Videos:  results/predictions_shift5/VIDEO_NAME/result*.csv. Of several runs of one video only the newest counts.

The two are never mixed. Files with other columns, such as older logs, are left out and named.
Rejected = the pulse signal was too weak, so no HR was shown. Its hidden value is compared separately, for testing only.
MAE = average difference to the oximeter, without the sign. It uses only results with an HR and an oximeter value.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rppg.inference.records import VIDEO_COLUMNS, VIDEO_FILE, WEBCAM_COLUMNS, WEBCAM_FILE  # noqa: E402

STATUSES = ("good", "low", "rejected", "none")


def read_rows(files: list[Path], columns: list[str]) -> tuple[list[dict], list[str]]:
    """Returns (rows, notes about everything that was left out)."""
    rows, notes = [], []
    for path in files:
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != columns:
                notes.append(f"left out, other columns: {path}")
                continue
            for line, raw in enumerate(reader, 2):
                try:
                    hr, rejected, oximeter = (float(raw[k]) if raw[k] else None
                                              for k in ("hr_bpm", "rejected_hr_bpm", "oximeter_bpm"))
                    if raw["status"] not in STATUSES or (hr is None) != (raw["status"] in ("rejected", "none")):
                        raise ValueError
                except (TypeError, ValueError):
                    notes.append(f"left out, unreadable row {line}: {path}")
                    continue
                rows.append(dict(time=raw["time"], status=raw["status"], hr=hr, rejected_hr=rejected, oximeter=oximeter,
                                 video=(path.parent, Path(raw.get("video", "")).name)))
    return rows, notes


def newest_runs(rows: list[dict]) -> list[dict]:
    """One row per video."""
    newest = {}
    for row in sorted(rows, key=lambda r: r["time"]):
        newest[row["video"]] = row
    return list(newest.values())


def group(rows: list[dict], *statuses: str, hr: str = "hr") -> dict:
    chosen = [r for r in rows if r["status"] in statuses]
    errors = [abs(r[hr] - r["oximeter"]) for r in chosen if r[hr] is not None and r["oximeter"] is not None]
    return dict(results=len(chosen), compared=len(errors), mae=sum(errors) / len(errors) if errors else None,
                average=sum(r["hr"] for r in chosen) / len(chosen) if chosen and hr == "hr" else None)


def summarize(rows: list[dict]) -> dict:
    return dict(results=len(rows), good=group(rows, "good"), good_low=group(rows, "good", "low"),
                rejected=group(rows, "rejected", hr="rejected_hr"), no_hr=sum(r["hr"] is None for r in rows),
                no_oximeter=sum(r["oximeter"] is None for r in rows))


def print_summary(title: str, s: dict) -> None:
    print(f"\n{title}: {s['results']} results")
    if not s["results"]:
        return
    for name, key in (("(a) good only", "good"), ("(b) good + low", "good_low"), ("(c) rejected only", "rejected")):
        g = s[key]
        mae = "--" if g["mae"] is None else f"{g['mae']:.1f} bpm"
        text = f"  {name:<20} {g['results']:>3} results, MAE {mae} from {g['compared']} with an oximeter value"
        if key == "rejected":
            text += "   << for testing only, not part of the main MAE"
        elif g["average"] is not None:
            text += f", average HR {g['average']:.1f} bpm"
        print(text)
    print(f"  {'No HR':<20} {s['no_hr']:>3} runs, {s['rejected']['results']} of them rejected")
    print(f"  {'No oximeter value':<20} {s['no_oximeter']:>3} runs")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--webcam", type=Path, default=ROOT / "results" / "live_shift5", help="folder with the webcam results")
    ap.add_argument("--videos", type=Path, default=ROOT / "results" / "predictions_shift5", help="folder with the video results")
    args = ap.parse_args()
    webcam, notes = read_rows(sorted(args.webcam.glob(f"{WEBCAM_FILE}*.csv")), WEBCAM_COLUMNS)
    runs, more = read_rows(sorted(args.videos.glob(f"*/{VIDEO_FILE}*.csv")), VIDEO_COLUMNS)
    videos = newest_runs(runs)
    print_summary("WEBCAM", summarize(webcam))
    print_summary("VIDEOS", summarize(videos))
    if len(runs) > len(videos):
        print(f"  {len(runs) - len(videos)} older runs of the same videos are not counted")
    for note in notes + more:
        print(f"Note: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
