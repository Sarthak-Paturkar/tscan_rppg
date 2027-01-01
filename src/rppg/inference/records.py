"""The CSV files with one row per measurement, and the question for the oximeter value. No measuring happens here.

Existing rows are never changed. If a file has other columns, or is open in Excel, a new numbered file is started.
"""
from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

from .final_hr import FinalHR, FoldReading

FOLDS = 5
OXIMETER_RANGE = (30.0, 250.0)          # bpm; anything else is a typing mistake
FOLD_COLUMNS = [f"fold{i + 1}_{name}" for i in range(FOLDS) for name in ("hr_bpm", "quality_db", "clear_windows", "windows")]
MAIN_COLUMNS = ["time", "hr_bpm", "rejected_hr_bpm", "status", "quality_db", "oximeter_bpm"]           # first in both files
WEBCAM_COLUMNS = MAIN_COLUMNS + ["fps", "clear_windows", "windows", "recorded_s", "usable_s", "calculation_s", "reason",
                                 "screen_warnings", "model_warnings", "folds_agree", "folds_used"] + FOLD_COLUMNS
VIDEO_COLUMNS = MAIN_COLUMNS + ["video", "fps", "clear_windows", "windows", "usable_s", "reason", "model_warnings",
                                "folds_agree", "folds_used"] + FOLD_COLUMNS
WEBCAM_FILE, REPLAY_FILE, VIDEO_FILE = "webcam_results", "replay_results", "result"


def number(value: float | None) -> str:
    return "" if value is None else str(round(float(value), 2))


def oximeter_value(text: str) -> float:
    """For --oximeter and for the question after a measurement."""
    try:
        value = float(text.strip().replace(",", "."))
    except ValueError:
        value = float("nan")
    if not OXIMETER_RANGE[0] <= value <= OXIMETER_RANGE[1]:
        raise argparse.ArgumentTypeError(f"enter a number from {OXIMETER_RANGE[0]:.0f} to {OXIMETER_RANGE[1]:.0f}")
    return value


def ask_oximeter(ask: Callable[[str], str] | None = None) -> float | None:
    """None if the user skips it."""
    while True:
        try:
            text = (ask or input)("\nOximeter average, or Enter to skip: ")
            if not text.strip():
                return None
            return oximeter_value(text)
        except argparse.ArgumentTypeError as e:
            print(f"  Please {e}.")
        except (EOFError, KeyboardInterrupt):
            return None


def fold_values(final: FinalHR, folds: list[FoldReading]) -> dict[str, object]:
    """Every fold's HR, how many agree, and the HR that was not shown because the signal was too weak."""
    row: dict[str, object] = {"rejected_hr_bpm": number(final.rejected_hr), "folds_agree": final.agree, "folds_used": " ".join(str(k + 1) for k in final.used)}
    for f in folds:
        row.update({f"fold{f.number + 1}_hr_bpm": number(f.hr), f"fold{f.number + 1}_quality_db": number(f.quality_db),
                    f"fold{f.number + 1}_clear_windows": f.clear, f"fold{f.number + 1}_windows": f.windows})
    return row


def _accepts(path: Path, columns: list[str]) -> bool:
    """True if this file has exactly these columns and its last line is complete."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        same = next(csv.reader(f), None) == columns
    return same and path.read_bytes().endswith(b"\n")


def append_row(folder: Path, name: str, columns: list[str], row: dict[str, object]) -> Path:
    """Add one row to NAME.csv, else to NAME_2.csv, NAME_3.csv, ... Returns the file used."""
    folder.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):
        path = folder / (f"{name}.csv" if n == 1 else f"{name}_{n}.csv")
        try:
            new = not path.exists()
            if not new and not _accepts(path, columns):
                continue
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, columns)
                if new:
                    writer.writeheader()
                writer.writerow(row)
            return path
        except PermissionError:             # open in Excel
            continue
    raise PermissionError(f"Could not write a results file in {folder}")
