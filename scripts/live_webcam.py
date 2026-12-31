"""Live heart rate from the webcam, with the trained TS-CAN folds.

    python scripts/live_webcam.py                                   live, built-in camera
    python scripts/live_webcam.py --measure 60                      one continuous 60 s measurement, one final HR
    python scripts/live_webcam.py --measure 60 --compare            the same 60 s, calculated normally and with shift 5
    python scripts/live_webcam.py --seconds 20                      live HR from the last 20 s instead of 30 s
    python scripts/live_webcam.py --camera 1 --log                  another camera, readings saved as CSV
    python scripts/live_webcam.py --replay input_videos/my.mp4      a recorded video through the same live code

With --measure no HR is shown while recording: the models run once, after the recording.
Press W to show or hide the pulse wave of every fold. Close with Q, Esc or the window's X. No picture or video is ever saved.
Research software, not a medical device.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rppg.inference.frame_modes import find_five_folds  # noqa: E402
from rppg.inference.live import (METHODS, MIN_UNBROKEN_S, WAVE_S, WINDOW_S, CameraSource, FinalHR,  # noqa: E402
                                 FoldReading, FoldRecorder, LiveEngine, MeasureEngine, Reading, ReplaySource, Stats, View,
                                 WARNINGS, show_reading, whole)
from rppg.inference.predictor import find_folds  # noqa: E402

TITLE = "TS-CAN live heart rate"
NOTICE = "Research software, not a medical device"
PULSE_AXIS = "relative pulse (no unit)"
METHOD = "NORMAL"               # used by --measure; live_webcam_shift5.py sets "SHIFT 5"
FINAL_AFTER_S = None            # live mode only: live_webcam_shift5.py adds a final result after this many seconds
COMPARE_S = 60.0                # the only length allowed with --compare
FOLDS = 5                       # rows in the fold panel, rounds 0-4

# layout, pixels
PICTURE = (640, 480)
PANEL_W, WAVE_H, FOOTER_H = 380, 142, 28
FOLD_WAVES_H = 190
MARGIN = 24
EXTRA_X = 624                   # left end of the extra information, right of the wave's "time (s)"
PLOT_X = (90, 550)              # left and right end of the waves
FONT = cv2.FONT_HERSHEY_SIMPLEX

# colours, BGR
BACK, PANEL, LINE = (28, 26, 24), (40, 37, 34), (70, 66, 62)
TEXT, DIM = (240, 238, 235), (170, 165, 160)
GREEN, AMBER, GREY, RED = (120, 215, 110), (40, 175, 250), (150, 150, 150), (90, 90, 245)
COLOURS = {"good": GREEN, "low": AMBER, "none": GREY}

LOG_COLUMNS = ["time", "kind", "hr_bpm", "confidence", "quality_db", "fps", "clear_windows", "windows", "seconds_used",
               "calculation_s", "reason", "screen_warnings", "model_warnings"]
LOG_COLUMNS += [f"fold{i + 1}_{name}" for i in range(FOLDS) for name in ("hr_bpm", "quality_db", "clear_windows", "windows")]


# added with --measure. folds_agree: size of the largest group; the old_ values belong to the averaged wave
MEASURE_COLUMNS = ["method", "recorded_s", "usable_s", "folds_agree", "folds_used", "old_hr_bpm", "old_folds_agree"]


# ------------------------------------------------------------------ drawing
def put(canvas: np.ndarray, text: str, x: int, y: int, size: float, colour=TEXT, thick: int = 1) -> None:
    cv2.putText(canvas, text, (x, y), FONT, size, colour, thick, cv2.LINE_AA)


def wrap(text: str, width: int, size: float) -> list[str]:
    """Split a text into lines that fit into `width` pixels."""
    lines, line = [], ""
    for word in text.split():
        longer = f"{line} {word}".strip()
        if line and cv2.getTextSize(longer, FONT, size, 1)[0][0] > width:
            lines.append(line)
            longer = word
        line = longer
    return lines + [line] if line else lines


def put_wrapped(canvas: np.ndarray, text: str, x: int, y: int, width: int, size: float, colour, thick: int = 1) -> int:
    """Returns the y position below the text."""
    for line in wrap(text, width, size):
        put(canvas, line, x, y, size, colour, thick)
        y += int(38 * size) + 4
    return y


def draw_picture(canvas: np.ndarray, view: View, area: tuple[int, int]) -> None:
    """The camera picture, mirrored for the screen only, with the face box."""
    if view.picture is None:
        put(canvas, "Waiting for the camera ...", MARGIN, area[1] // 2, 0.7, DIM)
        return
    h, w = view.picture.shape[:2]
    k = min(area[0] / w, area[1] / h)
    size = (int(w * k), int(h * k))
    small = cv2.flip(cv2.resize(view.picture, size, interpolation=cv2.INTER_AREA), 1)
    if view.box is not None:
        x, y, side, _ = view.box * k
        x = size[0] - x - side
        cv2.rectangle(small, (int(x), int(y)), (int(x + side), int(y + side)), COLOURS[view.level], 2, cv2.LINE_AA)
    x0, y0 = (area[0] - size[0]) // 2, (area[1] - size[1]) // 2
    canvas[y0:y0 + size[1], x0:x0 + size[0]] = small


def draw_panel(canvas: np.ndarray, view: View) -> None:
    """HR, state, messages and numbers, right of the picture."""
    x, width = PICTURE[0] + MARGIN, PANEL_W - 2 * MARGIN
    colour = RED if view.error else COLOURS[view.level]
    put(canvas, "FINAL RESULT" if view.is_final else "HEART RATE", x, 40, 0.55, DIM)
    number = "--" if view.hr is None else f"{view.hr:.0f}"
    put(canvas, number, x, 128, 3.0, colour, 6)
    put(canvas, "bpm", x + cv2.getTextSize(number, FONT, 3.0, 6)[0][0] + 14, 128, 0.9, DIM)
    y = put_wrapped(canvas, view.headline, x, 170, width, 0.65, colour if view.level != "none" or view.error else TEXT, 2)
    if view.countdown is not None and not view.error:
        put(canvas, f"First reading data ready in {np.ceil(view.countdown):.0f} s", x, y, 0.5, DIM)
        done = 1 - view.countdown / MIN_UNBROKEN_S
        cv2.rectangle(canvas, (x, y + 12), (x + width, y + 20), LINE, -1)
        cv2.rectangle(canvas, (x, y + 12), (x + int(width * done), y + 20), GREEN, -1)
        y += 46
    for message in [view.error] if view.error else view.messages[:4]:
        y = put_wrapped(canvas, message, x, y + 4, width, 0.52, TEXT)
    rows = []
    if view.final_countdown is not None and not view.error:
        rows.append(f"Final result data ready in {np.ceil(view.final_countdown):.0f} s")
    if view.age is not None:
        rows.append(f"Newest data in this reading: {view.age:.0f} s ago")
    rows.append(f"Clear windows: {view.clear} of {view.windows}" if view.windows else "Clear windows: --")
    rows.append(f"Camera: {view.fps:.1f} fps")
    for i, row in enumerate(reversed(rows)):
        put(canvas, row, x, PICTURE[1] - 20 - 24 * i, 0.5, DIM)


def draw_curve(canvas: np.ndarray, wave: np.ndarray | None, middle: int, height: int, colour, thick: int) -> None:
    """One pulse wave, scaled to its own largest value."""
    cv2.line(canvas, (PLOT_X[0], middle), (PLOT_X[1], middle), LINE, 1)
    if wave is not None and len(wave) > 1:
        scaled = wave / (np.abs(wave).max() + 1e-9)
        points = np.c_[np.linspace(*PLOT_X, len(scaled)), middle - height * scaled]
        cv2.polylines(canvas, [points.astype(np.int32)], False, colour, thick, cv2.LINE_AA)


def draw_time_axis(canvas: np.ndarray, y: int) -> None:
    """0 is the newest moment in the reading."""
    for second in range(-int(WAVE_S), 1, 2):
        x = int(np.interp(second, (-WAVE_S, 0), PLOT_X))
        put(canvas, str(second), x - (4 if second == 0 else 10), y, 0.4, DIM)
    put(canvas, "time (s)", PLOT_X[1] + 14, y, 0.4, DIM)


def draw_wave(canvas: np.ndarray, view: View, top: int) -> None:
    """The combined pulse wave."""
    put(canvas, f"COMBINED PULSE WAVE, last {WAVE_S:.0f} s of the reading", MARGIN, top + 20, 0.5, DIM)
    put(canvas, PULSE_AXIS, MARGIN, top + 37, 0.4, DIM)
    draw_curve(canvas, view.wave, top + 80, 34, COLOURS[view.level], 2)
    draw_time_axis(canvas, top + 134)


def fold_colour(view: View, fold: FoldReading):
    return GREY if fold.weak or view.hr is None else TEXT


def draw_fold_waves(canvas: np.ndarray, view: View, top: int) -> None:
    """The pulse wave of every fold alone (key W)."""
    put(canvas, "EACH FOLD ALONE", MARGIN, top + 16, 0.5, DIM)
    put(canvas, f"{PULSE_AXIS}, each scaled separately", MARGIN + 180, top + 16, 0.4, DIM)
    for i in range(FOLDS):
        fold = next((f for f in view.folds if f.number == i), None)
        middle = top + 38 + 29 * i
        put(canvas, f"Fold {i + 1}", MARGIN, middle + 4, 0.4, DIM)
        draw_curve(canvas, fold.wave if fold else None, middle, 12, fold_colour(view, fold) if fold else GREY, 1)
    draw_time_axis(canvas, top + FOLD_WAVES_H - 6)


def draw_folds(canvas: np.ndarray, view: View) -> None:
    """One row per fold, below the panel with the main HR."""
    x, top = PICTURE[0] + MARGIN, PICTURE[1]
    put(canvas, "EACH FOLD ALONE", x, top + 20, 0.45, DIM)
    if view.folds and view.hr is None:
        put(canvas, "for checking only", x + 180, top + 20, 0.45, GREY)
    for i in range(FOLDS):
        y = top + 44 + 22 * i
        fold = next((f for f in view.folds if f.number == i), None)
        put(canvas, f"Fold {i + 1}", x, y, 0.45, DIM)
        if fold is None:
            put(canvas, "--", x + 66, y, 0.45, GREY)
            continue
        cells = (f"{fold.hr:.0f} bpm", f"{fold.quality_db:.1f} dB", f"{fold.clear}/{fold.windows}", "weak" if fold.weak else "")
        for text, offset in zip(cells, (66, 146, 226, 288)):
            put(canvas, text, x + offset, y, 0.45, fold_colour(view, fold))


def draw_footer(canvas: np.ndarray, hint: str = "W: fold waves    Q or Esc: close    No video is saved") -> None:
    y, right = canvas.shape[0] - 9, canvas.shape[1] - MARGIN
    put(canvas, NOTICE, MARGIN, y, 0.5, TEXT)
    put(canvas, hint, right - cv2.getTextSize(hint, FONT, 0.5, 1)[0][0], y, 0.5, DIM)


def draw(view: View, fold_waves: bool = False) -> np.ndarray:
    """The whole window. With fold_waves the camera picture gets smaller, the window keeps its size."""
    canvas = np.full((PICTURE[1] + WAVE_H + FOOTER_H, PICTURE[0] + PANEL_W, 3), BACK, np.uint8)
    if view.measurement is not None:
        draw_measurement(canvas, view)
        draw_footer(canvas, "Q or Esc: close    No video is saved")
        return canvas
    canvas[:PICTURE[1] + WAVE_H, PICTURE[0]:] = PANEL
    picture_h = PICTURE[1] - (FOLD_WAVES_H if fold_waves else 0)
    draw_picture(canvas, view, (PICTURE[0], picture_h))
    draw_panel(canvas, view)
    draw_wave(canvas, view, picture_h)
    if fold_waves:
        draw_fold_waves(canvas, view, picture_h + WAVE_H)
    draw_folds(canvas, view)
    draw_footer(canvas)
    return canvas


# ------------------------------------------------------------------ drawing a measurement
@dataclass
class FoldText:
    """One row of the fold list."""
    name: str
    hr: str
    quality: str
    clear: str
    used: bool
    reason: str

    @property
    def status(self) -> str:
        return "USED" if self.used else "NOT USED"


@dataclass
class FinalText:
    """The words and numbers of one final result, for the window and the terminal."""
    hr: str
    confidence: str
    agree: str
    mean: str                   # mean, median and spread are those of the folds that were used
    median: str
    spread: str
    folds: list[FoldText]
    quality: str                # quality and clear windows are those of the averaged wave
    clear: str
    usable: str
    time: str
    old_hr: str
    old_agree: str


def fold_row(number: int, fold: FoldReading | None, final: FinalHR) -> FoldText:
    used = number in final.used
    reason = "in the group" if used else "too far from the group" if final.used else final.reasons[0]
    if fold is None:
        return FoldText(f"Fold {number + 1}", "--", "--", "--", False, "no 12 s window")
    return FoldText(f"Fold {number + 1}", f"{fold.hr:.1f} bpm", f"{fold.quality_db:.1f} dB",
                    f"{fold.clear}/{fold.windows}", used, reason)


def final_text(r: Reading) -> FinalText:
    new, by_number = r.from_folds, {f.number: f for f in r.folds}
    hrs = [f.hr for f in r.folds if f.number in new.used]
    old = "--"
    if new.old_hr is not None:
        old_confidence = "can't measure" if r.result.hr is None else f"{r.result.confidence} confidence"
        old = f"{new.old_hr:.1f} bpm, {old_confidence}"
    return FinalText(
        hr="--" if r.hr is None else f"{r.hr:.0f}",
        confidence="can't measure" if r.hr is None else r.confidence,
        agree=f"{new.agree} of {FOLDS} folds agree" if r.folds else "--",
        mean=f"{np.mean(hrs):.1f} bpm" if hrs else "--", median=f"{np.median(hrs):.1f} bpm" if hrs else "--",
        spread=f"{np.std(hrs, ddof=1):.1f} bpm" if len(hrs) > 1 else "--",
        folds=[fold_row(i, by_number.get(i), new) for i in range(FOLDS)],
        quality="--" if r.quality_db is None else f"{r.quality_db:.1f} dB",
        clear=f"{r.clear} of {len(r.result.windows)}" if r.result.windows else "--",
        usable=f"{whole(r.usable_s)} of {whole(r.recorded_s)} s", time=f"{r.calc_s:.1f} s",
        old_hr=old, old_agree=f"{new.old_agree} of {FOLDS} folds agree" if r.folds else "--")


def draw_messages(canvas: np.ndarray, messages: list[str], x: int, y: int, width: int, bottom: int) -> None:
    """As many whole messages as fit above `bottom`, so that nothing is overwritten."""
    for message in messages:
        height = (int(38 * 0.52) + 4) * len(wrap(message, width, 0.52))
        if y + height > bottom:
            return
        y = put_wrapped(canvas, message, x, y, width, 0.52, TEXT) + 4


def draw_rows(canvas: np.ndarray, rows: list[tuple[str, str]], x: int, y: int, offset: int, step: int) -> None:
    for i, (name, value) in enumerate(rows):
        put(canvas, name, x, y + i * step, 0.5, DIM)
        put(canvas, value, x + offset, y + i * step, 0.5, TEXT)


def draw_final_hr(canvas: np.ndarray, r: Reading, x: int, width: int, size: float, bottom: int) -> View:
    """Method, large HR, confidence and reasons in one column. Returns the view used for the colours."""
    shown, text = View(), final_text(r)
    show_reading(shown, r, [])
    colour = COLOURS[shown.level]
    put(canvas, r.method, x, 48, 0.9, TEXT, 2)
    put(canvas, "FINAL RESULT", x + cv2.getTextSize(r.method, FONT, 0.9, 2)[0][0] + 18, 48, 0.5, DIM)
    thick, base = int(size * 2), 80 + int(22 * size)
    put(canvas, text.hr, x, base, size, colour, thick)
    put(canvas, "bpm", x + cv2.getTextSize(text.hr, FONT, size, thick)[0][0] + 16, base, 0.9, DIM)
    headline = shown.headline or "GOOD CONFIDENCE"
    if r.hr is not None and r.confidence == "low":
        headline = "LOW CONFIDENCE"                         # also with a warning, which is listed below
    y = put_wrapped(canvas, headline, x, base + 42, width, 0.65, TEXT if shown.level == "none" else colour, 2)
    y = put_wrapped(canvas, "" if text.agree == "--" else text.agree, x, y + 2, width, 0.55, TEXT)
    # the reasons come first: they must be visible even if there is no room for every warning
    seen = [f"Seen in the recording: {WARNINGS[w][1].split(':')[0].lower()}" for w in r.warnings]
    draw_messages(canvas, r.reasons + seen, x, y + 6, width, bottom)
    return shown


def draw_fold_row(canvas: np.ndarray, fold: FoldText, x: int, y: int, offsets: tuple[int, ...], size: float) -> None:
    colour = TEXT if fold.used else GREY
    for text, offset in zip((fold.name, fold.hr, fold.quality, fold.clear, fold.status), offsets):
        put(canvas, text, x + offset, y, size, colour)


def draw_result(canvas: np.ndarray, r: Reading) -> None:
    """One final result, with everything else smaller."""
    shown, text = draw_final_hr(canvas, r, MARGIN, 540, 5.0, PICTURE[1] - 10), final_text(r)
    canvas[:PICTURE[1] + WAVE_H, EXTRA_X:] = PANEL
    x = EXTRA_X + MARGIN
    put(canvas, "ALL FIVE FOLDS: HR, quality, clear 12 s windows", x, 28, 0.42, DIM)
    for i, fold in enumerate(text.folds):
        draw_fold_row(canvas, fold, x, 54 + 42 * i, (0, 56, 146, 222, 290), 0.45)
        put(canvas, fold.reason, x + 56, 71 + 42 * i, 0.4, DIM)
    draw_rows(canvas, [("Mean of used folds", text.mean), ("Median of used folds", text.median),
                       ("Standard deviation", text.spread), ("Combined quality", text.quality),
                       ("Combined clear", text.clear), ("Usable video", text.usable),
                       ("Calculation time", text.time)], x, 282, 200, 34)
    put(canvas, "FOR COMPARISON ONLY: averaged wave of all five folds", x, 540, 0.4, DIM)
    put(canvas, f"Old HR: {text.old_hr}", x, 562, 0.4, DIM)
    put(canvas, f"Old agreement: {text.old_agree}", x, 582, 0.4, DIM)
    draw_wave(canvas, shown, PICTURE[1])


def draw_comparison(canvas: np.ndarray, finals: list[Reading]) -> None:
    """Both methods side by side. No winner is chosen."""
    half = canvas.shape[1] // 2
    canvas[:PICTURE[1] + WAVE_H, half:] = PANEL
    for r, left in zip(finals, (0, half)):
        text, x = final_text(r), left + MARGIN
        draw_final_hr(canvas, r, x, half - 2 * MARGIN, 3.0, 398)
        for i, fold in enumerate(text.folds):
            draw_fold_row(canvas, fold, x, 416 + 20 * i, (0, 48, 126, 192, 240), 0.42)
            put(canvas, fold.reason, x + 316, 416 + 20 * i, 0.38, DIM)
        lines = (f"Used folds: mean {text.mean}, median {text.median}, SD {text.spread}",
                 f"Combined wave: {text.quality}, {text.clear} windows clear",
                 f"Confidence: {text.confidence}.  Calculation time: {text.time}")
        for i, line in enumerate(lines):
            put(canvas, line, x, 520 + 20 * i, 0.42, TEXT)
        put(canvas, f"Old, comparison only: {text.old_hr}, {text.old_agree}", x, 584, 0.38, DIM)
    note = f"Same frames for both. Usable video: {final_text(finals[0]).usable}"
    put(canvas, note, MARGIN, PICTURE[1] + WAVE_H - 14, 0.42, DIM)


def draw_recording(canvas: np.ndarray, view: View) -> None:
    """Camera picture, countdown and progress. No HR."""
    m, x, width = view.measurement, PICTURE[0] + MARGIN, PANEL_W - 2 * MARGIN
    canvas[:PICTURE[1], PICTURE[0]:] = PANEL
    draw_picture(canvas, view, PICTURE)
    put(canvas, " and ".join(m.methods), x, 44, 0.8, TEXT, 2)
    left = f"{np.ceil(m.seconds - m.elapsed):.0f}"
    put(canvas, left, x, 140, 3.0, TEXT, 6)
    put(canvas, "s left", x + cv2.getTextSize(left, FONT, 3.0, 6)[0][0] + 14, 140, 0.9, DIM)
    recording = f"Capturing continuous {m.seconds:.0f}-second measurement"
    headline = recording if m.phase == "recording" else "Looking for your face"
    y = put_wrapped(canvas, headline, x, 186, width, 0.65, TEXT, 2)
    draw_messages(canvas, view.messages, x, y + 10, width, PICTURE[1] - 60)
    put(canvas, "The HR comes after the recording. Sit still.", x, PICTURE[1] - 44, 0.45, DIM)
    put(canvas, f"Camera: {view.fps:.1f} fps", x, PICTURE[1] - 20, 0.5, DIM)
    top, right = PICTURE[1] + 62, canvas.shape[1] - MARGIN
    put(canvas, f"Elapsed: {whole(m.elapsed)} of {m.seconds:.0f} s", MARGIN, top - 18, 0.6, TEXT)
    cv2.rectangle(canvas, (MARGIN, top), (right, top + 22), LINE, -1)
    done = int((right - MARGIN) * m.elapsed / m.seconds)
    if done > 0:
        cv2.rectangle(canvas, (MARGIN, top), (MARGIN + done, top + 22), GREEN, -1)


def draw_processing(canvas: np.ndarray, view: View) -> None:
    m = view.measurement
    put(canvas, "Processing TS-CAN models", MARGIN, 220, 1.2, TEXT, 2)
    step = m.methods.index(m.now) + 1 if m.now in m.methods else 1
    now = m.now or m.methods[0]
    put(canvas, f"{now}, all five folds" + (f" ({step} of {len(m.methods)})" if len(m.methods) > 1 else ""),
        MARGIN, 270, 0.7, DIM)
    put(canvas, f"{m.processing_s:.0f} s", MARGIN, 320, 0.7, DIM)
    put(canvas, f"All {m.seconds:.0f} s are recorded and the camera is off. You can move.", MARGIN, 370, 0.6, DIM)


def draw_measurement(canvas: np.ndarray, view: View) -> None:
    m = view.measurement
    if view.error:
        put(canvas, view.headline, MARGIN, 220, 1.2, RED, 2)
        put_wrapped(canvas, view.error, MARGIN, 270, canvas.shape[1] - 2 * MARGIN, 0.7, TEXT)
    elif m.phase == "processing":
        draw_processing(canvas, view)
    elif m.phase == "done":
        draw_result(canvas, m.finals[0]) if len(m.finals) == 1 else draw_comparison(canvas, m.finals)
    else:
        draw_recording(canvas, view)


# ------------------------------------------------------------------ text output
def fold_text(fold: FoldReading) -> str:
    return (f"Fold {fold.number + 1}: {fold.hr:.0f} bpm, {fold.quality_db:.1f} dB, {fold.clear}/{fold.windows} clear"
            + (" (weak)" if fold.weak else ""))


def fold_cells(folds: list[FoldReading]) -> list:
    """CSV values in the order of LOG_COLUMNS; empty where a fold gave nothing."""
    by_number = {f.number: f for f in folds}
    cells = []
    for i in range(FOLDS):
        f = by_number.get(i)
        cells += [f"{f.hr:.1f}", f"{f.quality_db:.2f}", f.clear, f.windows] if f else [""] * 4
    return cells


def print_final(r: Reading) -> None:
    """One final result of a measurement in the terminal."""
    text = final_text(r)
    main_text = "Can't measure" if r.hr is None else f"{text.hr} bpm, {text.confidence} confidence"
    print(f"\nFINAL RESULT, {r.method}: {main_text}")
    if r.reason:
        print(f"  why:              {r.reason}")
    if r.warnings:
        print(f"  seen in the data: {', '.join(r.warnings)}")
    for f in text.folds:
        print(f"  {f.name}: {f.hr:>9}  {f.quality:>8}  {f.clear:>7} clear  {f.status}, {f.reason}")
    print(f"  agreement:        {text.agree}\n"
          f"  used folds:       mean {text.mean}, median {text.median}, standard deviation {text.spread}\n"
          f"  combined wave:    {text.quality}, {text.clear} windows clear\n"
          f"  usable video:     {text.usable}\n  calculation time: {text.time}\n"
          f"  old HR, for comparison only: {text.old_hr}, {text.old_agree}", flush=True)


def print_comparison(finals: list[Reading]) -> None:
    texts = [final_text(r) for r in finals]
    rows = [("", [r.method for r in finals]), ("Final HR", [t.hr + (" bpm" if t.hr != "--" else "") for t in texts])]
    rows += [(name, [getattr(t, key) for t in texts]) for name, key in (
        ("Confidence", "confidence"), ("Agreement", "agree"), ("Mean", "mean"), ("Median", "median"),
        ("Standard deviation", "spread"), ("Combined quality", "quality"),
        ("Combined clear", "clear"), ("Usable video", "usable"), ("Calculation time", "time"),
        ("Old HR", "old_hr"), ("Old agreement", "old_agree"))]
    print("\nSame recording, same frames:")
    for name, values in rows:
        print(f"  {name:20}" + "".join(f"{v:32}" for v in values).rstrip())


class ReadingLog:
    """Prints every reading, and with --log also writes it to a CSV file. Numbers only, no pictures."""

    def __init__(self, folder: Path | None, measurement: bool = False):
        self._file = self._writer = None
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"live_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self._file = open(path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(LOG_COLUMNS + (MEASURE_COLUMNS if measurement else []))
            print(f"Log: {path}")

    def __call__(self, reading: Reading) -> None:
        r, quality = reading.result, reading.quality_db
        hr = "" if reading.hr is None else f"{reading.hr:.1f}"
        kind = "final" if reading.final else "live"
        if reading.method:
            print_final(reading)
        else:
            self._print(reading, hr, kind)
        if self._writer:
            row = [datetime.now().isoformat(timespec="milliseconds"), kind, hr, reading.confidence,
                   "" if quality is None else f"{quality:.2f}", f"{reading.fps:.2f}", reading.clear,
                   len(r.windows), f"{reading.seconds:.1f}", f"{reading.calc_s:.2f}", reading.reason,
                   "; ".join(reading.warnings), "; ".join(r.warnings), *fold_cells(reading.folds)]
            if reading.method:
                new = reading.from_folds
                row += [reading.method, f"{reading.recorded_s:.1f}", f"{reading.usable_s:.1f}",
                        new.agree, " ".join(str(k + 1) for k in new.used),
                        "" if new.old_hr is None else f"{new.old_hr:.1f}", new.old_agree]
            self._writer.writerow(row)
            self._file.flush()

    @staticmethod
    def _print(reading: Reading, hr: str, kind: str) -> None:
        r = reading.result
        print(f"{datetime.now():%H:%M:%S}  {kind:5}  HR {hr or '--':>5}  {r.confidence:4}  "
              f"{reading.clear} of {len(r.windows)} windows clear, {reading.seconds:.0f} s of data, "
              f"calculated in {reading.calc_s:.1f} s  {r.reason}  {' '.join(reading.warnings)}".rstrip(), flush=True)
        if reading.final:
            for fold in reading.folds:
                print(f"          {fold_text(fold)}", flush=True)

    def close(self) -> None:
        if self._file:
            self._file.close()


def print_camera(stats: Stats) -> None:
    print(f"Camera:            {stats.camera_fps:.1f} fps, {stats.frames} frames read, {stats.crops} cropped")
    print(f"Frames waiting:    {stats.mean_waiting:.1f} on average, {stats.max_waiting} at most")
    print(f"Detection skipped: {100 * stats.skipped_share:.1f}% of the cropped frames")


def print_stats(stats: Stats) -> None:
    print_camera(stats)
    calc = f"{np.median(stats.calc_s):.1f} s (longest {max(stats.calc_s):.1f} s)" if stats.calc_s else "none finished"
    print(f"HR calculation:    {calc}")


# ------------------------------------------------------------------ main
def show_window(engine: LiveEngine, title: str) -> None:
    """Draw until the user closes the window. An error stays visible until then."""
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    fold_waves = False
    while True:
        cv2.imshow(title, draw(engine.view(), fold_waves))
        key = cv2.waitKey(25) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return
        if key in (ord("w"), ord("W")):
            fold_waves = not fold_waves
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            return


def measure_seconds(text: str) -> float:
    value = float(text)
    if not MIN_UNBROKEN_S <= value <= 300:
        raise argparse.ArgumentTypeError(f"must be between {MIN_UNBROKEN_S:.0f} and 300 seconds")
    return value


def live_seconds(text: str) -> float:
    value = float(text)
    if not MIN_UNBROKEN_S <= value <= WINDOW_S:
        raise argparse.ArgumentTypeError(f"must be between {MIN_UNBROKEN_S:.0f} and {WINDOW_S:.0f} seconds")
    return value


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="0 is usually the built-in camera")
    ap.add_argument("--replay", type=Path, help="a recorded video instead of the camera")
    ap.add_argument("--measure", type=measure_seconds, metavar="SECONDS",
                    help="record this long without a pause, e.g. 60, then show one final HR")
    ap.add_argument("--compare", action="store_true",
                    help=f"with --measure {COMPARE_S:.0f}: calculate the same recording normally and with shift 5")
    ap.add_argument("--seconds", type=live_seconds, default=None,
                    help=f"data used for each live HR, {MIN_UNBROKEN_S:.0f} to {WINDOW_S:.0f} (default {WINDOW_S:.0f}). "
                         "Less is faster but less certain")
    ap.add_argument("--log", action="store_true", help="save the readings in results/live/ (numbers only)")
    ap.add_argument("--no-window", action="store_true", help="with --replay: print the readings and stop at the end")
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    args = ap.parse_args()
    if args.no_window and not args.replay:
        ap.error("--no-window needs --replay")
    if args.replay and not args.replay.exists():
        ap.error(f"file not found: {args.replay}")
    if args.compare and args.measure != COMPARE_S:
        ap.error(f"--compare needs --measure {COMPARE_S:.0f}")
    if args.measure and args.seconds is not None:
        ap.error("--seconds is for the live HR. With --measure there is none, so leave it out")
    return args


def load_folds(args: argparse.Namespace) -> list:
    """The trained folds. A measurement needs all five."""
    folds, notes = find_five_folds(args.checkpoints) if args.measure else find_folds(args.checkpoints)
    for note in notes:
        print(note)
    if not folds:
        raise SystemExit(f"No trained TS-CAN checkpoint found in {args.checkpoints}. See README_PIPELINE.md.")
    if args.measure and len(folds) != FOLDS:
        raise SystemExit(f"--measure needs all five checkpoints, but {args.checkpoints} has {len(folds)}.")
    print(f"Models: {', '.join(f.name for f in folds)}\n{NOTICE}")
    return folds


def make_engine(args: argparse.Namespace, folds: list, log: ReadingLog) -> tuple[LiveEngine, str]:
    """The engine for the chosen mode, and the window title."""
    source = ReplaySource(args.replay) if args.replay else CameraSource(args.camera)
    if not args.measure:
        return LiveEngine(source, FoldRecorder(folds), FINAL_AFTER_S, on_reading=log,
                          window_s=args.seconds or WINDOW_S), TITLE
    names = list(METHODS) if args.compare else [METHOD]
    engine = MeasureEngine(source, {name: METHODS[name](folds) for name in names}, args.measure, on_reading=log)
    return engine, f"TS-CAN {args.measure:.0f}-second measurement - {' and '.join(names)}"


def main() -> int:
    args = parse_args()
    folds = load_folds(args)
    log = ReadingLog(ROOT / "results" / "live" if args.log else None, bool(args.measure))
    engine, title = make_engine(args, folds, log)
    engine.start()
    try:
        if args.no_window:
            while not engine.done.wait(0.2):
                pass
        else:
            show_window(engine, title)
    except KeyboardInterrupt:
        pass
    finally:
        view = engine.view()
        still_running = engine.stop()
        cv2.destroyAllWindows()
        log.close()
    unfinished = ""
    if args.measure:
        unfinished = engine.unfinished()
        if args.compare and not unfinished and not view.error:
            print_comparison(view.measurement.finals)
        print()
        print_camera(engine.stats())
    else:
        print_stats(engine.stats())
    if still_running:
        print(f"These threads did not stop in time: {', '.join(still_running)}")
    if view.error:
        print(f"Stopped: {view.error}" + (" No final HR." if args.measure else ""))
    if unfinished:
        print(unfinished)
    return 1 if view.error or still_running or unfinished else 0


if __name__ == "__main__":
    sys.exit(main())
