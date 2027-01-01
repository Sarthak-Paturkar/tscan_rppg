"""The window, terminal text and log of the webcam measurement. No measuring happens here."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .final_hr import TOO_WEAK, FinalHR, FoldReading, whole
from .live import WARNINGS, WAVE_S, MeasureEngine, Reading, Stats, View
from .predictor import FOLDS
from .records import WEBCAM_COLUMNS, WEBCAM_FILE, append_row, fold_values, number

NOTICE = "Research software, not a medical device"
PULSE_AXIS = "relative pulse (no unit)"
METHOD = "SHIFT 5"

# layout, pixels
PICTURE = (640, 480)
PANEL_W, WAVE_H, FOOTER_H = 380, 142, 28
MARGIN = 24
EXTRA_X = 624                   # left end of the extra information, right of the wave's "time (s)"
PLOT_X = (90, 550)              # left and right end of the wave
FONT = cv2.FONT_HERSHEY_SIMPLEX

# colours, BGR
BACK, PANEL, LINE = (28, 26, 24), (40, 37, 34), (70, 66, 62)
TEXT, DIM = (240, 238, 235), (170, 165, 160)
GREEN, AMBER, GREY, RED = (120, 215, 110), (40, 175, 250), (150, 150, 150), (90, 90, 245)
COLOURS = {"good": GREEN, "low": AMBER, "rejected": GREY, "none": GREY}

HEADLINES = {"good": "GOOD CONFIDENCE", "low": "LOW CONFIDENCE", "rejected": f"Can't measure: {TOO_WEAK}", "none": "Can't measure"}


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
        cv2.rectangle(small, (int(x), int(y)), (int(x + side), int(y + side)), GREY, 2, cv2.LINE_AA)
    x0, y0 = (area[0] - size[0]) // 2, (area[1] - size[1]) // 2
    canvas[y0:y0 + size[1], x0:x0 + size[0]] = small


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


def draw_wave(canvas: np.ndarray, wave: np.ndarray, colour, top: int) -> None:
    """The combined pulse wave."""
    put(canvas, f"COMBINED PULSE WAVE, last {WAVE_S:.0f} s of the recording", MARGIN, top + 20, 0.5, DIM)
    put(canvas, PULSE_AXIS, MARGIN, top + 37, 0.4, DIM)
    draw_curve(canvas, wave, top + 80, 34, colour, 2)
    draw_time_axis(canvas, top + 134)


def draw_footer(canvas: np.ndarray) -> None:
    y, right, hint = canvas.shape[0] - 9, canvas.shape[1] - MARGIN, "Q or Esc: close    No video is saved"
    put(canvas, NOTICE, MARGIN, y, 0.5, TEXT)
    put(canvas, hint, right - cv2.getTextSize(hint, FONT, 0.5, 1)[0][0], y, 0.5, DIM)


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
    """The words and numbers of the final result, for the window and the terminal."""
    hr: str
    agree: str
    mean: str                   # mean, median and spread are those of the folds that were used
    median: str
    spread: str
    folds: list[FoldText]
    quality: str                # quality and clear windows are those of the combined wave
    clear: str
    usable: str
    time: str


def fold_row(number: int, fold: FoldReading | None, final: FinalHR) -> FoldText:
    used = number in final.used
    reason = "in the group" if used else "too far from the group" if final.used else final.reasons[0]
    if fold is None:
        return FoldText(f"Fold {number + 1}", "--", "--", "--", False, "no 12 s window")
    hr = "--" if final.confidence == "rejected" else f"{fold.hr:.1f} bpm"           # a rejected HR is shown nowhere
    return FoldText(f"Fold {number + 1}", hr, f"{fold.quality_db:.1f} dB",
                    f"{fold.clear}/{fold.windows}", used, reason)


def other_reasons(final: FinalHR) -> list[str]:
    """The reasons that the headline does not say already."""
    return [reason for reason in final.reasons if reason != TOO_WEAK]


def final_text(r: Reading) -> FinalText:
    result, final, by_number = r.result, r.result.final, {f.number: f for f in r.result.folds}
    hrs = [f.hr for f in result.folds if f.number in final.used]
    return FinalText(
        hr="--" if r.hr is None else f"{r.hr:.0f}",
        agree=f"{final.agree} of {FOLDS} folds agree" if result.folds else "--",
        mean=f"{np.mean(hrs):.1f} bpm" if hrs else "--", median=f"{np.median(hrs):.1f} bpm" if hrs else "--",
        spread=f"{np.std(hrs, ddof=1):.1f} bpm" if len(hrs) > 1 else "--",
        folds=[fold_row(i, by_number.get(i), final) for i in range(FOLDS)],
        quality="--" if result.quality_db is None else f"{result.quality_db:.1f} dB",
        clear=f"{result.clear} of {len(result.windows)}" if result.windows else "--",
        usable=f"{whole(result.usable_s)} of {whole(r.recorded_s)} s", time=f"{r.calc_s:.1f} s")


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


def draw_final_hr(canvas: np.ndarray, r: Reading, x: int, width: int, size: float, bottom: int) -> None:
    """Large HR, confidence and reasons in one column."""
    text, colour = final_text(r), COLOURS[r.confidence]
    put(canvas, METHOD, x, 48, 0.9, TEXT, 2)
    put(canvas, "FINAL RESULT", x + cv2.getTextSize(METHOD, FONT, 0.9, 2)[0][0] + 18, 48, 0.5, DIM)
    thick, base = int(size * 2), 80 + int(22 * size)
    put(canvas, text.hr, x, base, size, colour, thick)
    put(canvas, "bpm", x + cv2.getTextSize(text.hr, FONT, size, thick)[0][0] + 16, base, 0.9, DIM)
    y = put_wrapped(canvas, HEADLINES[r.confidence], x, base + 42, width, 0.65, TEXT if r.hr is None else colour, 2)
    y = put_wrapped(canvas, "" if text.agree == "--" else text.agree, x, y + 2, width, 0.55, TEXT)
    # the reasons come first: they must be visible even if there is no room for every warning
    seen = [f"Seen in the recording: {WARNINGS[w][1].split(':')[0].lower()}" for w in r.warnings]
    draw_messages(canvas, other_reasons(r.result.final) + seen, x, y + 6, width, bottom)


def draw_fold_row(canvas: np.ndarray, fold: FoldText, x: int, y: int, offsets: tuple[int, ...], size: float) -> None:
    colour = TEXT if fold.used else GREY
    for text, offset in zip((fold.name, fold.hr, fold.quality, fold.clear, fold.status), offsets):
        put(canvas, text, x + offset, y, size, colour)


def draw_result(canvas: np.ndarray, r: Reading) -> None:
    """The final result, with everything else smaller."""
    draw_final_hr(canvas, r, MARGIN, 540, 5.0, PICTURE[1] - 10)
    text = final_text(r)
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
    draw_wave(canvas, r.wave, COLOURS[r.confidence], PICTURE[1])


def draw_recording(canvas: np.ndarray, view: View) -> None:
    """Camera picture, countdown and progress. No HR."""
    x, width = PICTURE[0] + MARGIN, PANEL_W - 2 * MARGIN
    canvas[:PICTURE[1], PICTURE[0]:] = PANEL
    draw_picture(canvas, view, PICTURE)
    put(canvas, METHOD, x, 44, 0.8, TEXT, 2)
    left = f"{np.ceil(view.seconds - view.elapsed):.0f}"
    put(canvas, left, x, 140, 3.0, TEXT, 6)
    put(canvas, "s left", x + cv2.getTextSize(left, FONT, 3.0, 6)[0][0] + 14, 140, 0.9, DIM)
    recording = f"Capturing continuous {view.seconds:.0f}-second measurement"
    headline = recording if view.phase == "recording" else "Looking for your face"
    y = put_wrapped(canvas, headline, x, 186, width, 0.65, TEXT, 2)
    draw_messages(canvas, view.messages, x, y + 10, width, PICTURE[1] - 60)
    put(canvas, "The HR comes after the recording. Sit still.", x, PICTURE[1] - 44, 0.45, DIM)
    put(canvas, f"Camera: {view.fps:.1f} fps", x, PICTURE[1] - 20, 0.5, DIM)
    top, right = PICTURE[1] + 62, canvas.shape[1] - MARGIN
    put(canvas, f"Elapsed: {whole(view.elapsed)} of {view.seconds:.0f} s", MARGIN, top - 18, 0.6, TEXT)
    cv2.rectangle(canvas, (MARGIN, top), (right, top + 22), LINE, -1)
    done = int((right - MARGIN) * view.elapsed / view.seconds)
    if done > 0:
        cv2.rectangle(canvas, (MARGIN, top), (MARGIN + done, top + 22), GREEN, -1)


def draw_processing(canvas: np.ndarray, view: View) -> None:
    put(canvas, "Processing TS-CAN models", MARGIN, 220, 1.2, TEXT, 2)
    put(canvas, f"{METHOD}, all five folds", MARGIN, 270, 0.7, DIM)
    put(canvas, f"{view.processing_s:.0f} s", MARGIN, 320, 0.7, DIM)
    put(canvas, f"All {view.seconds:.0f} s are recorded and the camera is off. You can move.", MARGIN, 370, 0.6, DIM)


def draw(view: View) -> np.ndarray:
    """The whole window."""
    canvas = np.full((PICTURE[1] + WAVE_H + FOOTER_H, PICTURE[0] + PANEL_W, 3), BACK, np.uint8)
    if view.error:
        put(canvas, "NO FINAL HR", MARGIN, 220, 1.2, RED, 2)
        put_wrapped(canvas, view.error, MARGIN, 270, canvas.shape[1] - 2 * MARGIN, 0.7, TEXT)
    elif view.phase == "processing":
        draw_processing(canvas, view)
    elif view.phase == "done":
        draw_result(canvas, view.final)
    else:
        draw_recording(canvas, view)
    draw_footer(canvas)
    return canvas


def show_window(engine: MeasureEngine, title: str) -> None:
    """Draw until the user closes the window. A result or an error stays visible until then."""
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    while True:
        cv2.imshow(title, draw(engine.view()))
        if cv2.waitKey(25) & 0xFF in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            return


# ------------------------------------------------------------------ terminal and log
def print_final(r: Reading) -> None:
    text = final_text(r)
    print(f"\nFINAL RESULT, {METHOD}: " + (
        HEADLINES[r.confidence] if r.hr is None else f"{text.hr} bpm, {r.confidence} confidence"))
    if other_reasons(r.result.final):
        print(f"  why:              {'; '.join(other_reasons(r.result.final))}")
    if r.warnings:
        print(f"  seen in the data: {', '.join(r.warnings)}")
    for f in text.folds:
        print(f"  {f.name}: {f.hr:>9}  {f.quality:>8}  {f.clear:>7} clear  {f.status}, {f.reason}")
    print(f"  agreement:        {text.agree}\n"
          f"  used folds:       mean {text.mean}, median {text.median}, standard deviation {text.spread}\n"
          f"  combined wave:    {text.quality}, {text.clear} windows clear\n"
          f"  usable video:     {text.usable}\n  calculation time: {text.time}", flush=True)


def print_camera(stats: Stats) -> None:
    print(f"\nCamera:            {stats.camera_fps:.1f} fps, {stats.frames} frames read, {stats.crops} cropped")
    print(f"Frames waiting:    {stats.mean_waiting:.1f} on average, {stats.max_waiting} at most")
    print(f"Detection skipped: {100 * stats.skipped_share:.1f}% of the cropped frames")


def save_log(folder: Path, r: Reading, oximeter: float | None = None, name: str = WEBCAM_FILE) -> Path:
    """Add the numbers of one measurement as a row. No pictures."""
    result = r.result
    row = dict(time=datetime.now().isoformat(timespec="milliseconds"), hr_bpm=number(r.hr), status=r.confidence,
               quality_db=number(result.quality_db), oximeter_bpm=number(oximeter), fps=number(r.fps), clear_windows=result.clear,
               windows=len(result.windows), recorded_s=f"{r.recorded_s:.1f}", usable_s=f"{result.usable_s:.1f}",
               calculation_s=number(r.calc_s), reason=result.reason, screen_warnings="; ".join(r.warnings),
               model_warnings="; ".join(result.warnings), **fold_values(result.final, result.folds))
    return append_row(folder, name, WEBCAM_COLUMNS, row)
