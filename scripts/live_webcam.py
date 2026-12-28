"""Live heart rate from the webcam, with the trained TS-CAN folds.

    python scripts/live_webcam.py                                   live, built-in camera
    python scripts/live_webcam.py --measure 60                      also one final result from 60 s
    python scripts/live_webcam.py --camera 1 --log                  another camera, readings saved as CSV
    python scripts/live_webcam.py --replay input_videos/my.mp4      a recorded video through the same live code

Close with Q, Esc or the window's X. No picture or video is ever saved.
Research software, not a medical device.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rppg.inference.live import (MIN_UNBROKEN_S, WAVE_S, CameraSource, LiveEngine, Reading,  # noqa: E402
                                 ReplaySource, Stats, View)
from rppg.inference.predictor import HeartRatePredictor, find_folds  # noqa: E402

TITLE = "TS-CAN live heart rate"
NOTICE = "Research software, not a medical device"

# layout, pixels
PICTURE = (640, 480)
PANEL_W, WAVE_H = 380, 170
MARGIN = 24
FONT = cv2.FONT_HERSHEY_SIMPLEX

# colours, BGR
BACK, PANEL, LINE = (28, 26, 24), (40, 37, 34), (70, 66, 62)
TEXT, DIM = (240, 238, 235), (170, 165, 160)
GREEN, AMBER, GREY, RED = (120, 215, 110), (40, 175, 250), (150, 150, 150), (90, 90, 245)
COLOURS = {"good": GREEN, "low": AMBER, "none": GREY}

LOG_COLUMNS = ["time", "kind", "hr_bpm", "confidence", "quality_db", "fps", "clear_windows", "windows", "seconds_used",
               "calculation_s", "reason", "screen_warnings", "model_warnings"]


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


def draw_picture(canvas: np.ndarray, view: View) -> None:
    """The camera picture, mirrored for the screen only, with the face box."""
    if view.picture is None:
        put(canvas, "Waiting for the camera ...", MARGIN, PICTURE[1] // 2, 0.7, DIM)
        return
    h, w = view.picture.shape[:2]
    k = min(PICTURE[0] / w, PICTURE[1] / h)
    size = (int(w * k), int(h * k))
    small = cv2.flip(cv2.resize(view.picture, size, interpolation=cv2.INTER_AREA), 1)
    if view.box is not None:
        x, y, side, _ = view.box * k
        x = size[0] - x - side
        cv2.rectangle(small, (int(x), int(y)), (int(x + side), int(y + side)), COLOURS[view.level], 2, cv2.LINE_AA)
    x0, y0 = (PICTURE[0] - size[0]) // 2, (PICTURE[1] - size[1]) // 2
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


def draw_wave(canvas: np.ndarray, view: View) -> None:
    """The last seconds of the predicted pulse, below the picture."""
    top, right = PICTURE[1], canvas.shape[1] - MARGIN
    put(canvas, f"PREDICTED PULSE WAVE, last {WAVE_S:.0f} s of the reading", MARGIN, top + 26, 0.5, DIM)
    middle = top + 88
    cv2.line(canvas, (MARGIN, middle), (right, middle), LINE, 1)
    if view.wave is not None and len(view.wave) > 1:
        scaled = view.wave / (np.abs(view.wave).max() + 1e-9)
        points = np.c_[np.linspace(MARGIN, right, len(scaled)), middle - 42 * scaled]
        cv2.polylines(canvas, [points.astype(np.int32)], False, COLOURS[view.level], 2, cv2.LINE_AA)
    put(canvas, NOTICE, MARGIN, top + WAVE_H - 14, 0.5, TEXT)
    hint = "Q or Esc: close    No video is saved"
    put(canvas, hint, right - cv2.getTextSize(hint, FONT, 0.5, 1)[0][0], top + WAVE_H - 14, 0.5, DIM)


def draw(view: View) -> np.ndarray:
    canvas = np.full((PICTURE[1] + WAVE_H, PICTURE[0] + PANEL_W, 3), BACK, np.uint8)
    canvas[:PICTURE[1], PICTURE[0]:] = PANEL
    draw_picture(canvas, view)
    draw_panel(canvas, view)
    draw_wave(canvas, view)
    return canvas


# ------------------------------------------------------------------ text output
class ReadingLog:
    """Prints every reading, and with --log also writes it to a CSV file. Numbers only, no pictures."""

    def __init__(self, folder: Path | None):
        self._file = self._writer = None
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"live_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self._file = open(path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(LOG_COLUMNS)
            print(f"Log: {path}")

    def __call__(self, reading: Reading) -> None:
        r, quality = reading.result, reading.quality_db
        hr = "" if r.hr is None else f"{r.hr:.1f}"
        kind = "final" if reading.final else "live"
        print(f"{datetime.now():%H:%M:%S}  {kind:5}  HR {hr or '--':>5}  {r.confidence:4}  "
              f"{reading.clear} of {len(r.windows)} windows clear, {reading.seconds:.0f} s of data, "
              f"calculated in {reading.calc_s:.1f} s  {r.reason}  {' '.join(reading.warnings)}".rstrip(), flush=True)
        if self._writer:
            self._writer.writerow([datetime.now().isoformat(timespec="milliseconds"), kind, hr, r.confidence,
                                   "" if quality is None else f"{quality:.2f}", f"{reading.fps:.2f}", reading.clear,
                                   len(r.windows), f"{reading.seconds:.1f}", f"{reading.calc_s:.2f}", r.reason,
                                   "; ".join(reading.warnings), "; ".join(r.warnings)])
            self._file.flush()

    def close(self) -> None:
        if self._file:
            self._file.close()


def print_stats(stats: Stats) -> None:
    calc = f"{np.median(stats.calc_s):.1f} s (longest {max(stats.calc_s):.1f} s)" if stats.calc_s else "none finished"
    print(f"Camera:            {stats.camera_fps:.1f} fps, {stats.frames} frames read, {stats.crops} cropped")
    print(f"Frames waiting:    {stats.mean_waiting:.1f} on average, {stats.max_waiting} at most")
    print(f"Detection skipped: {100 * stats.skipped_share:.1f}% of the cropped frames")
    print(f"HR calculation:    {calc}")


# ------------------------------------------------------------------ main
def show_window(engine: LiveEngine) -> None:
    """Draw until the user closes the window. An error stays visible until then."""
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    while True:
        cv2.imshow(TITLE, draw(engine.view()))
        if (cv2.waitKey(25) & 0xFF) in (ord("q"), ord("Q"), 27):
            return
        if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            return


def measure_seconds(text: str) -> float:
    value = float(text)
    if not MIN_UNBROKEN_S <= value <= 300:
        raise argparse.ArgumentTypeError(f"must be between {MIN_UNBROKEN_S:.0f} and 300 seconds")
    return value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="0 is usually the built-in camera")
    ap.add_argument("--replay", type=Path, help="a recorded video instead of the camera")
    ap.add_argument("--measure", type=measure_seconds, metavar="SECONDS", help="one final result from this much data, e.g. 60")
    ap.add_argument("--log", action="store_true", help="save the readings in results/live/ (numbers only)")
    ap.add_argument("--no-window", action="store_true", help="with --replay: print the readings and stop at the end")
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    args = ap.parse_args()
    if args.no_window and not args.replay:
        ap.error("--no-window needs --replay")
    if args.replay and not args.replay.exists():
        ap.error(f"file not found: {args.replay}")

    folds, notes = find_folds(args.checkpoints)
    for note in notes:
        print(note)
    if not folds:
        print(f"No trained TS-CAN checkpoint found in {args.checkpoints}. See README_PIPELINE.md.")
        return 2
    print(f"Models: {', '.join(f.name for f in folds)}\n{NOTICE}")
    log = ReadingLog(ROOT / "results" / "live" if args.log else None)
    source = ReplaySource(args.replay) if args.replay else CameraSource(args.camera)
    engine = LiveEngine(source, HeartRatePredictor(folds), args.measure, on_reading=log)
    engine.start()
    try:
        if args.no_window:
            while not engine.done.wait(0.2):
                pass
        else:
            show_window(engine)
        error = engine.view().error
    except KeyboardInterrupt:
        error = ""
    finally:
        still_running = engine.stop()
        cv2.destroyAllWindows()
        log.close()
    print_stats(engine.stats())
    if still_running:
        print(f"These threads did not stop in time: {', '.join(still_running)}")
    if error:
        print(f"Stopped: {error}")
    return 1 if error or still_running else 0


if __name__ == "__main__":
    sys.exit(main())
