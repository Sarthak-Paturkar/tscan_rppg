"""Live heart rate from the webcam, with the trained TS-CAN folds.

    python scripts/live_webcam.py                                   live, built-in camera
    python scripts/live_webcam.py --measure 60                      one continuous 60 s measurement
    python scripts/live_webcam.py --measure 60 --compare-gamma      same 60 s capture, gamma A/B
    python scripts/live_webcam.py --camera 1 --log                  another camera, readings saved as CSV
    python scripts/live_webcam.py --replay input_videos/my.mp4      a recorded video through the same live code

Close with Q, Esc or the window's X. No picture or video is ever saved.
Research software, not a medical device.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rppg.inference.postprocess import AGREE_BPM  # noqa: E402
from rppg.inference.live import (GAMMA_DEFAULT, MIN_MEASURE_S, MIN_RELIABLE_FOLDS, MIN_UNBROKEN_S, WAVE_S,
                                 CameraSource, GammaComparison, LiveEngine, LowLightConfig, Reading, ReplaySource,
                                 Stats, View,
                                 gamma_comparison_conclusion, gamma_comparison_differences)  # noqa: E402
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

LOG_COLUMNS = ["time", "kind", "predicted_hr_bpm", "validated_hr_bpm", "quality_status", "prediction_status",
               "confidence", "quality_db", "fps", "clear_signal_windows", "signal_windows", "valid_segments",
               "reliable_fold_count", "included_folds_json", "excluded_folds_json", "seconds_used",
               "calculation_s", "reason", "screen_warnings", "model_warnings", "fold_predictions_json",
               "original_face_roi_brightness", "lighting_mode", "detector_enhancement_applied",
               "enhancement_gamma", "clahe_clip_limit", "clahe_tile_grid_size_json", "detector_mode"]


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
    if view.lighting_status is not None:
        status = view.lighting_status
        label = status.mode
        brightness = ("--" if status.face_roi_brightness is None
                      else f"{status.face_roi_brightness:.1f}")
        lines = [label, f"Original face ROI mean: {brightness}"]
        if status.mode == "LOW LIGHT ENHANCEMENT":
            gamma = "--" if status.gamma is None else f"{status.gamma:g}"
            clip = "--" if status.clahe_clip_limit is None else f"{status.clahe_clip_limit:g}"
            lines.append(f"Gamma {gamma} | CLAHE {clip} {status.clahe_tile_grid_size}")
        cv2.rectangle(small, (5, 5), (min(size[0] - 5, 245), 12 + 20 * len(lines)), BACK, -1)
        for i, line in enumerate(lines):
            put(small, line, 10, 22 + 20 * i, 0.38, AMBER if i == 0 and status.mode != "NORMAL LIGHT" else TEXT)
    x0, y0 = (PICTURE[0] - size[0]) // 2, (PICTURE[1] - size[1]) // 2
    canvas[y0:y0 + size[1], x0:x0 + size[0]] = small


def fit_text(text: str, width: int, size: float) -> str:
    ellipsis = "..."
    if cv2.getTextSize(text, FONT, size, 1)[0][0] <= width:
        return text
    while text and cv2.getTextSize(text + ellipsis, FONT, size, 1)[0][0] > width:
        text = text[:-1]
    return text + ellipsis if text else ""


def draw_final_measurement(canvas: np.ndarray, view: View, x: int, width: int) -> None:
    if view.comparison is not None:
        draw_gamma_comparison(canvas, view, x, width, view.comparison)
        return
    measurement = view.measurement
    colour = (GREEN if measurement is not None and measurement.reliable and measurement.prediction_status == "complete"
              else AMBER if measurement is not None and measurement.predicted_hr is not None else GREY)
    put(canvas, "FINAL HEART-RATE RESULT", x, 32, 0.55, DIM)
    put(canvas, "Predicted HR (median of reliable folds)", x, 58, 0.42, DIM)
    predicted_hr = None if measurement is None else measurement.predicted_hr
    number = "--" if predicted_hr is None else f"{predicted_hr:.1f}"
    put(canvas, number, x, 108, 2.0, colour, 5)
    put(canvas, "BPM", x + cv2.getTextSize(number, FONT, 2.0, 5)[0][0] + 12, 108, 0.65, DIM)
    quality_status = "Low Confidence / Not Validated" if measurement is None else measurement.quality_status
    put(canvas, fit_text(f"Quality: {quality_status}", width, 0.4), x, 134, 0.4, colour)
    validated_hr = None if measurement is None else measurement.validated_hr
    if measurement is None or measurement.prediction_status == "unavailable":
        validated_text = "-- (no complete prediction)"
    elif measurement.prediction_status == "insufficient_reliable_folds":
        validated_text = f"-- (need at least {MIN_RELIABLE_FOLDS} reliable folds)"
    elif measurement.prediction_status != "complete":
        validated_text = "-- (fold predictions incomplete)"
    elif validated_hr is None:
        validated_text = "-- (quality checks failed)"
    else:
        validated_text = f"{validated_hr:.1f} BPM"
    put(canvas, fit_text(f"Validated HR: {validated_text}", width, 0.38), x, 158, 0.38, DIM)
    quality = "--" if measurement is None or measurement.quality_db is None else f"{measurement.quality_db:.1f} dB"
    segments = 0 if measurement is None else measurement.valid_segments
    put(canvas, fit_text(f"Signal quality: {quality} | Valid segments: {segments}", width, 0.38), x, 181, 0.38, DIM)

    folds = {} if measurement is None else measurement.fold_hr
    included = set() if measurement is None else set(measurement.included_folds)
    excluded = {} if measurement is None else measurement.excluded_folds
    reliable_count = 0 if measurement is None else measurement.reliable_fold_count
    put(canvas, f"Reliable folds: {reliable_count}/5", x, 210, 0.43, DIM)
    names = list(dict.fromkeys([f"tscan_fold{i}" for i in range(5)] + list(folds) + list(excluded)))
    for i, name in enumerate(names):
        hr = folds.get(name)
        if name not in folds:
            value_text = "no prediction"
        else:
            try:
                value = float(hr)
            except (TypeError, ValueError, OverflowError):
                value_text = "invalid HR"
            else:
                value_text = f"{value:.1f} bpm" if np.isfinite(value) and value > 0 else "invalid HR"
        if name in included:
            status_text = "INCLUDED"
        else:
            reason = excluded.get(name, "not reliable")
            if reason.startswith("outside existing"):
                reason = f"outside ±{AGREE_BPM:g} BPM of center"
            elif reason == "missing HR prediction":
                reason = "missing prediction"
            elif reason in ("prediction is not numeric", "prediction is not finite and positive"):
                reason = "invalid HR"
            elif reason == "no valid per-fold agreement diagnostic is available":
                reason = "no agreement metric"
            status_text = f"EXCLUDED: {reason}"
        put(canvas, fit_text(f"{name}: {value_text} | {status_text}", width, 0.31),
            x, 230 + i * 17, 0.31, TEXT)

    if measurement is not None:
        if (measurement.fold_mean_hr is not None and measurement.fold_median_hr is not None
                and measurement.fold_std_hr is not None):
            summary = (f"Reliable-fold mean {measurement.fold_mean_hr:.1f} | "
                       f"median {measurement.fold_median_hr:.1f} | SD {measurement.fold_std_hr:.1f} bpm")
            put(canvas, fit_text(summary, width, 0.36), x, 320, 0.36, DIM)
        agreement = ("--" if measurement.fold_agreement is None or measurement.fold_agreement_center is None else
                     f"{measurement.fold_agreement}/{measurement.fold_count} within ±{AGREE_BPM:g} BPM of "
                     f"{measurement.fold_agreement_center:.1f} BPM")
        put(canvas, fit_text(f"Fold agreement: {agreement}", width, 0.38), x, 340, 0.38, DIM)
        face_detected = "--" if measurement.face_detected_pct is None else f"{measurement.face_detected_pct:.1f}%"
        put(canvas, fit_text(f"Camera {view.fps:.1f} fps | Face detected {face_detected}",
                             width, 0.36), x, 360, 0.36, DIM)
        mean_luma = "--" if measurement.mean_luma is None else f"{measurement.mean_luma:.1f}"
        luma_variation = "--" if measurement.luma_variation is None else f"{measurement.luma_variation:.2f}"
        put(canvas, fit_text(f"Mean luma {mean_luma} | variation {luma_variation}",
                             width, 0.36), x, 380, 0.36, DIM)
        edge_crop = "--" if measurement.edge_crop_pct is None else f"{measurement.edge_crop_pct:.1f}%"
        max_movement = "--" if measurement.max_face_movement is None else f"{measurement.max_face_movement:.3f}"
        put(canvas, fit_text(f"Edge crop {edge_crop} | max movement {max_movement}",
                             width, 0.36), x, 400, 0.36, DIM)
        if measurement.reason:
            put(canvas, fit_text(measurement.reason, width, 0.34), x, 429, 0.34, AMBER)
    duration = view.capture_duration or view.capture_elapsed
    put(canvas, f"Measurement: {duration:.0f} s", x, PICTURE[1] - 22, 0.43, DIM)


def draw_gamma_comparison(canvas: np.ndarray, view: View, x: int, width: int,
                          comparison: GammaComparison) -> None:
    off, on = comparison.gamma_off, comparison.gamma_on
    a, b = off.measurement, on.measurement
    put(canvas, "LIVE GAMMA A/B COMPARISON", x, 27, 0.48, DIM)
    put(canvas, "A: Gamma OFF (1.0)       B: Gamma ON (1.0)", x, 49, 0.30, DIM)

    def metric(label: str, left: str, right: str, y: int) -> None:
        put(canvas, fit_text(f"{label}: A {left} | B {right}", width, 0.30), x, y, 0.30, TEXT)

    def value(measurement, attr: str, suffix: str = "") -> str:
        result = None if measurement is None else getattr(measurement, attr)
        return "--" if result is None else f"{result:.1f}{suffix}"

    def count(reading: Reading) -> str:
        return f"{reading.clear}/{len(reading.result.windows)}"

    def validated_value(measurement) -> str:
        if measurement is None or measurement.validated_hr is None:
            return "NOT VALIDATED"
        return f"{measurement.validated_hr:.1f} BPM"

    def agreement(measurement) -> str:
        if measurement is None or measurement.fold_agreement is None:
            return "--"
        return f"{measurement.fold_agreement}/{measurement.fold_count}"

    def state(measurement) -> str:
        return "RELIABLE" if measurement is not None and measurement.validated_hr is not None else (
            "LOW CONFIDENCE / NOT VALIDATED")

    metric("Predicted HR", value(a, "predicted_hr", " BPM"), value(b, "predicted_hr", " BPM"), 70)
    metric("Validated HR", validated_value(a), validated_value(b), 88)
    metric("Status", state(a), state(b), 106)
    metric("Signal quality", value(a, "quality_db", " dB"), value(b, "quality_db", " dB"), 124)
    metric("Clear windows", count(off), count(on), 142)
    metric("Reliable folds", "--" if a is None else f"{a.reliable_fold_count}/5",
           "--" if b is None else f"{b.reliable_fold_count}/5", 160)
    metric("Fold agreement", agreement(a), agreement(b), 178)
    metric("Mean ROI brightness", value(a, "mean_luma"), value(b, "mean_luma"), 196)

    put(canvas, "Individual fold predictions (INCLUDED / EXCLUDED)", x, 219, 0.27, DIM)
    for i in range(5):
        name = f"tscan_fold{i}"

        def fold_text(measurement) -> str:
            if measurement is None or name not in measurement.fold_hr:
                return "-- EXCLUDED"
            try:
                hr = float(measurement.fold_hr[name])
            except (TypeError, ValueError, OverflowError):
                return "-- EXCLUDED"
            if not np.isfinite(hr) or hr <= 0:
                return "-- EXCLUDED"
            status = "INCLUDED" if name in measurement.included_folds else "EXCLUDED"
            return f"{hr:.1f} {status}"

        put(canvas, fit_text(f"Fold {i}: A {fold_text(a)} | B {fold_text(b)}", width, 0.27),
            x, 236 + i * 16, 0.27, TEXT)

    delta = gamma_comparison_differences(comparison)

    def difference(key: str, suffix: str = "") -> str:
        result = delta[key]
        return "--" if result is None else f"{result:+.1f}{suffix}"

    put(canvas, "Difference (Gamma ON - Gamma OFF)", x, 322, 0.28, DIM)
    put(canvas, fit_text(f"Predicted HR: {difference('predicted_hr_bpm', ' BPM')}", width, 0.27),
        x, 339, 0.27, TEXT)
    put(canvas, fit_text(f"Validated HR: {difference('validated_hr_bpm', ' BPM')}", width, 0.27),
        x, 356, 0.27, TEXT)
    put(canvas, fit_text(f"Signal quality: {difference('quality_db', ' dB')}", width, 0.27),
        x, 373, 0.27, TEXT)
    put(canvas, fit_text(f"Clear windows: {difference('clear_windows')}", width, 0.27),
        x, 390, 0.27, TEXT)
    put(canvas, fit_text(f"Fold agreement: {difference('fold_agreement')}", width, 0.27),
        x, 407, 0.27, TEXT)
    put(canvas, fit_text(gamma_comparison_conclusion(comparison), width, 0.26), x, 428, 0.26, AMBER)
    for index, (label, measurement) in enumerate((("A", a), ("B", b))):
        reason = "--" if measurement is None or not measurement.reason else measurement.reason
        put(canvas, fit_text(f"{label} reason: {reason}", width, 0.23), x, 447 + 15 * index, 0.23, DIM)
    duration = view.capture_duration or view.capture_elapsed
    put(canvas, f"Measurement: {duration:.0f} s", x, PICTURE[1] - 5, 0.34, DIM)


def draw_panel(canvas: np.ndarray, view: View) -> None:
    """HR, state, messages and numbers, right of the picture."""
    x, width = PICTURE[0] + MARGIN, PANEL_W - 2 * MARGIN
    colour = RED if view.error else COLOURS[view.level]
    if view.is_final and view.capture_duration is not None:
        draw_final_measurement(canvas, view, x, width)
        return
    label = "FINAL AGGREGATED HR" if view.is_final and view.capture_duration else (
        "FIXED MEASUREMENT" if view.capture_duration else "FINAL RESULT" if view.is_final else "HEART RATE")
    put(canvas, label, x, 40, 0.55, DIM)
    number = "--" if view.hr is None else f"{view.hr:.0f}"
    put(canvas, number, x, 128, 3.0, colour, 6)
    put(canvas, "bpm", x + cv2.getTextSize(number, FONT, 3.0, 6)[0][0] + 14, 128, 0.9, DIM)
    y = put_wrapped(canvas, view.headline, x, 170, width, 0.65, colour if view.level != "none" or view.error else TEXT, 2)
    if view.capture_duration is not None and not view.error:
        elapsed = min(view.capture_elapsed, view.capture_duration)
        put(canvas, f"Elapsed {elapsed:.1f}/{view.capture_duration:.0f} s", x, y + 24, 0.5, DIM)
        remaining = max(0.0, view.capture_duration - elapsed)
        put(canvas, f"Remaining {remaining:.0f} s", x, y + 44, 0.5, DIM)
        bar_y = y + 54
        cv2.rectangle(canvas, (x, bar_y), (x + width, bar_y + 8), LINE, -1)
        cv2.rectangle(canvas, (x, bar_y), (x + int(width * elapsed / view.capture_duration), bar_y + 8), GREEN, -1)
        y = bar_y + 26
    elif view.countdown is not None and not view.error:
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

    def __call__(self, reading: Reading, label: str | None = None) -> None:
        r = reading.result
        measurement = reading.measurement
        lighting = reading.lighting_status
        quality = measurement.quality_db if measurement is not None else reading.quality_db
        predicted_hr = measurement.predicted_hr if measurement is not None else r.hr
        validated_hr = measurement.validated_hr if measurement is not None else None
        predicted_text = ("--" if predicted_hr is None else
                          f"{predicted_hr:.1f} BPM (median of reliable folds)" if measurement else
                          f"{predicted_hr:.1f} BPM")
        validated_text = "--" if validated_hr is None else f"{validated_hr:.1f} BPM"
        kind = "final" if reading.final else "live"
        if label:
            kind = f"{kind} {label}"
        if measurement is not None:
            print(f"{datetime.now():%H:%M:%S}  {kind:5}  Predicted HR {predicted_text} | "
                  f"Validated HR {validated_text} | Quality: {measurement.quality_status}  "
                  f"({r.confidence})  ", end="")
        else:
            print(f"{datetime.now():%H:%M:%S}  {kind:5}  HR {predicted_text:>9}  {r.confidence:4}  ", end="")
        print(f"{reading.clear} of {len(r.windows)} signal windows clear, {reading.seconds:.0f} s of data, "
              f"calculated in {reading.calc_s:.1f} s  {r.reason}  {' '.join(reading.warnings)}".rstrip(), flush=True)
        if lighting is not None:
            brightness = ("--" if lighting.face_roi_brightness is None
                          else f"{lighting.face_roi_brightness:.1f}")
            details = ""
            if lighting.mode == "LOW LIGHT ENHANCEMENT":
                gamma = "--" if lighting.gamma is None else f"{lighting.gamma:g}"
                clip = "--" if lighting.clahe_clip_limit is None else f"{lighting.clahe_clip_limit:g}"
                details = (f" | Gamma {gamma}, CLAHE clip {clip}, "
                           f"tiles {lighting.clahe_tile_grid_size}")
            print(f"    Original face ROI mean {brightness}; mode {lighting.mode}; detector enhancement "
                  f"{'applied' if lighting.detector_enhancement_applied else 'not applied'}{details}", flush=True)
        if self._writer:
            measurement_details = None if measurement is None else dict(
                predicted_hr=measurement.predicted_hr, validated_hr=measurement.validated_hr,
                prediction_status=measurement.prediction_status, fold_valid_count=measurement.fold_valid_count,
                reliable_fold_count=measurement.reliable_fold_count,
                included_folds=measurement.included_folds, excluded_folds=measurement.excluded_folds,
                confidence=measurement.confidence, quality_db=measurement.quality_db,
                quality_status=measurement.quality_status,
                reliable=measurement.reliable, status=measurement.status, reason=measurement.reason,
                fold_hr=measurement.fold_hr, fold_mean_hr=measurement.fold_mean_hr,
                fold_median_hr=measurement.fold_median_hr, fold_std_hr=measurement.fold_std_hr,
                fold_agreement=measurement.fold_agreement, fold_count=measurement.fold_count,
                fold_agreement_center=measurement.fold_agreement_center,
                fold_agreement_hr=r.fold_agreement_hr,
                valid_segments=measurement.valid_segments, camera_fps=measurement.camera_fps,
                face_detected_pct=measurement.face_detected_pct,
                detection_tested_pct=measurement.detection_tested_pct, mean_luma=measurement.mean_luma,
                luma_variation=measurement.luma_variation, edge_crop_pct=measurement.edge_crop_pct,
                max_face_movement=measurement.max_face_movement,
            )
            self._writer.writerow([datetime.now().isoformat(timespec="milliseconds"), kind,
                                   "" if predicted_hr is None else f"{predicted_hr:.1f}",
                                   "" if validated_hr is None else f"{validated_hr:.1f}",
                                   "" if measurement is None else measurement.quality_status,
                                   "" if measurement is None else measurement.prediction_status, r.confidence,
                                   "" if quality is None else f"{quality:.2f}", f"{reading.fps:.2f}", reading.clear,
                                   len(r.windows), measurement.valid_segments if measurement else "",
                                   measurement.reliable_fold_count if measurement else "",
                                   json.dumps(measurement.included_folds, separators=(",", ":"))
                                   if measurement else "",
                                   json.dumps(measurement.excluded_folds, separators=(",", ":"))
                                   if measurement else "",
                                   f"{reading.seconds:.1f}", f"{reading.calc_s:.2f}", r.reason,
                                   "; ".join(reading.warnings), "; ".join(r.warnings),
                                   json.dumps(measurement_details, separators=(",", ":")),
                                   "" if lighting is None or lighting.face_roi_brightness is None
                                   else f"{lighting.face_roi_brightness:.2f}",
                                   "" if lighting is None else lighting.mode,
                                   "" if lighting is None else str(lighting.detector_enhancement_applied).lower(),
                                   "" if lighting is None or lighting.gamma is None else f"{lighting.gamma:g}",
                                   "" if lighting is None or lighting.clahe_clip_limit is None
                                   else f"{lighting.clahe_clip_limit:g}",
                                   "" if lighting is None or lighting.clahe_tile_grid_size is None
                                   else json.dumps(lighting.clahe_tile_grid_size, separators=(",", ":")),
                                   "" if lighting is None else lighting.detector_mode])
            self._file.flush()
        if measurement is not None:
            included = set(measurement.included_folds)
            fold_values = []
            names = list(dict.fromkeys(
                [f"tscan_fold{i}" for i in range(5)]
                + list(measurement.fold_hr) + list(measurement.excluded_folds)))
            for name in names:
                if name not in measurement.fold_hr:
                    value_text = "no prediction"
                else:
                    try:
                        numeric = float(measurement.fold_hr[name])
                    except (TypeError, ValueError, OverflowError):
                        value_text = "invalid"
                    else:
                        value_text = (f"{numeric:.1f}" if np.isfinite(numeric) and numeric > 0
                                      else f"{numeric!s} invalid")
                state = "reliable" if name in included else (
                    "excluded: " + measurement.excluded_folds.get(name, "not reliable"))
                fold_values.append(f"{name} {value_text} ({state})")
            quality_text = "--" if measurement.quality_db is None else f"{measurement.quality_db:.1f} dB"
            print(f"    Measurement: {measurement.quality_status} ({measurement.prediction_status} fold predictions), "
                  f"signal quality {quality_text}, "
                  f"{measurement.valid_segments} valid internal segments", flush=True)
            if fold_values:
                values = ", ".join(fold_values)
                mean = "--" if measurement.fold_mean_hr is None else f"{measurement.fold_mean_hr:.1f}"
                median = "--" if measurement.fold_median_hr is None else f"{measurement.fold_median_hr:.1f}"
                std = "--" if measurement.fold_std_hr is None else f"{measurement.fold_std_hr:.1f}"
                agreement = ("--" if measurement.fold_agreement is None
                             or measurement.fold_agreement_center is None else
                             f"{measurement.fold_agreement}/{measurement.fold_count} reliable around "
                             f"{measurement.fold_agreement_center:.1f} bpm")
                print(f"    Folds ({measurement.reliable_fold_count}/5 reliable): {values}; "
                      f"reliable-fold mean {mean}, median {median}, SD {std}; "
                      f"agreement {agreement}", flush=True)
            if measurement.camera_fps is not None:
                face_detected = ("--" if measurement.face_detected_pct is None
                                 else f"{measurement.face_detected_pct:.1f}%")
                tested = ("--" if measurement.detection_tested_pct is None
                          else f"{measurement.detection_tested_pct:.1f}%")
                print(f"    Capture: {measurement.camera_fps:.1f} fps; face detection "
                      f"{face_detected} of {tested} tested frames; mean luma "
                      f"{measurement.mean_luma:.1f} (variation {measurement.luma_variation:.2f}); "
                      f"edge crop {measurement.edge_crop_pct:.1f}%; max movement "
                      f"{measurement.max_face_movement:.3f} face widths", flush=True)

    def close(self) -> None:
        if self._file:
            self._file.close()


def print_stats(stats: Stats) -> None:
    calc = f"{np.median(stats.calc_s):.1f} s (longest {max(stats.calc_s):.1f} s)" if stats.calc_s else "none finished"
    print(f"Camera:            {stats.camera_fps:.1f} fps, {stats.frames} frames read, {stats.crops} cropped")
    print(f"Frames waiting:    {stats.mean_waiting:.1f} on average, {stats.max_waiting} at most")
    print(f"Detection skipped: {100 * stats.skipped_share:.1f}% of the cropped frames")
    print(f"HR calculation:    {calc}")


def print_gamma_comparison(comparison: GammaComparison) -> None:
    print("\nLive gamma comparison (same capture)")
    for label, reading in (("Gamma OFF (1.0)", comparison.gamma_off), ("Gamma ON (1.0)", comparison.gamma_on)):
        measurement = reading.measurement
        if measurement is None:
            print(f"{label}: no measurement diagnostics")
            continue
        predicted = "--" if measurement.predicted_hr is None else f"{measurement.predicted_hr:.1f} BPM"
        validated = "-- NOT VALIDATED" if measurement.validated_hr is None else f"{measurement.validated_hr:.1f} BPM"
        quality = "--" if measurement.quality_db is None else f"{measurement.quality_db:.1f} dB"
        luma = "--" if measurement.mean_luma is None else f"{measurement.mean_luma:.1f}"
        print(f"{label}: Predicted HR {predicted}; Validated HR {validated}; "
              f"{measurement.quality_status}; quality {quality}; clear windows "
              f"{reading.clear}/{len(reading.result.windows)}; reliable folds "
              f"{measurement.reliable_fold_count}/5; mean ROI brightness {luma}")
        folds = []
        for i in range(5):
            name = f"tscan_fold{i}"
            value = measurement.fold_hr.get(name)
            status = "INCLUDED" if name in measurement.included_folds else "EXCLUDED"
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError):
                numeric = None
            value_text = "--" if numeric is None or not np.isfinite(numeric) else f"{numeric:.1f}"
            folds.append(f"{name} {value_text} {status}")
        print("  " + " | ".join(folds))
    delta = gamma_comparison_differences(comparison)
    print("Differences (Gamma ON - Gamma OFF): " + ", ".join(
        f"{name}={'--' if value is None else f'{value:+.1f}'}"
        for name, value in delta.items()))
    print("Conclusion: " + gamma_comparison_conclusion(comparison))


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
    if not MIN_MEASURE_S <= value <= 300:
        raise argparse.ArgumentTypeError(f"must be between {MIN_MEASURE_S:.0f} and 300 seconds")
    if not np.isclose(value % MIN_MEASURE_S, 0.0):
        raise argparse.ArgumentTypeError(f"must be a multiple of {MIN_MEASURE_S:.0f} seconds")
    return value


def gamma_value(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero") from exc
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    low_light_defaults = LowLightConfig()
    ap.add_argument("--camera", type=int, default=0, help="0 is usually the built-in camera")
    ap.add_argument("--replay", type=Path, help="a recorded video instead of the camera")
    ap.add_argument("--detector-mode", choices=("OFF", "ON", "AUTO"),
                    help="detector enhancement mode (default: AUTO for camera, OFF for replay)")
    ap.add_argument("--gamma", type=gamma_value, default=GAMMA_DEFAULT, metavar="GAMMA",
                    help=f"RGB ROI gamma for normal mode (default: {GAMMA_DEFAULT}; 1.0 disables it; "
                         "fixed to 1.0 and 1.0 by --compare-gamma)")
    ap.add_argument("--low-light-enter", type=float, default=low_light_defaults.enter_threshold,
                    metavar="MEAN", help="enter low-light mode at or below this original RGB ROI mean (0-255)")
    ap.add_argument("--low-light-exit", type=float, default=low_light_defaults.exit_threshold,
                    metavar="MEAN", help="leave low-light mode at or above this original RGB ROI mean (0-255)")
    ap.add_argument("--low-light-history", type=int, default=low_light_defaults.history_frames,
                    metavar="FRAMES", help="valid face-ROI samples required for the rolling brightness average")
    ap.add_argument("--low-light-gamma", type=gamma_value, default=low_light_defaults.gamma,
                    metavar="GAMMA", help="fixed gamma used only on the low-light detector image")
    ap.add_argument("--low-light-clahe-clip", type=float, default=low_light_defaults.clahe_clip_limit,
                    metavar="LIMIT", help="CLAHE clipLimit for the low-light detector image")
    ap.add_argument("--low-light-clahe-tiles", type=int, nargs=2,
                    default=low_light_defaults.clahe_tile_grid_size, metavar=("WIDTH", "HEIGHT"),
                    help="CLAHE tileGridSize for the low-light detector image")
    ap.add_argument("--measure", type=measure_seconds, metavar="SECONDS",
                    help="one continuous fixed capture; 60 measures once over 60 seconds")
    ap.add_argument("--compare-gamma", action="store_true",
                    help="compare gamma 1.0 and 1.0 on the same 60-second capture (requires --measure 60)")
    ap.add_argument("--log", action="store_true", help="save the readings in results/live/ (numbers only)")
    ap.add_argument("--no-window", action="store_true", help="with --replay: print the readings and stop at the end")
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    args = ap.parse_args()
    if args.no_window and not args.replay:
        ap.error("--no-window needs --replay")
    if args.compare_gamma and args.measure != 60:
        ap.error("--compare-gamma requires --measure 60")
    if args.replay and not args.replay.exists():
        ap.error(f"file not found: {args.replay}")
    detector_mode = args.detector_mode or ("OFF" if args.replay else "AUTO")
    try:
        low_light_config = LowLightConfig(
            enter_threshold=args.low_light_enter,
            exit_threshold=args.low_light_exit,
            history_frames=args.low_light_history,
            gamma=args.low_light_gamma,
            clahe_clip_limit=args.low_light_clahe_clip,
            clahe_tile_grid_size=(args.low_light_clahe_tiles[0], args.low_light_clahe_tiles[1]),
        )
    except (ValueError, IndexError) as exc:
        ap.error(str(exc))

    folds, notes = find_folds(args.checkpoints)
    for note in notes:
        print(note)
    if not folds:
        print(f"No trained TS-CAN checkpoint found in {args.checkpoints}. See README_PIPELINE.md.")
        return 2
    if args.measure is not None and ({fold.number for fold in folds} != set(range(5)) or len(folds) != 5):
        print("A fixed measurement requires all five TS-CAN fold checkpoints (fold0 through fold4).")
        return 2
    gamma_text = ("Gamma comparison: OFF 1.0 vs ON 0.8" if args.compare_gamma else
                  f"Gamma correction: {args.gamma:g} (1.0 disables)")
    print(f"Models: {', '.join(f.name for f in folds)}\nDetector mode: {detector_mode}\n"
          f"{gamma_text}\n{NOTICE}")
    log = ReadingLog(ROOT / "results" / "live" if args.log else None)
    source = ReplaySource(args.replay) if args.replay else CameraSource(args.camera)
    on_reading = log
    if args.compare_gamma:
        labels = iter(("Gamma OFF (1.0)", "Gamma ON (1.0)"))

        def log_comparison_reading(reading: Reading) -> None:
            log(reading, next(labels))

        on_reading = log_comparison_reading
    engine = LiveEngine(source, HeartRatePredictor(folds), args.measure, on_reading=on_reading, gamma=args.gamma,
                        compare_gamma=args.compare_gamma, low_light_config=low_light_config,
                        detector_mode=detector_mode)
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
    comparison = engine.view().comparison
    if comparison is not None:
        print_gamma_comparison(comparison)
    print_stats(engine.stats())
    if still_running:
        print(f"These threads did not stop in time: {', '.join(still_running)}")
    if error:
        print(f"Stopped: {error}")
    return 1 if error or still_running else 0


if __name__ == "__main__":
    sys.exit(main())
