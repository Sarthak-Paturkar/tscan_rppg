"""Compare independent TS-CAN measurements from synchronized 20, 30, and 60 s intervals.

Example:
    python scripts/compare_window_durations.py \
        --recording input_videos/subject1/vid.avi input_videos/subject1/ground_truth.txt \
        --recording input_videos/subject2/vid.avi input_videos/subject2/ground_truth.txt

Only a JSON summary is written; source videos and reference signals are not copied.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from rppg.eval.postprocess import fft_hr, to_pulse  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, find_folds  # noqa: E402
from rppg.inference.preprocess import (GAP_S, FaceVideo, measured_fps, preprocess_video, split_at_gaps,
                                       to_model_input)  # noqa: E402

DURATIONS = (20, 30, 60)
MEASUREMENT_S = 60.0


def read_reference(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read UBFC ground_truth.txt: pulse waveform, frame times; the stored HR row is not used."""
    values = np.loadtxt(path)
    if values.ndim != 2 or values.shape[0] != 3:
        raise ValueError(f"{path} must contain the three UBFC rows: pulse, HR, and timestamps")
    wave, _, times = values
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"{path} has invalid or non-increasing timestamps")
    return np.asarray(wave, dtype=float), np.asarray(times, dtype=float)


def slice_face_video(video: FaceVideo, start_s: float, end_s: float) -> tuple[FaceVideo | None, str]:
    """Create one independent input from already detected/cropped frames of the same recording."""
    indices = np.flatnonzero((video.times >= start_s) & (video.times < end_s))
    if len(indices) < 2:
        return None, "insufficient face frames"
    times = video.times[indices]
    step = float(np.median(np.diff(times)))
    tolerance = max(2 * step, GAP_S)
    if times[0] - start_s > tolerance or end_s - times[-1] > tolerance:
        return None, "missing frames at a measurement boundary"
    if np.any(np.diff(times) > GAP_S):
        return None, "camera timestamp gap"
    if times[-1] - times[0] < 12.0:
        return None, "less than 12 seconds of continuous face data"
    crops = video.crops[indices]
    segment = split_at_gaps(times)
    sliced = FaceVideo(to_model_input(crops, segment), crops, times, segment, video.usable[indices],
                       measured_fps(times), video.face_found, float(times[-1] - times[0]),
                       video.frame_size, video.resampled)
    return sliced, ""


def reference_hr(wave: np.ndarray, times: np.ndarray, start_s: float, end_s: float) -> float:
    mask = (times >= start_s) & (times < end_s)
    selected_times, selected_wave = times[mask], wave[mask]
    if len(selected_times) < 3:
        raise ValueError(f"reference has too few samples in {start_s:.2f}-{end_s:.2f} seconds")
    fs = (len(selected_times) - 1) / (selected_times[-1] - selected_times[0])
    return fft_hr(to_pulse(selected_wave, fs, is_diff=False), fs, nfft=8192)


def duration_metrics(rows: list[dict], accepted_only: bool = False) -> dict:
    population = [row for row in rows if row["accepted"]] if accepted_only else rows
    evaluated = [row for row in population if row["prediction_hr"] is not None]
    errors = np.asarray([row["prediction_hr"] - row["reference_hr"] for row in evaluated], dtype=float)
    reference = np.asarray([row["reference_hr"] for row in evaluated], dtype=float)
    predicted = np.asarray([row["prediction_hr"] for row in evaluated], dtype=float)
    correlation = None
    if len(evaluated) > 2 and np.std(reference) > 0 and np.std(predicted) > 0:
        correlation = float(np.corrcoef(predicted, reference)[0, 1])
    hits = sum(row["prediction_hr"] is not None
               and abs(row["prediction_hr"] - row["reference_hr"]) <= 5 for row in population)
    stability = [row["within_window_hr_std_bpm"] for row in population
                 if row["within_window_hr_std_bpm"] is not None]
    times = [row["processing_s"] for row in population]
    return {
        "segments": len(population),
        "predictions": len(evaluated),
        "accepted": sum(row["accepted"] for row in population),
        "coverage_percent": (100.0 * sum(row["prediction_hr"] is not None for row in population)
                             / len(population) if population else 0.0),
        "accepted_percent": 100.0 * sum(row["accepted"] for row in population) / len(population)
        if population else 0.0,
        "mae_bpm": float(np.mean(np.abs(errors))) if len(errors) else None,
        "rmse_bpm": float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None,
        "pearson": correlation,
        "within_5_bpm_percent": 100.0 * hits / len(population) if population else 0.0,
        "within_window_hr_std_mean_bpm": float(np.mean(stability)) if stability else None,
        "mean_processing_s": float(np.mean(times)) if times else None,
        "total_processing_s": float(np.sum(times)) if times else 0.0,
        "accepted_only": duration_metrics(rows, accepted_only=True) if not accepted_only else None,
    }


def compare_recording(video_path: Path, reference_path: Path, start_s: float, predictor: HeartRatePredictor) -> tuple[float, list[dict]]:
    wave, reference_times = read_reference(reference_path)
    started = time.perf_counter()
    video = preprocess_video(video_path, times=reference_times)
    preprocessing_s = time.perf_counter() - started
    recording_start = max(start_s, float(video.times[0]))
    recording_end = recording_start + MEASUREMENT_S
    if video.times[-1] < recording_end - max(2 / max(video.fps, 1), GAP_S):
        raise ValueError(f"{video_path} does not contain a complete 60-second interval from {recording_start:.2f} s")

    rows = []
    for duration in DURATIONS:
        for index in range(int(MEASUREMENT_S / duration)):
            left = recording_start + index * duration
            right = left + duration
            started = time.perf_counter()
            sliced, issue = slice_face_video(video, left, right)
            result = predictor.predict_faces(sliced) if sliced is not None else None
            processing_s = time.perf_counter() - started
            hr = None if result is None else result.hr
            quality = (float(np.median([w.quality_db for w in result.windows]))
                       if result is not None and result.windows else None)
            stability = (float(np.std([w.hr for w in result.windows]))
                         if result is not None and result.windows else None)
            rows.append({
                "video": video_path.name,
                "duration_s": duration,
                "segment": index + 1,
                "start_s": left,
                "end_s": right,
                "prediction_hr": hr,
                "reference_hr": reference_hr(wave, reference_times, left, right),
                "confidence": "none" if result is None else result.confidence,
                "accepted": bool(result is not None and result.hr is not None
                                 and result.confidence == "good" and not result.warnings),
                "quality_db": quality,
                "fold_hr": {} if result is None else result.fold_hr,
                "fold_agreement": None if result is None else result.fold_agreement,
                "fold_count": 0 if result is None else result.fold_count,
                "within_window_hr_std_bpm": stability,
                "processing_s": processing_s,
                "reason": issue if result is None else result.reason,
            })
    return preprocessing_s, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", nargs=2, action="append", required=True, metavar=("VIDEO", "GROUND_TRUTH"),
                        help="video and synchronized three-row UBFC ground_truth.txt; repeat for more recordings")
    parser.add_argument("--start-s", type=float, default=0.0, help="start offset in the synchronized timestamps")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "window_duration_comparison.json")
    args = parser.parse_args()
    if args.start_s < 0:
        parser.error("--start-s must be non-negative")
    folds, notes = find_folds(args.checkpoints)
    for note in notes:
        print(note)
    if len(folds) != 5:
        parser.error(f"expected all five trained TS-CAN folds; found {len(folds)}")
    predictor = HeartRatePredictor(folds)

    all_rows, preprocessing_times = [], []
    for video_text, reference_text in args.recording:
        video_path, reference_path = Path(video_text), Path(reference_text)
        if not video_path.is_file() or not reference_path.is_file():
            parser.error(f"recording or reference file does not exist: {video_path}, {reference_path}")
        preprocessing_s, rows = compare_recording(video_path, reference_path, args.start_s, predictor)
        preprocessing_times.append(preprocessing_s)
        all_rows.extend(rows)

    summary = {
        "durations_s": {
            str(duration): duration_metrics([row for row in all_rows if row["duration_s"] == duration])
            for duration in DURATIONS
        },
        "common_preprocessing_s": preprocessing_times,
        "recordings": [str(video) for video, _ in args.recording],
        "models": [fold.name for fold in folds],
        "rows": all_rows,
        "notes": [
            "Intervals use the same 60 seconds of cropped frames for each duration.",
            "MAE/RMSE/Pearson use every numeric result; within-5 percentage counts missing HR as a miss.",
            "Accepted-only metrics and coverage are reported separately to expose quality-based omissions.",
            "Pearson is null when fewer than three valid results are available or either series is constant.",
            "Window HR standard deviation is descriptive; overlapping 12-second post-processing windows are correlated.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    for duration, metrics in summary["durations_s"].items():
        print(f"{duration:>2} s: n={metrics['predictions']}/{metrics['segments']} "
              f"MAE={metrics['mae_bpm']} RMSE={metrics['rmse_bpm']} Pearson={metrics['pearson']} "
              f"within5={metrics['within_5_bpm_percent']:.1f}% "
              f"mean time={metrics['mean_processing_s']}")
    print(f"Saved comparison: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
