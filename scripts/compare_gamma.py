"""Compare live TS-CAN measurements with gamma correction disabled and enabled.

Example:
    python scripts/compare_gamma.py --recording input_videos/subject1/vid.avi
    python scripts/compare_gamma.py --recording input_videos/subject1/vid.avi \
        --ground-truth input_videos/subject1/ground_truth.txt

The same face crops are retained in memory and passed to both experiments. No images or video are saved.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rppg.eval.postprocess import fft_hr, to_pulse  # noqa: E402
from rppg.inference.live import (TORCH_THREADS, Crop, FaceFollower, LiveError, measure_capture)  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, find_folds  # noqa: E402
from rppg.inference.preprocess import (GAP_S, VideoError, gamma_correct_crops, read_faces)  # noqa: E402

EXPERIMENTS = (("A", 1.0), ("B", 0.8))
FOLD_NAMES = tuple(f"tscan_fold{i}" for i in range(5))
CSV_FIELDS = (
    "experiment", "gamma", "measurement_status", "prediction_status", "quality_status",
    "predicted_hr_bpm", "validated_hr_bpm", "reliable_fold_mean_hr", "reliable_fold_median_hr",
    "reliable_fold_std_hr", "fold_agreement", "fold_count", "fold_agreement_center_bpm",
    "predictor_fold_agreement", "reliable_fold_count", "clear_internal_windows", "internal_windows",
    "signal_quality_db",
    "pulse_snr_db", "roi_mean_luma_before", "roi_mean_luma_after", "rgb_mean_before_json",
    "rgb_std_before_json", "rgb_temporal_std_before_json", "rgb_mean_after_json", "rgb_std_after_json",
    "rgb_temporal_std_after_json", "fold_predictions_json", "fold_agreement_hr_json", "fold_status_json",
    "model_timeline_identical_to_gamma_1", "warnings_json", "model_warnings_json", "measurement_reason",
    "camera_fps", "seconds_used", "reference_hr_bpm", "predicted_hr_error_bpm", "mae_bpm", "rmse_bpm",
    "bias_bpm", "within_5_bpm_percent", "valid_measurement_coverage_percent",
)


def read_reference(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read UBFC ground_truth.txt: pulse waveform, HR, and synchronized timestamps."""
    values = np.loadtxt(path)
    if values.ndim != 2 or values.shape[0] != 3:
        raise ValueError(f"{path} must contain the three UBFC rows: pulse, HR, and timestamps")
    wave, _, times = values
    if (not np.isfinite(wave).all() or len(times) < 2 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError(f"{path} has a non-finite pulse or invalid/non-increasing timestamps")
    return np.asarray(wave, dtype=float), np.asarray(times, dtype=float)


def load_face_crops(path: Path, reference_times: np.ndarray | None = None) -> list[Crop]:
    """Detect and crop the recording once, retaining the live tracker's warning metadata."""
    boxes, times, _ = read_faces(path)
    if reference_times is not None:
        if len(reference_times) != len(boxes):
            raise VideoError(f"{len(reference_times)} reference times were given for {len(boxes)} video frames.")
        times = np.asarray(reference_times, dtype=float)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise LiveError(f"Could not open the video: {path}")
    follower, crops = FaceFollower(), []
    try:
        for i, (frame_boxes, frame_time) in enumerate(zip(boxes, times)):
            ok, bgr = cap.read()
            if not ok:
                raise VideoError(f"The video stopped at frame {i} of {len(boxes)} when it was read for cropping.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            new, lost = follower.add(rgb, float(frame_time), time.perf_counter(), frame_boxes)
            if lost:
                crops = []
            crops.extend(new)
        crops.extend(follower.finish())
    finally:
        cap.release()
    if not crops:
        raise VideoError("No face was found in the video.")
    return crops


def capture_duration(crops: list[Crop]) -> float:
    times = np.asarray([crop.time for crop in crops], dtype=float)
    if len(times) < 2 or not np.isfinite(times).all():
        return 1.0
    intervals = np.diff(times)
    valid = intervals[np.isfinite(intervals) & (intervals > 0)]
    if not len(valid):
        return 1.0
    return max(1.0, float(times[-1] - times[0] + np.median(valid)))


def roi_statistics(crops: np.ndarray) -> dict:
    values = crops.astype(np.float32)
    names = ("r", "g", "b")
    frame_means = values.mean(axis=(1, 2))
    luma = 0.299 * values[..., 0] + 0.587 * values[..., 1] + 0.114 * values[..., 2]
    return {
        "mean_luma": float(luma.mean()),
        "mean_rgb": {name: float(values[..., i].mean()) for i, name in enumerate(names)},
        "std_rgb": {name: float(values[..., i].std()) for i, name in enumerate(names)},
        "temporal_rgb_mean_std": {
            name: float(frame_means[:, i].std()) for i, name in enumerate(names)
        },
    }


def reference_hr(wave: np.ndarray, times: np.ndarray, crops: list[Crop]) -> tuple[float | None, str]:
    if len(crops) < 2:
        return None, "too few face crops to align the reference"
    crop_times = np.asarray([crop.time for crop in crops], dtype=float)
    if np.any(np.diff(crop_times) > GAP_S):
        return None, "recording has a timestamp gap"
    selected = (times >= crop_times[0]) & (times <= crop_times[-1])
    selected_times, selected_wave = times[selected], wave[selected]
    if len(selected_times) < 3 or selected_times[-1] <= selected_times[0]:
        return None, "reference has too few samples in the face-video interval"
    if not np.isfinite(selected_wave).all() or np.std(selected_wave) < 1e-9:
        return None, "reference pulse is non-finite or constant in the face-video interval"
    fs = (len(selected_times) - 1) / (selected_times[-1] - selected_times[0])
    value = float(fft_hr(to_pulse(selected_wave, fs, is_diff=False), fs, nfft=8192))
    if not np.isfinite(value) or value <= 0:
        return None, "reference HR could not be estimated"
    return value, ""


def fold_statuses(measurement) -> dict[str, str]:
    statuses = {}
    included = set(measurement.included_folds)
    for name in FOLD_NAMES:
        if name in included:
            statuses[name] = "reliable"
        elif name in measurement.excluded_folds:
            statuses[name] = f"rejected: {measurement.excluded_folds[name]}"
        elif name in measurement.fold_hr:
            statuses[name] = "rejected: not included by existing agreement checks"
        else:
            statuses[name] = "not evaluated"
    return statuses


def finite_fold_values(values: dict) -> dict[str, float | None]:
    clean = {}
    for name, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            clean[name] = None
        else:
            clean[name] = number if np.isfinite(number) else None
    return clean


def metrics_for_reference(reference: float | None, predicted: float | None, validated: float | None) -> dict:
    valid = validated is not None and np.isfinite(validated)
    error = float(validated - reference) if valid and reference is not None else None
    predicted_error = float(predicted - reference) if predicted is not None and reference is not None else None
    absolute_error = abs(error) if error is not None else None
    return {
        "reference_hr_bpm": reference,
        "predicted_hr_error_bpm": predicted_error,
        "mae_bpm": absolute_error,
        "rmse_bpm": absolute_error,
        "bias_bpm": error,
        "within_5_bpm_percent": (
            None if reference is None else
            100.0 if absolute_error is not None and absolute_error <= 5 else 0.0),
        "valid_measurement_coverage_percent": 100.0 if valid else 0.0,
        "valid_measurements": int(valid),
        "recordings": 1,
    }


def compare_crops(predictor, crops: list[Crop], reference: float | None = None) -> list[dict]:
    """Run both settings through the unchanged live measurement validation on identical crops."""
    source_rgb = np.stack([crop.rgb for crop in crops])
    source_stats = roi_statistics(source_rgb)
    duration = capture_duration(crops)
    rows = []
    gamma_1_timeline = None
    for label, gamma in EXPERIMENTS:
        started = time.perf_counter()
        reading = measure_capture(predictor, crops, duration, gamma=gamma)
        calculation_s = time.perf_counter() - started
        result, measurement = reading.result, reading.measurement
        same_timeline = None
        if result.video is not None:
            timeline = (result.video.times.copy(), result.video.segment.copy(), result.video.usable.copy(),
                        result.video.fps, result.video.resampled)
            if label == "A":
                gamma_1_timeline = timeline
                same_timeline = True
            elif gamma_1_timeline is not None:
                same_timeline = (
                    np.array_equal(timeline[0], gamma_1_timeline[0])
                    and np.array_equal(timeline[1], gamma_1_timeline[1])
                    and np.array_equal(timeline[2], gamma_1_timeline[2])
                    and timeline[3:] == gamma_1_timeline[3:]
                )
                if not same_timeline:
                    raise LiveError("Gamma settings produced different model timestamps or segmentation.")
        model_crops = (result.video.crops if result.video is not None
                       else gamma_correct_crops(source_rgb, gamma))
        corrected_stats = roi_statistics(model_crops)
        if label == "A" and result.video is not None:
            source_stats = corrected_stats
        finite_qualities = [float(w.quality_db) for w in result.windows if np.isfinite(w.quality_db)]
        snr = float(np.median(finite_qualities)) if finite_qualities else None
        row = {
            "experiment": label,
            "gamma": gamma,
            "measurement_status": measurement.status,
            "prediction_status": measurement.prediction_status,
            "quality_status": measurement.quality_status,
            "predicted_hr_bpm": measurement.predicted_hr,
            "validated_hr_bpm": measurement.validated_hr,
            "reliable_fold_mean_hr": measurement.fold_mean_hr,
            "reliable_fold_median_hr": measurement.fold_median_hr,
            "reliable_fold_std_hr": measurement.fold_std_hr,
            "fold_agreement": measurement.fold_agreement,
            "predictor_fold_agreement": result.fold_agreement,
            "fold_count": measurement.fold_count,
            "fold_agreement_center_bpm": measurement.fold_agreement_center,
            "reliable_fold_count": measurement.reliable_fold_count,
            "fold_predictions_hr": finite_fold_values(measurement.fold_hr),
            "fold_agreement_hr": finite_fold_values(result.fold_agreement_hr),
            "fold_status": fold_statuses(measurement),
            "model_timeline_identical_to_gamma_1": same_timeline,
            "clear_internal_windows": sum(w.trusted for w in result.windows),
            "internal_windows": len(result.windows),
            "signal_quality_db": measurement.quality_db,
            "pulse_snr_db": snr,
            "roi_before": source_stats,
            "roi_after": corrected_stats,
            "camera_fps": reading.fps,
            "seconds_used": reading.seconds,
            "warnings": reading.warnings,
            "model_warnings": result.warnings,
            "measurement_reason": measurement.reason,
            "calculation_s": calculation_s,
        }
        row["ground_truth_metrics"] = metrics_for_reference(
            reference, measurement.predicted_hr, measurement.validated_hr)
        rows.append(row)
        del reading, result, measurement
    return rows


def _quality_vector(row: dict) -> tuple[float, float, float]:
    quality = row["signal_quality_db"]
    snr = row["pulse_snr_db"]
    windows = row["internal_windows"]
    clear_share = row["clear_internal_windows"] / windows if windows else 0.0
    return (float(quality) if quality is not None else float("-inf"),
            float(snr) if snr is not None else float("-inf"), clear_share)


def conclusion(rows: list[dict], reference_available: bool) -> str:
    a, b = rows
    valid_a, valid_b = a["validated_hr_bpm"] is not None, b["validated_hr_bpm"] is not None
    if reference_available:
        error_a = a["ground_truth_metrics"]["mae_bpm"]
        error_b = b["ground_truth_metrics"]["mae_bpm"]
        if error_a is not None and error_b is not None:
            if np.isclose(error_a, error_b):
                return "Tie on validated HR error for this recording; one recording cannot establish general accuracy."
            winner = a if error_a < error_b else b
            return (f"Gamma {winner['gamma']:.1f} had the lower validated-HR absolute error on this recording "
                    f"({min(error_a, error_b):.1f} vs {max(error_a, error_b):.1f} BPM); this is not a general "
                    "accuracy claim.")
        if valid_a != valid_b:
            winner = a if valid_a else b
            return (f"Gamma {winner['gamma']:.1f} produced the only validated measurement; the other setting "
                    "has no valid HR error to compare.")
        return "Neither setting produced a validated HR; accuracy cannot be established from this recording."
    if valid_a != valid_b:
        winner = a if valid_a else b
        return (f"Gamma {winner['gamma']:.1f} produced the only validated measurement, favoring it on validity "
                "for this recording; without ground truth, HR accuracy cannot be established.")
    if not valid_a:
        return "Neither setting produced a validated HR; without ground truth, the comparison is inconclusive."
    qa, qb = _quality_vector(a), _quality_vector(b)
    if all(x >= y for x, y in zip(qa, qb)) and any(x > y for x, y in zip(qa, qb)):
        winner = a
    elif all(y >= x for x, y in zip(qa, qb)) and any(y > x for x, y in zip(qa, qb)):
        winner = b
    else:
        return ("Both settings passed validation, but signal-quality indicators do not clearly favor one; "
                "without ground truth, HR accuracy cannot be established.")
    return (f"Both settings passed validation; signal-quality indicators favor gamma {winner['gamma']:.1f} "
            "on this recording, but without ground truth HR accuracy cannot be established.")


def _display(value, precision: int = 1) -> str:
    return "--" if value is None or not np.isfinite(value) else f"{value:.{precision}f}"


def print_report(rows: list[dict], final_conclusion: str, reference: float | None,
                 reference_issue: str) -> None:
    a, b = rows
    print("\nFold predictions (BPM)")
    print(f"{'Fold':<12}{'Gamma 1.0 HR':>15}{'Gamma 1.0 status':>30}"
          f"{'Gamma 0.8 HR':>15}{'Gamma 0.8 status':>30}")
    for name in FOLD_NAMES:
        print(f"{name:<12}{_display(a['fold_predictions_hr'].get(name)):>15}"
              f"{a['fold_status'][name]:>30}{_display(b['fold_predictions_hr'].get(name)):>15}"
              f"{b['fold_status'][name]:>30}")

    print("\nMeasurement comparison")
    print(f"{'Gamma':<8}{'Predicted':>11}{'Validated':>12}{'Mean':>9}{'Median':>9}{'SD':>8}"
          f"{'Folds':>9}{'Agreement':>12}{'Clear windows':>16}{'Quality dB':>12}{'SNR dB':>10}{'Status':>24}")
    for row in rows:
        agreement = ("--" if row["predictor_fold_agreement"] is None else
                     f"{row['predictor_fold_agreement']}/{row['fold_count']}")
        print(f"{row['gamma']:<8.1f}{_display(row['predicted_hr_bpm']):>11}"
              f"{_display(row['validated_hr_bpm']):>12}{_display(row['reliable_fold_mean_hr']):>9}"
              f"{_display(row['reliable_fold_median_hr']):>9}{_display(row['reliable_fold_std_hr']):>8}"
              f"{row['reliable_fold_count']}/{row['fold_count']:>7}"
              f"{agreement:>12}"
              f"{row['clear_internal_windows']}/{row['internal_windows']:>14}"
              f"{_display(row['signal_quality_db']):>12}{_display(row['pulse_snr_db']):>10}"
              f"{row['measurement_status']:>24}")
        if row["measurement_reason"]:
            print(f"  Gamma {row['gamma']:.1f} reason: {row['measurement_reason']}")
    print("\nFace ROI statistics (original crops vs gamma-corrected crops)")
    for row in rows:
        before, after = row["roi_before"], row["roi_after"]
        print(f"Gamma {row['gamma']:.1f}: luma {_display(before['mean_luma'])} -> "
              f"{_display(after['mean_luma'])}; RGB means {before['mean_rgb']} -> {after['mean_rgb']}; "
              f"RGB std {before['std_rgb']} -> {after['std_rgb']}; "
              f"temporal RGB-mean std {before['temporal_rgb_mean_std']} -> "
              f"{after['temporal_rgb_mean_std']}")
    if reference is None:
        print(f"\nGround truth: unavailable ({reference_issue}); HR accuracy cannot be established.")
    else:
        print(f"\nSynchronized reference HR: {reference:.1f} BPM")
        for row in rows:
            metrics = row["ground_truth_metrics"]
            print(f"Gamma {row['gamma']:.1f}: validated MAE { _display(metrics['mae_bpm'])} BPM, "
                  f"RMSE {_display(metrics['rmse_bpm'])}, bias {_display(metrics['bias_bpm'])}, "
                  f"within 5 BPM {metrics['within_5_bpm_percent']:.0f}%, "
                  f"valid coverage {metrics['valid_measurement_coverage_percent']:.0f}%")
    print(f"\nConclusion: {final_conclusion}")


def csv_row(row: dict) -> dict:
    metrics = row["ground_truth_metrics"]
    before, after = row["roi_before"], row["roi_after"]
    return {
        "experiment": row["experiment"], "gamma": row["gamma"],
        "measurement_status": row["measurement_status"], "prediction_status": row["prediction_status"],
        "quality_status": row["quality_status"], "predicted_hr_bpm": row["predicted_hr_bpm"],
        "validated_hr_bpm": row["validated_hr_bpm"],
        "reliable_fold_mean_hr": row["reliable_fold_mean_hr"],
        "reliable_fold_median_hr": row["reliable_fold_median_hr"],
        "reliable_fold_std_hr": row["reliable_fold_std_hr"], "fold_agreement": row["fold_agreement"],
        "fold_count": row["fold_count"], "fold_agreement_center_bpm": row["fold_agreement_center_bpm"],
        "predictor_fold_agreement": row["predictor_fold_agreement"],
        "reliable_fold_count": row["reliable_fold_count"],
        "clear_internal_windows": row["clear_internal_windows"], "internal_windows": row["internal_windows"],
        "signal_quality_db": row["signal_quality_db"], "pulse_snr_db": row["pulse_snr_db"],
        "roi_mean_luma_before": before["mean_luma"], "roi_mean_luma_after": after["mean_luma"],
        "rgb_mean_before_json": json.dumps(before["mean_rgb"], separators=(",", ":")),
        "rgb_std_before_json": json.dumps(before["std_rgb"], separators=(",", ":")),
        "rgb_temporal_std_before_json": json.dumps(before["temporal_rgb_mean_std"], separators=(",", ":")),
        "rgb_mean_after_json": json.dumps(after["mean_rgb"], separators=(",", ":")),
        "rgb_std_after_json": json.dumps(after["std_rgb"], separators=(",", ":")),
        "rgb_temporal_std_after_json": json.dumps(after["temporal_rgb_mean_std"], separators=(",", ":")),
        "fold_predictions_json": json.dumps(row["fold_predictions_hr"], separators=(",", ":")),
        "fold_agreement_hr_json": json.dumps(row["fold_agreement_hr"], separators=(",", ":")),
        "fold_status_json": json.dumps(row["fold_status"], separators=(",", ":")),
        "model_timeline_identical_to_gamma_1": row["model_timeline_identical_to_gamma_1"],
        "warnings_json": json.dumps(row["warnings"], separators=(",", ":")),
        "model_warnings_json": json.dumps(row["model_warnings"], separators=(",", ":")),
        "measurement_reason": row["measurement_reason"], "camera_fps": row["camera_fps"],
        "seconds_used": row["seconds_used"],
        "reference_hr_bpm": metrics["reference_hr_bpm"],
        "predicted_hr_error_bpm": metrics["predicted_hr_error_bpm"], "mae_bpm": metrics["mae_bpm"],
        "rmse_bpm": metrics["rmse_bpm"], "bias_bpm": metrics["bias_bpm"],
        "within_5_bpm_percent": metrics["within_5_bpm_percent"],
        "valid_measurement_coverage_percent": metrics["valid_measurement_coverage_percent"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", required=True, type=Path, help="one video used for both experiments")
    parser.add_argument("--ground-truth", type=Path,
                        help="synchronized UBFC ground_truth.txt (pulse, HR, timestamps)")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "gamma_comparison.json",
                        help="JSON output path")
    parser.add_argument("--csv-out", type=Path, help="CSV output path (default: same path as --out with .csv)")
    args = parser.parse_args()
    if not args.recording.is_file():
        parser.error(f"recording not found: {args.recording}")
    if args.ground_truth is not None and not args.ground_truth.is_file():
        parser.error(f"ground-truth file not found: {args.ground_truth}")
    json_path = args.out
    csv_path = args.csv_out or json_path.with_suffix(".csv")
    if json_path.resolve() == csv_path.resolve():
        parser.error("JSON and CSV output paths must be different")

    reference_data = read_reference(args.ground_truth) if args.ground_truth is not None else None
    crops = load_face_crops(args.recording, reference_data[1] if reference_data is not None else None)
    reference, reference_issue = (None, "not supplied")
    if reference_data is not None:
        reference, reference_issue = reference_hr(reference_data[0], reference_data[1], crops)

    folds, notes = find_folds(args.checkpoints)
    for note in notes:
        print(note)
    if len(folds) != 5 or {fold.number for fold in folds} != set(range(5)):
        parser.error(f"expected all five trained TS-CAN folds; found {len(folds)}")
    predictor = HeartRatePredictor(folds)
    torch.set_num_threads(TORCH_THREADS)

    rows = compare_crops(predictor, crops, reference)
    final_conclusion = conclusion(rows, reference_data is not None and reference is not None)
    print_report(rows, final_conclusion, reference, reference_issue)

    output = {
        "recording": str(args.recording),
        "reference_file": None if args.ground_truth is None else str(args.ground_truth),
        "reference_hr_bpm": reference,
        "reference_issue": reference_issue,
        "gamma_settings": [{"experiment": name, "gamma": gamma} for name, gamma in EXPERIMENTS],
        "raw_face_crop_count": len(crops),
        "same_face_crops_reused": True,
        "same_model_timeline_verified": rows[1]["model_timeline_identical_to_gamma_1"],
        "experiments": rows,
        "conclusion": final_conclusion,
        "notes": [
            "Face detection and ROI extraction run once; both settings reuse the same uncorrected Crop objects.",
            "Each setting uses measure_capture and the existing warning, fold-agreement, signal-quality, and validation logic.",
            "Gamma correction uses the existing cached LUT and occurs before TS-CAN model-input normalization.",
            "Internal window counts are reported as produced by the existing 12-second/2-second post-processing; the denominator is not forced to 24.",
            "Pulse SNR is the median existing spectral quality_db across all signal windows; signal_quality_db is the median among trusted windows.",
            "Temporal RGB statistics combine pulse, movement, and sensor variation and cannot isolate sensor noise.",
            "Without a synchronized reference, HR accuracy cannot be established. With one recording, error metrics describe only that recording.",
        ],
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_row(row) for row in rows)
    print(f"JSON report: {json_path}")
    print(f"CSV report:  {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
