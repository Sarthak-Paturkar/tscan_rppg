"""Compare original and Gamma+CLAHE face detection on the same decoded recording.

Example:
    python scripts/compare_detector.py --recording input_videos/subject1/vid.avi
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rppg.inference.live import (TORCH_THREADS, Crop, FaceFollower, LowLightConfig, build_face_video,
                                 enhance_detection_image, measure_face_video)  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, find_folds  # noqa: E402
from rppg.inference.preprocess import (FaceVideo, MAX_MISSED, VideoError, detect_faces, load_detector,
                                       measured_fps)  # noqa: E402

MODES = ("OFF", "ON")
FOLD_NAMES = tuple(f"tscan_fold{i}" for i in range(5))
CSV_FIELDS = (
    "input_video", "scope", "mode", "source_fps", "detector_frames", "frames_with_face_detection",
    "face_detection_success_rate_percent", "tracking_failures", "tracker_rejected_frames", "usable_face_crops",
    "original_roi_brightness_mean", "per_fold_hr_predictions_json", "predicted_hr_bpm", "validated_hr_bpm",
    "per_fold_agreement_hr_json", "included_folds_json", "excluded_folds_json", "fold_agreement",
    "fold_agreement_center_bpm", "fold_count", "snr_db", "clear_windows", "total_windows", "processing_time_s",
    "detection_tracking_time_s", "face_video_preprocessing_time_s", "inference_validation_time_s",
    "predicted_hr_difference_on_minus_off_bpm",
    "validated_hr_difference_on_minus_off_bpm",
)


@dataclass
class DetectorRun:
    mode: str
    crops: list[Crop] = field(default_factory=list)
    frames_with_face_detection: int = 0
    tracking_failures: int = 0
    tracker_rejected_frames: int = 0
    detection_tracking_time_s: float = 0.0

    @property
    def usable_crops(self) -> list[Crop]:
        return [crop for crop in self.crops if crop.missed <= MAX_MISSED]


def read_timestamps(path: Path) -> tuple[np.ndarray, float]:
    """Use the file's increasing timestamps, falling back to its FPS like ReplaySource."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"Could not open the video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    milliseconds = []
    try:
        while cap.grab():
            milliseconds.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
    finally:
        cap.release()
    if not milliseconds:
        raise VideoError(f"The video has no readable frames: {path}")
    values = np.asarray(milliseconds, dtype=float)
    if np.isfinite(values).all() and np.all(np.diff(values) > 0):
        times = values / 1000.0
    else:
        if not np.isfinite(fps) or fps <= 0:
            raise VideoError("The file says neither its frame times nor its frame rate.")
        times = np.arange(len(values), dtype=float) / fps
    source_fps = measured_fps(times)
    if not np.isfinite(source_fps) or source_fps <= 0:
        raise VideoError("The video frame rate could not be measured.")
    return times, source_fps


def process_frames(frames, detect_off, detect_on, config: LowLightConfig) -> tuple[dict[str, DetectorRun], int]:
    """Run two independent trackers while giving both detectors each same original frame."""
    followers = {mode: FaceFollower() for mode in MODES}
    runs = {mode: DetectorRun(mode) for mode in MODES}
    tracking_started = {mode: False for mode in MODES}
    count = 0
    previous_time = None
    clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=config.clahe_tile_grid_size)
    for bgr, frame_time in frames:
        t = float(frame_time)
        if not np.isfinite(t) or (previous_time is not None and t <= previous_time):
            raise VideoError("Frame timestamps must be finite and strictly increasing.")
        previous_time = t
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        enhancement_started = time.perf_counter()
        enhanced = enhance_detection_image(rgb, config, clahe)
        enhancement_s = time.perf_counter() - enhancement_started
        for mode, detector_image in (("OFF", rgb), ("ON", enhanced)):
            started = time.perf_counter()
            boxes = (detect_off if mode == "OFF" else detect_on)(detector_image)
            run, follower = runs[mode], followers[mode]
            run.detection_tracking_time_s += time.perf_counter() - started
            if mode == "ON":
                run.detection_tracking_time_s += enhancement_s
            run.frames_with_face_detection += int(len(boxes) > 0)
            new_crops, lost = follower.add(rgb, t, time.perf_counter(), boxes)
            run.tracking_failures += int(lost)
            if lost:
                tracking_started[mode] = False
            elif follower.box is not None:
                tracking_started[mode] = True
            elif tracking_started[mode] and len(boxes) > 0:
                run.tracker_rejected_frames += 1
            run.crops.extend(new_crops)
        count += 1
    for mode in MODES:
        runs[mode].crops.extend(followers[mode].finish())
    if count == 0:
        raise VideoError("The video has no readable frames.")
    return runs, count


def iter_video_frames(path: Path, times: np.ndarray):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"Could not open the video: {path}")
    try:
        for index, frame_time in enumerate(times):
            ok, bgr = cap.read()
            if not ok:
                raise VideoError(f"The video stopped at frame {index} of {len(times)}.")
            yield bgr, float(frame_time)
        ok, _ = cap.read()
        if ok:
            raise VideoError("The video produced more frames than its timestamp pass.")
    finally:
        cap.release()


def make_face_video(crops: list[Crop], source_fps: float, frame_size: tuple[int, int]) -> FaceVideo:
    if crops:
        video = build_face_video(crops, gamma=1.0)
        video.fps = source_fps
        return video
    return FaceVideo(
        np.zeros((0, 6, 36, 36), dtype=np.float32),
        np.zeros((0, 36, 36, 3), dtype=np.uint8),
        np.zeros(0, dtype=float),
        np.zeros(0, dtype=int),
        np.zeros(0, dtype=bool),
        source_fps, 0.0, 0.0, frame_size, False,
    )


def _finite_fold_values(values: dict) -> dict[str, float | None]:
    output = {}
    for name in FOLD_NAMES:
        value = values.get(name)
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            output[name] = None
        else:
            output[name] = numeric if np.isfinite(numeric) else None
    return output


def evaluate_run(predictor, run: DetectorRun, crops: list[Crop], source_fps: float,
                 frame_size: tuple[int, int], frame_count: int) -> dict:
    started = time.perf_counter()
    video = make_face_video(crops, source_fps, frame_size)
    preprocessing_s = time.perf_counter() - started
    started = time.perf_counter()
    reading = measure_face_video(predictor, video, crops)
    inference_s = time.perf_counter() - started
    measurement, result = reading.measurement, reading.result
    usable = [crop for crop in crops if crop.missed <= MAX_MISSED]
    brightness = float(np.mean([crop.rgb.mean() for crop in usable])) if usable else None
    snr_values = [float(window.quality_db) for window in result.windows if np.isfinite(window.quality_db)]
    snr = float(np.median(snr_values)) if snr_values else None
    total_s = run.detection_tracking_time_s + preprocessing_s + inference_s
    return {
        "mode": run.mode,
        "detector_frames": frame_count,
        "frames_with_face_detection": run.frames_with_face_detection,
        "face_detection_success_rate_percent": (100.0 * run.frames_with_face_detection / frame_count
                                                if frame_count else None),
        "tracking_failures": run.tracking_failures,
        "tracker_rejected_frames": run.tracker_rejected_frames,
        "usable_face_crops": len(usable),
        "original_roi_brightness_mean": brightness,
        "per_fold_hr_predictions": _finite_fold_values(measurement.fold_hr),
        "per_fold_agreement_hr": _finite_fold_values(result.fold_agreement_hr),
        "predicted_hr_bpm": measurement.predicted_hr,
        "validated_hr_bpm": measurement.validated_hr,
        "included_folds": measurement.included_folds,
        "excluded_folds": measurement.excluded_folds,
        "fold_agreement": result.fold_agreement,
        "fold_agreement_center_bpm": result.fold_agreement_center,
        "fold_count": result.fold_count,
        "reliable_fold_count": measurement.reliable_fold_count,
        "snr_db": snr,
        "signal_quality_db": measurement.quality_db,
        "clear_windows": sum(window.trusted for window in result.windows),
        "total_windows": len(result.windows),
        "prediction_status": measurement.prediction_status,
        "quality_status": measurement.quality_status,
        "measurement_reason": measurement.reason,
        "detection_tracking_time_s": run.detection_tracking_time_s,
        "face_video_preprocessing_time_s": preprocessing_s,
        "inference_validation_time_s": inference_s,
        "processing_time_s": total_s,
        "fps": reading.fps,
        "seconds_used": reading.seconds,
        "usable_times": [float(crop.time) for crop in usable],
    }


def paired_difference(off: dict, on: dict) -> dict[str, float | None]:
    def delta(key: str) -> float | None:
        left, right = off.get(key), on.get(key)
        return None if left is None or right is None else float(right - left)

    return {
        "predicted_hr_difference_on_minus_off_bpm": delta("predicted_hr_bpm"),
        "validated_hr_difference_on_minus_off_bpm": delta("validated_hr_bpm"),
    }


def _csv_row(video_name: str, scope: str, metrics: dict, difference: dict,
             source_fps: float) -> dict:
    return {
        "input_video": video_name,
        "scope": scope,
        "mode": metrics["mode"],
        "source_fps": source_fps,
        "detector_frames": metrics["detector_frames"],
        "frames_with_face_detection": metrics["frames_with_face_detection"],
        "face_detection_success_rate_percent": metrics["face_detection_success_rate_percent"],
        "tracking_failures": metrics["tracking_failures"],
        "tracker_rejected_frames": metrics["tracker_rejected_frames"],
        "usable_face_crops": metrics["usable_face_crops"],
        "original_roi_brightness_mean": metrics["original_roi_brightness_mean"],
        "per_fold_hr_predictions_json": json.dumps(metrics["per_fold_hr_predictions"], separators=(",", ":")),
        "per_fold_agreement_hr_json": json.dumps(metrics["per_fold_agreement_hr"], separators=(",", ":")),
        "predicted_hr_bpm": metrics["predicted_hr_bpm"],
        "validated_hr_bpm": metrics["validated_hr_bpm"],
        "included_folds_json": json.dumps(metrics["included_folds"], separators=(",", ":")),
        "excluded_folds_json": json.dumps(metrics["excluded_folds"], separators=(",", ":")),
        "fold_agreement": metrics["fold_agreement"],
        "fold_agreement_center_bpm": metrics["fold_agreement_center_bpm"],
        "fold_count": metrics["fold_count"],
        "snr_db": metrics["snr_db"],
        "clear_windows": metrics["clear_windows"],
        "total_windows": metrics["total_windows"],
        "processing_time_s": metrics["processing_time_s"],
        "detection_tracking_time_s": metrics["detection_tracking_time_s"],
        "face_video_preprocessing_time_s": metrics["face_video_preprocessing_time_s"],
        "inference_validation_time_s": metrics["inference_validation_time_s"],
        **difference,
    }


def compare_recording(path: Path, predictor, config: LowLightConfig) -> dict:
    times, source_fps = read_timestamps(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"Could not open the video: {path}")
    try:
        ok, first = cap.read()
    finally:
        cap.release()
    if not ok:
        raise VideoError(f"The video has no readable frames: {path}")
    frame_size = (first.shape[1], first.shape[0])
    del first

    off_detector, on_detector = load_detector(), load_detector()
    runs, frame_count = process_frames(
        iter_video_frames(path, times),
        lambda rgb: detect_faces(off_detector, rgb),
        lambda rgb: detect_faces(on_detector, rgb),
        config,
    )
    individual = {
        mode: evaluate_run(predictor, runs[mode], runs[mode].crops, source_fps, frame_size, frame_count)
        for mode in MODES
    }
    usable_by_mode = {
        mode: {crop.time: crop for crop in runs[mode].usable_crops}
        for mode in MODES
    }
    shared_times = sorted(usable_by_mode["OFF"].keys() & usable_by_mode["ON"].keys())
    shared = {
        mode: evaluate_run(
            predictor, runs[mode], [usable_by_mode[mode][t] for t in shared_times],
            source_fps, frame_size, frame_count,
        )
        for mode in MODES
    }
    return {
        "input_video": path.name,
        "input_path": str(path),
        "input_frame_count": frame_count,
        "source_fps": source_fps,
        "source_seconds": float(times[-1] - times[0]) if len(times) > 1 else 0.0,
        "experiment_settings": {
            "detector_modes": list(MODES),
            "gamma": config.gamma,
            "clahe_clip_limit": config.clahe_clip_limit,
            "clahe_tile_grid_size": list(config.clahe_tile_grid_size),
            "model_input_gamma": 1.0,
            "model_input_enhancement": False,
            "fold_names": [fold.name for fold in predictor.folds],
            "timestamps_identical": True,
            "frame_decode_shared": True,
        },
        "individual_usable_frames": {
            "OFF": individual["OFF"],
            "ON": individual["ON"],
            "difference_on_minus_off": paired_difference(individual["OFF"], individual["ON"]),
        },
        "shared_usable_timestamps": {
            "timestamp_count": len(shared_times),
            "timestamps_identical": (shared["OFF"]["usable_times"] == shared["ON"]["usable_times"]),
            "OFF": shared["OFF"],
            "ON": shared["ON"],
            "difference_on_minus_off": paired_difference(shared["OFF"], shared["ON"]),
        },
        "notes": [
            "Both detectors receive the same decoded original frames and timestamps; each mode has an independent FaceFollower.",
            "Gamma and CLAHE are applied only to the temporary ON detector image. Model crops are original RGB and use gamma 1.0.",
            "Individual results use each mode's own usable face crops; shared results use timestamps usable in both modes.",
            "Predicted HR and validated HR are reported separately using the existing five-fold agreement and quality validation.",
            "Detection success rate is the percentage of frames with at least one detector box; tracking failures count lost-track events.",
            "Tracker-rejected frames count detector-positive frames for which the follower has no accepted current box.",
            "SNR is the median quality_db across all signal windows; clear-window count uses the existing trusted-window flag.",
            "HR differences are ON minus OFF; validated-HR difference is null unless both modes validate.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", required=True, type=Path, help="video used for both detector modes")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "detector_comparison",
                        help="directory for comparison.json and comparison.csv")
    parser.add_argument("--gamma", type=float, default=0.8, help="detector-image gamma for ON mode")
    parser.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clipLimit for ON mode")
    parser.add_argument("--clahe-tiles", type=int, nargs=2, default=(8, 8), metavar=("WIDTH", "HEIGHT"),
                        help="CLAHE tileGridSize for ON mode")
    args = parser.parse_args()
    if not args.recording.is_file():
        parser.error(f"recording not found: {args.recording}")
    try:
        config = LowLightConfig(gamma=args.gamma, clahe_clip_limit=args.clahe_clip,
                                clahe_tile_grid_size=(args.clahe_tiles[0], args.clahe_tiles[1]))
    except (ValueError, IndexError) as exc:
        parser.error(str(exc))

    folds, notes = find_folds(args.checkpoints)
    for note in notes:
        print(note)
    if len(folds) != 5 or {fold.number for fold in folds} != set(range(5)):
        parser.error(f"expected all five trained TS-CAN folds; found {len(folds)}")
    predictor = HeartRatePredictor(folds)
    torch.set_num_threads(TORCH_THREADS)

    report = compare_recording(args.recording, predictor, config)
    rows = []
    for scope_key, scope_name in (("individual_usable_frames", "individual"), ("shared_usable_timestamps", "shared")):
        section = report[scope_key]
        difference = section["difference_on_minus_off"]
        for mode in MODES:
            rows.append(_csv_row(report["input_video"], scope_name, section[mode], difference, report["source_fps"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = args.out_dir / "comparison.json", args.out_dir / "comparison.csv"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Input video: {report['input_video']} ({report['input_frame_count']} frames at "
          f"{report['source_fps']:.2f} fps)")
    print(f"OFF: predicted {report['individual_usable_frames']['OFF']['predicted_hr_bpm']}, "
          f"validated {report['individual_usable_frames']['OFF']['validated_hr_bpm']}; "
          f"ON: predicted {report['individual_usable_frames']['ON']['predicted_hr_bpm']}, "
          f"validated {report['individual_usable_frames']['ON']['validated_hr_bpm']}")
    print(f"Shared usable timestamps: {report['shared_usable_timestamps']['timestamp_count']}")
    print(f"JSON report: {json_path}\nCSV report: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
