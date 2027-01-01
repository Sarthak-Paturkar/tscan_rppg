"""Checks of the live heart rate code, without a camera. Runs without pytest:

    python tests/test_live.py                   everything
    python tests/test_live.py --only crops      only tests whose name contains "crops"

Simulated pulses show that the code does what it should, not how accurate it is on people.
Tests that need a recorded face are skipped if the video is missing.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import tempfile
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rppg.inference import live  # noqa: E402
from rppg.inference import preprocess as pre  # noqa: E402
from rppg.inference.live import Crop, FaceFollower, Frame, LiveEngine, LiveError, MeasurementPrediction  # noqa: E402
from rppg.inference.postprocess import WindowHR  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, Result, find_folds  # noqa: E402

VIDEO = ROOT / "input_videos" / "Sarthak_normal.mp4"
FPS = 30.0
SHAPE = (480, 640)                              # height, width
FACE = np.array([[220, 120, 200, 200]])         # x, y, width, height
NO_FACE = np.zeros((0, 4), int)
PREDICTOR = None
_CAPTURE_Y, _CAPTURE_X = np.indices(SHAPE)
_CAPTURE_SPATIAL = ((_CAPTURE_X % 13) - 6 + (_CAPTURE_Y % 7) - 3) // 2


class SkipTest(Exception):
    pass


# ------------------------------------------------------------------ helpers
def predictor() -> HeartRatePredictor:
    global PREDICTOR
    if PREDICTOR is None:
        folds, _ = find_folds(ROOT / "checkpoints")
        if not folds:
            raise SkipTest("no trained checkpoint in checkpoints/")
        PREDICTOR = HeartRatePredictor(folds)
    return PREDICTOR


class FakePredictor:
    """Answers at once with a clear 72 bpm, so that only the live logic is tested."""

    def __init__(self, error_after: int | None = None):
        self.calls, self.error_after, self.seconds, self.videos = 0, error_after, [], []

    def predict_faces(self, video: pre.FaceVideo) -> Result:
        self.calls += 1
        self.seconds.append(video.seconds)
        self.videos.append(video)
        if self.error_after is not None and self.calls > self.error_after:
            raise ValueError("test error")
        windows = [WindowHR(0.0, 12.0, 72.0, 3.0, True)] * 5
        fold_hr = {f"tscan_fold{i}": float(70 + i) for i in range(5)}
        return Result(72.0, "good", "", [], windows, [(video.times, np.sin(video.times * 7.5))],
                      fold_hr=fold_hr, fold_count=5, fold_agreement=5, fold_agreement_center=72.0,
                      fold_agreement_hr=fold_hr)


class FakeSource:
    """Pictures from a function, as fast as they are processed. `hold` keeps it open after the last frame."""
    paced = False

    def __init__(self, times, picture=None, hold=False, error_at=None):
        self.times, self.picture, self.hold, self.error_at = times, picture, hold, error_at
        self.i, self.closed = 0, False

    def open(self, stop: threading.Event) -> None:
        pass

    def read(self, stop: threading.Event) -> Frame | None:
        if self.error_at is not None and self.i == self.error_at:
            raise LiveError("test camera error")
        if self.i >= len(self.times):
            if self.hold:
                stop.wait()
            return None
        i, self.i = self.i, self.i + 1
        picture = grey_picture(i) if self.picture is None else self.picture(i)
        return Frame(picture, float(self.times[i]), time.perf_counter())

    def close(self) -> None:
        self.closed = True


def grey_picture(i: int) -> np.ndarray:
    return np.full((*SHAPE, 3), 118 + 4 * (i % 2), np.uint8)


def capture_frame(brightness: int, i: int) -> np.ndarray:
    pulse = np.sin(2 * np.pi * 1.2 * i / FPS)
    channel_bias = np.array([-2.0, 4.0, 1.0], np.float32)
    pulse_strength = np.array([1.0, 3.0, 0.5], np.float32)
    values = brightness + _CAPTURE_SPATIAL[:, :, None] + channel_bias + pulse * pulse_strength
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def even_times(seconds: float, start: float = 0.0) -> np.ndarray:
    return start + np.arange(int(seconds * FPS)) / FPS


def wait_for(condition, timeout_s: float = 20.0) -> bool:
    end = time.perf_counter() + timeout_s
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def run_engine(source, detect=lambda rgb: FACE, model=None, **options) -> LiveEngine:
    engine = LiveEngine(source, model or FakePredictor(), detect=detect, **options)
    engine.start()
    return engine


def capture_detector_run(brightness: int, detection_boxes=FACE, detector_mode="AUTO"):
    source_frames = []
    detector_images = []

    def picture(i):
        frame = capture_frame(brightness, i)
        source_frames.append(frame)
        return frame

    def detect(rgb):
        sample = rgb[::16, ::16]
        grayscale = (np.array_equal(sample[:, :, 0], sample[:, :, 1])
                     and np.array_equal(sample[:, :, 1], sample[:, :, 2]))
        detector_images.append((grayscale, float(sample.mean())))
        return detection_boxes.copy()

    engine = run_engine(FakeSource(even_times(2), picture=picture), detect=detect,
                        low_light_config=live.LowLightConfig(), detector_mode=detector_mode)
    assert engine.done.wait(20)
    view = engine.view()
    crops = list(engine._crops)
    engine.stop()
    return source_frames, detector_images, crops, view


def make_crops(rgb: np.ndarray, times=None, **changes) -> list[Crop]:
    times = np.arange(len(rgb)) / FPS if times is None else times
    base = dict(accepted=True, tested=True, missed=0, centre=(320.0, 240.0), width=200.0, outside=0.0,
                frame_size=(640, 480)) | changes
    return [Crop(r, float(t), 0.0, **base) for r, t in zip(rgb, times)]


def one_face_picture() -> np.ndarray:
    """One real face picture at webcam size, kept in memory only."""
    cap = cv2.VideoCapture(str(VIDEO))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise SkipTest(f"{VIDEO.name} is not there")
    k = SHAPE[0] / bgr.shape[0]
    small = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    left = (SHAPE[1] - small.shape[1]) // 2
    return cv2.copyMakeBorder(small, 0, 0, left, SHAPE[1] - small.shape[1] - left, cv2.BORDER_REPLICATE)


def simulated_crops(bpm: float, seconds: float, noise: float = 0.0, seed: int = 0) -> list[Crop]:
    """A real face picture whose skin colour changes with a simulated pulse, through the live tracker."""
    face, rng = one_face_picture().astype(np.float32), np.random.default_rng(seed)
    detector = pre.load_detector()
    boxes = pre.detect_faces(detector, cv2.cvtColor(face.astype(np.uint8), cv2.COLOR_BGR2RGB))
    assert len(boxes), "no face in the test picture"
    strength = np.array([0.006, 0.012, 0.005], np.float32)      # blue, green, red: green changes most
    # one large noise picture, moved to a new place for every frame: much faster than new noise each time
    pool = rng.normal(0, noise, (SHAPE[0] + 64, SHAPE[1] + 64, 3)).astype(np.float32)
    follower, crops = FaceFollower(), []
    for t in even_times(seconds):
        phase = 2 * np.pi * bpm / 60 * t
        beat = np.sin(phase) + 0.3 * np.sin(2 * phase + 0.9) if bpm else 0.0
        y, x = rng.integers(0, 64, 2)
        picture = face * (1 + strength * beat) + pool[y:y + SHAPE[0], x:x + SHAPE[1]]
        rgb = np.clip(np.rint(picture), 0, 255).astype(np.uint8)[:, :, ::-1]
        crops += follower.add(np.ascontiguousarray(rgb), float(t), 0.0, boxes)[0]
    return crops + follower.finish()


# ------------------------------------------------------------------ 1. same crops as the recorded pipeline
def test_gamma_lut_brightness_format_and_rgb_channel_order():
    rgb = np.array([[[16, 64, 128], [32, 96, 192]]], dtype=np.uint8)
    unchanged = pre.gamma_correct_rgb(rgb, 1.0)
    brighter = pre.gamma_correct_rgb(rgb, 0.8)
    darker = pre.gamma_correct_rgb(rgb, 1.2)

    assert np.array_equal(unchanged, rgb)
    assert brighter.dtype == np.uint8 and brighter.shape == rgb.shape
    assert brighter.min() >= 0 and brighter.max() <= 255
    assert np.all(brighter > rgb) and np.all(darker < rgb)
    assert np.all(np.diff(brighter[0, 0]) > 0)


def test_gamma_correction_preserves_model_tensor_shape_and_raw_warning():
    raw = np.full((90, 36, 36, 3), 20, dtype=np.uint8)
    crops = make_crops(raw)
    video = live.build_face_video(crops, gamma=0.8)

    assert video.crops.shape == raw.shape and video.crops.dtype == np.uint8
    assert video.inputs.shape == (len(raw), 6, 36, 36) and video.inputs.dtype == np.float32
    assert video.crops.mean() > raw.mean()
    assert np.allclose(video.times, np.arange(len(raw)) / FPS)
    assert live.find_warnings(crops) == ["dark"]


def test_gamma_video_keeps_timeline_and_default_gamma_is_identity():
    crops = np.full((4, 36, 36, 3), [24, 80, 144], dtype=np.uint8)
    times = np.arange(len(crops), dtype=float) / FPS
    segment = np.zeros(len(crops), dtype=int)
    usable = np.ones(len(crops), dtype=bool)
    video = pre.FaceVideo(pre.to_model_input(crops, segment), crops, times, segment, usable, FPS, 1.0,
                          float(times[-1] - times[0]), (640, 480), False)

    unchanged = pre.gamma_correct_video(video, 1.0)
    brighter = pre.gamma_correct_video(video, 0.8)
    assert np.array_equal(unchanged.crops, crops)
    assert np.array_equal(unchanged.inputs, video.inputs)
    assert brighter.inputs.shape == video.inputs.shape
    assert np.array_equal(brighter.times, video.times)
    assert brighter.fps == video.fps and brighter.seconds == video.seconds
    assert np.all(brighter.crops[:, :, :, 0] < brighter.crops[:, :, :, 1])


def test_low_light_enhancement_is_detector_only_and_preserves_model_input():
    normal_frames, normal_detector, normal_crops, normal_view = capture_detector_run(120)
    dark_frames, dark_detector, dark_crops, dark_view = capture_detector_run(20)

    assert normal_view.lighting_status.mode == "NORMAL LIGHT"
    assert not normal_view.lighting_status.detector_enhancement_applied
    assert all(not grayscale for grayscale, _ in normal_detector)
    assert dark_view.lighting_status.mode == "LOW LIGHT ENHANCEMENT"
    assert dark_view.lighting_status.face_roi_brightness < 65.0
    assert dark_view.lighting_status.detector_enhancement_applied
    assert dark_view.lighting_status.gamma == 0.8
    assert dark_view.lighting_status.clahe_clip_limit == 2.0
    assert dark_view.lighting_status.clahe_tile_grid_size == (8, 8)
    assert any(grayscale and mean > 20 for grayscale, mean in dark_detector)
    for i, frame in enumerate(dark_frames):
        expected = capture_frame(20, i)
        assert np.array_equal(frame, expected)
    for i, frame in enumerate(normal_frames):
        expected = capture_frame(120, i)
        assert np.array_equal(frame, expected)

    baseline_follower, baseline_crops = FaceFollower(), []
    for i, frame in enumerate(dark_frames):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        new, _ = baseline_follower.add(rgb, i / FPS, 0.0, FACE)
        baseline_crops.extend(new)
    baseline_crops.extend(baseline_follower.finish())
    assert all(np.array_equal(actual.rgb, expected.rgb) for actual, expected in zip(dark_crops, baseline_crops))

    normal_video = live.build_face_video(normal_crops, gamma=0.8)
    dark_video = live.build_face_video(dark_crops, gamma=0.8)
    baseline_video = live.build_face_video(baseline_crops, gamma=0.8)
    assert np.array_equal(dark_video.inputs, baseline_video.inputs)
    assert dark_video.inputs.std() > 0
    assert normal_video.inputs.std() > 0


def test_detector_modes_off_on_and_auto():
    _, off_detector, _, off_view = capture_detector_run(20, detector_mode="OFF")
    _, on_detector, _, on_view = capture_detector_run(120, detector_mode="ON")
    _, auto_detector, _, auto_view = capture_detector_run(20, detector_mode="AUTO")

    assert all(not grayscale for grayscale, _ in off_detector)
    assert off_view.lighting_status.detector_mode == "OFF"
    assert not off_view.lighting_status.detector_enhancement_applied
    assert all(grayscale for grayscale, _ in on_detector)
    assert on_view.lighting_status.detector_mode == "ON"
    assert on_view.lighting_status.detector_enhancement_applied
    assert any(grayscale for grayscale, _ in auto_detector)
    assert any(not grayscale for grayscale, _ in auto_detector)
    assert auto_detector[-1][0]
    assert auto_view.lighting_status.detector_mode == "AUTO"
    assert auto_view.lighting_status.detector_enhancement_applied


def test_low_light_hysteresis_and_no_face_handling():
    config = live.LowLightConfig()
    state = live.LowLightState(config)
    for _ in range(config.history_frames):
        state.observe(20.0)
    assert state.low_light
    state.observe(200.0)
    assert state.low_light
    state.observe(None)
    assert state.low_light
    for _ in range(config.history_frames - 1):
        state.observe(200.0)
    assert not state.low_light

    _, detector_images, crops, view = capture_detector_run(20, NO_FACE)
    assert detector_images and all(not grayscale for grayscale, _ in detector_images)
    assert not crops
    assert view.lighting_status.mode == "NORMAL LIGHT"
    assert view.lighting_status.face_roi_brightness is None
    assert not view.lighting_status.detector_enhancement_applied


def test_detector_comparison_uses_same_frames_and_independent_trackers():
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_detector  # noqa: E402

    frames = [(capture_frame(110, i), i / FPS) for i in range(24)]
    originals = [frame.copy() for frame, _ in frames]
    detector_inputs = {"off": [], "on": []}

    def detect_off(rgb):
        detector_inputs["off"].append(rgb[::16, ::16].copy())
        return FACE.copy()

    def detect_on(rgb):
        detector_inputs["on"].append(rgb[::16, ::16].copy())
        return FACE.copy()

    config = live.LowLightConfig()
    runs, frame_count = compare_detector.process_frames(frames, detect_off, detect_on, config)
    assert frame_count == len(frames)
    assert len(detector_inputs["off"]) == len(frames) == len(detector_inputs["on"])
    assert all(not (np.array_equal(image[:, :, 0], image[:, :, 1])
                    and np.array_equal(image[:, :, 1], image[:, :, 2]))
               for image in detector_inputs["off"])
    assert all(np.array_equal(image[:, :, 0], image[:, :, 1])
               and np.array_equal(image[:, :, 1], image[:, :, 2]) for image in detector_inputs["on"])
    assert all(np.array_equal(before, frame) for before, (frame, _) in zip(originals, frames))
    assert [crop.time for crop in runs["OFF"].crops] == [crop.time for crop in runs["ON"].crops]
    assert all(np.array_equal(off.rgb, on.rgb)
               for off, on in zip(runs["OFF"].crops, runs["ON"].crops))
    off_video = compare_detector.make_face_video(runs["OFF"].crops, FPS, (640, 480))
    on_video = compare_detector.make_face_video(runs["ON"].crops, FPS, (640, 480))
    assert np.array_equal(off_video.times, on_video.times)
    assert np.array_equal(off_video.inputs, on_video.inputs)
    reading = live.measure_face_video(FakePredictor(), off_video, runs["OFF"].crops)
    assert reading.measurement.predicted_hr == 72.0
    assert reading.measurement.validated_hr == 72.0
    assert runs["OFF"].frames_with_face_detection == len(frames)
    assert runs["ON"].frames_with_face_detection == len(frames)


def test_detector_comparison_keeps_prediction_separate_from_validation():
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_detector  # noqa: E402

    class WeakPredictor:
        folds = []

        def predict_faces(self, video):
            fold_hr = {f"tscan_fold{i}": float(70 + i) for i in range(5)}
            windows = [WindowHR(0.0, 12.0, 72.0, -3.0, False)] * 5
            return Result(72.0, "low", "weak signal", [], windows,
                          fold_hr=fold_hr, fold_count=5, fold_agreement=5,
                          fold_agreement_center=72.0, fold_agreement_hr=fold_hr, video=video)

    crops = make_crops(np.full((30, 36, 36, 3), 120, np.uint8), times=even_times(1))
    off = compare_detector.DetectorRun("OFF", crops, len(crops))
    on = compare_detector.DetectorRun("ON", crops, len(crops))
    off_result = compare_detector.evaluate_run(WeakPredictor(), off, crops, FPS, (640, 480), len(crops))
    on_result = compare_detector.evaluate_run(WeakPredictor(), on, crops, FPS, (640, 480), len(crops))
    difference = compare_detector.paired_difference(off_result, on_result)
    row = compare_detector._csv_row("recording.mp4", "individual", off_result, difference, FPS)

    assert off_result["predicted_hr_bpm"] == 72.0
    assert off_result["validated_hr_bpm"] is None
    assert off_result["per_fold_hr_predictions"]["tscan_fold0"] == 70.0
    assert off_result["fold_agreement"] == 5
    assert off_result["clear_windows"] == 0 and off_result["snr_db"] == -3.0
    assert difference["predicted_hr_difference_on_minus_off_bpm"] == 0.0
    assert difference["validated_hr_difference_on_minus_off_bpm"] is None
    assert set(row) == set(compare_detector.CSV_FIELDS)


def test_gamma_comparison_reuses_crops_and_reports_validated_results():
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_gamma  # noqa: E402

    class Predictor:
        def __init__(self):
            self.times, self.crop_means, self.input_shapes = [], [], []

        def predict_faces(self, video):
            self.times.append(video.times.copy())
            self.crop_means.append(float(video.crops.mean()))
            self.input_shapes.append(video.inputs.shape)
            windows = [WindowHR(0.0, 12.0, 72.0, 3.0, True)] * 5
            folds = {f"tscan_fold{i}": float(70 + i) for i in range(5)}
            return Result(72.0, "good", "", [], windows, fold_hr=folds, fold_count=5,
                          fold_agreement=5, fold_agreement_center=72.0, fold_agreement_hr=folds)

    crops = make_crops(np.full((390, 36, 36, 3), 120, dtype=np.uint8))
    source_before = np.stack([crop.rgb.copy() for crop in crops])
    model = Predictor()
    rows = compare_gamma.compare_crops(model, crops, reference=74.0)

    assert [row["gamma"] for row in rows] == [1.0, 0.8]
    assert model.input_shapes[0] == model.input_shapes[1] == (390, 6, 36, 36)
    assert np.array_equal(model.times[0], model.times[1])
    assert model.crop_means[0] == 120.0 and model.crop_means[1] > 120.0
    assert np.array_equal(np.stack([crop.rgb for crop in crops]), source_before)
    assert all(row["validated_hr_bpm"] == 72.0 for row in rows)
    assert all(row["reliable_fold_count"] == 5 for row in rows)
    assert all(row["fold_status"]["tscan_fold0"] == "reliable" for row in rows)
    assert rows[0]["ground_truth_metrics"]["mae_bpm"] == 2.0
    assert rows[0]["ground_truth_metrics"]["within_5_bpm_percent"] == 100.0
    assert set(compare_gamma.csv_row(rows[0])) == set(compare_gamma.CSV_FIELDS)
    compare_gamma.json.dumps(rows, allow_nan=False)
    with redirect_stdout(io.StringIO()) as output:
        compare_gamma.print_report(rows, compare_gamma.conclusion(rows, True), 74.0, "")
    assert "Validated" in output.getvalue() and "Conclusion:" in output.getvalue()


def test_live_gamma_ab_uses_same_raw_crops_and_validation_for_both_runs():
    times = even_times(60)
    raw = np.full((len(times), 36, 36, 3), [52, 104, 156], dtype=np.uint8)
    crops = make_crops(raw, times=times)
    originals = [crop.rgb.copy() for crop in crops]
    model = FakePredictor()
    engine = LiveEngine(FakeSource(times), model, measure_s=60, compare_gamma=True)
    measure_calls = []
    original_measure_capture = live.measure_capture

    def record_measure_capture(predictor_arg, crop_arg, duration_s, gamma=1.0):
        measure_calls.append((crop_arg, [crop.rgb.copy() for crop in crop_arg], gamma))
        return original_measure_capture(predictor_arg, crop_arg, duration_s, gamma)

    live.measure_capture = record_measure_capture
    try:
        engine._finish_measurement(crops)
    finally:
        live.measure_capture = original_measure_capture

    comparison = engine.view().comparison
    assert comparison is not None
    assert [call[2] for call in measure_calls] == [1.0, 0.8]
    assert measure_calls[0][0] is crops and measure_calls[1][0] is crops
    assert all(np.array_equal(before, passed)
               for before, passed in zip(originals, measure_calls[0][1]))
    assert all(np.array_equal(before, passed)
               for before, passed in zip(originals, measure_calls[1][1]))
    assert all(np.array_equal(before, crop.rgb) for before, crop in zip(originals, crops))
    assert model.calls == 2 and model.videos[0] is not model.videos[1]
    assert np.array_equal(model.videos[0].crops, raw)
    assert np.array_equal(model.videos[1].crops, pre.gamma_correct_crops(raw, 0.8))
    assert np.array_equal(model.videos[0].times, model.videos[1].times)
    assert np.array_equal(model.videos[0].segment, model.videos[1].segment)
    assert model.videos[0].fps == model.videos[1].fps
    assert comparison.gamma_off.measurement.validated_hr == 72.0
    assert comparison.gamma_on.measurement.validated_hr == 72.0
    engine.stop()


def test_live_gamma_ab_reports_unvalidated_prediction_and_inconclusive_result():
    class NotValidated(FakePredictor):
        def predict_faces(self, video):
            self.calls += 1
            names = [f"tscan_fold{i}" for i in range(5)]
            fold_hr = dict(zip(names, [70.0, 71.0, 72.0, 73.0, 74.0]))
            agreement_hr = fold_hr | {"tscan_fold4": 90.0}
            return Result(72.0, "low", "low signal quality", [],
                          [WindowHR(0.0, 12.0, 72.0, -3.0, False)] * 5,
                          fold_hr=fold_hr, fold_count=5, fold_agreement_center=72.0,
                          fold_agreement_hr=agreement_hr)

    crops = make_crops(np.full((1800, 36, 36, 3), 118, np.uint8), times=even_times(60))
    predictor = NotValidated()
    comparison = live.GammaComparison(live.measure_capture(predictor, crops, 60, gamma=1.0),
                                      live.measure_capture(predictor, crops, 60, gamma=0.8))
    view = live.View(capture_duration=60.0)
    live.show_comparison(view, comparison)

    assert comparison.gamma_off.measurement.predicted_hr == 71.5
    assert comparison.gamma_off.measurement.validated_hr is None
    assert live.gamma_comparison_conclusion(comparison).startswith("INCONCLUSIVE")
    assert live.gamma_comparison_differences(comparison)["validated_hr_bpm"] is None

    sys.path.insert(0, str(ROOT / "scripts"))
    import live_webcam  # noqa: E402

    rendered_text = []
    original_put = live_webcam.put
    live_webcam.put = lambda canvas, text, *args, **kwargs: rendered_text.append(text)
    try:
        live_webcam.draw(view)
    finally:
        live_webcam.put = original_put
    assert any(text.startswith("Predicted HR:") and "71.5 BPM" in text for text in rendered_text)
    assert any(text.startswith("Validated HR:") and "NOT VALIDATED" in text for text in rendered_text)
    assert any("LOW CONFIDENCE / NOT VALIDATED" in text for text in rendered_text)
    for fold in range(4):
        assert any(text.startswith(f"Fold {fold}:") and text.count("INCLUDED") == 2
                   for text in rendered_text)
    assert any(text.startswith("Fold 4:") and text.count("EXCLUDED") == 2 for text in rendered_text)
    assert any("INCONCLUSIVE" in text for text in rendered_text)


def test_reading_log_labels_gamma_comparison_runs():
    sys.path.insert(0, str(ROOT / "scripts"))
    import live_webcam  # noqa: E402

    reading = live.Reading(Result(None, "none", ""), [], np.zeros(0), 30.0, 60.0, 0.0, 1.0, True,
                           MeasurementPrediction(status="unavailable"),
                           live.LightingStatus("LOW LIGHT ENHANCEMENT", 32.0, 34.0, True, 0.8, 2.0, (8, 8)))
    with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as output:
        logger = live_webcam.ReadingLog(Path(folder))
        try:
            logger(reading, "Gamma OFF (1.0)")
        finally:
            logger.close()
        path = next(Path(folder).glob("*.csv"))
        with path.open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
    assert row["kind"] == "final Gamma OFF (1.0)"
    assert row["original_face_roi_brightness"] == "32.00"
    assert row["lighting_mode"] == "LOW LIGHT ENHANCEMENT"
    assert row["detector_enhancement_applied"] == "true"
    assert row["enhancement_gamma"] == "0.8" and row["clahe_clip_limit"] == "2"
    assert row["clahe_tile_grid_size_json"] == "[8,8]"
    assert "Original face ROI mean 32.0" in output.getvalue()


def test_crops_match_recorded_pipeline():
    if not VIDEO.exists():
        raise SkipTest(f"{VIDEO.name} is not there")
    boxes, times, shape = pre.read_faces(VIDEO)
    box, accepted, _ = pre.track_face(boxes, shape)
    recorded = pre.crop_faces(VIDEO, box)
    follower, crops, cap = FaceFollower(), [], cv2.VideoCapture(str(VIDEO))
    for t, b in zip(times, boxes):
        rgb = cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB)
        crops += follower.add(rgb, float(t), 0.0, b)[0]
    cap.release()
    crops += follower.finish()
    same = [np.array_equal(c.rgb, r) for c, r in zip(crops, recorded)]
    print(f"      {len(crops)} of {len(recorded)} frames cropped, {100 * np.mean(same):.2f}% identical, "
          f"face missed in {np.sum(~accepted)} frames")
    assert len(crops) == len(recorded) and np.mean(same) >= 0.99


def random_track(n: int, missed_share: float, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    centre = np.cumsum(rng.normal(0, 1.5, (n, 2)), axis=0) + [220, 120]
    size = 200 + 10 * np.sin(np.arange(n) / 40) + rng.normal(0, 3, n)
    boxes = [np.array([[x, y, s, s]]).astype(int) for (x, y), s in zip(centre, size)]
    for i in np.flatnonzero(rng.random(n) < missed_share):
        boxes[i] = NO_FACE
    boxes[50] = np.array([[10, 10, 60, 60], boxes[49][0] if len(boxes[49]) else FACE[0]])       # a second face
    return boxes


def test_tracking_matches_with_missed_frames():
    """Boxes only, no video: single missed frames, a second face and a moving head."""
    boxes = random_track(600, 0.1, seed=1)
    expected, accepted, missed = pre.track_face(boxes, SHAPE)
    follower, got, picture = FaceFollower(), [], np.zeros((*SHAPE, 3), np.uint8)
    for i, b in enumerate(boxes):
        got += follower.add(picture, i / FPS, 0.0, b)[0]
    got += follower.finish()
    skip = len(boxes) - len(got)                # frames before the first face are not cropped live
    centre = np.array([c.centre for c in got])
    side = np.array([pre.BOX_SCALE * c.width for c in got])
    error = np.abs(centre - side[:, None] / 2 - expected[skip:, :2]).max(axis=1)
    print(f"      box identical in {100 * np.mean(error < 1e-6):.1f}% of frames, largest difference {error.max():.2f} px")
    assert [c.accepted for c in got] == accepted[skip:].tolist()
    assert [c.missed for c in got] == missed[skip:].tolist()
    assert np.mean(error < 1e-6) > 0.9 and error.max() < 3


def test_skipped_detection_still_crops_every_frame():
    boxes = random_track(600, 0.0, seed=2)
    expected, _, _ = pre.track_face(boxes, SHAPE)
    follower, got, picture = FaceFollower(), [], np.zeros((*SHAPE, 3), np.uint8)
    for i, b in enumerate(boxes):
        got += follower.add(picture, i / FPS, 0.0, b if i % 4 == 0 else None)[0]
    got += follower.finish()
    centre = np.array([c.centre for c in got])
    difference = np.abs(centre - (expected[:, :2] + expected[:, 2:] / 2)).max()
    print(f"      detection on 1 of 4 frames: centre moves by {difference:.1f} px at most")
    assert len(got) == 600 and all(c.missed == 0 for c in got) and difference < 10


def test_slow_detection_skips_but_never_drops():
    """Detection slower than the camera: some detections are skipped, no frame is lost."""
    class Paced(FakeSource):
        paced = True

        def read(self, stop):
            stop.wait(1 / FPS)
            return super().read(stop)

    def slow(rgb):
        time.sleep(0.05)
        return FACE

    engine = run_engine(Paced(even_times(6)), detect=slow)
    assert engine.done.wait(20)
    engine.stop()
    s = engine.stats()
    print(f"      {s.crops} of {s.frames} frames cropped, detection skipped in {100 * s.skipped_share:.0f}%, "
          f"at most {s.max_waiting} waiting")
    assert s.crops == s.frames == 180 and s.skipped_share > 0.1 and s.max_waiting < 15


# ------------------------------------------------------------------ 2. and 3. heart rate
def check_pulse(bpm: float):
    reading = live.measure(predictor(), live.last_seconds(simulated_crops(bpm, 32, noise=6.0), live.WINDOW_S))
    r = reading.result
    print(f"      simulated {bpm:.0f} bpm: read {r.hr} ({r.confidence}), {reading.clear} of {len(r.windows)} clear, "
          f"{reading.calc_s:.1f} s")
    assert r.hr is not None and abs(r.hr - bpm) <= 3, (bpm, r.hr, r.reason)


def test_pulse_60():
    check_pulse(60)


def test_pulse_90():
    check_pulse(90)


def test_pulse_130():
    check_pulse(130)


def test_still_picture_gives_no_hr():
    r = live.measure(predictor(), simulated_crops(0, 30)).result
    assert r.hr is None and "never changes" in r.reason, (r.hr, r.reason)


def check_noise(name: str, make):
    for seed in range(2):
        r = live.measure(predictor(), make(seed)).result
        print(f"      {name}, seed {seed}: HR {r.hr}, {r.confidence}")
        assert r.confidence != "good", (seed, r.hr)


def test_noise_random_pixels_never_good():
    check_noise("random pixels", lambda seed: make_crops(
        np.random.default_rng(seed).integers(0, 256, (900, 36, 36, 3), dtype=np.uint8)))


def test_noise_on_a_still_face_never_good():
    check_noise("still face with camera noise", lambda seed: simulated_crops(0, 30, noise=20.0, seed=seed))


# ------------------------------------------------------------------ 4. frame times
def test_jitter_does_not_split_but_a_pause_does():
    rng, true = np.random.default_rng(0), even_times(30)
    late = true + rng.exponential(0.008, len(true))
    late[300:306] = late[306]                               # six frames delivered together, 0.2 s late
    late = np.maximum.accumulate(late) + np.arange(len(true)) * 1e-6
    assert pre.split_at_gaps(late).max() >= 1, "the test needs a late frame above the limit"
    smooth = live.smooth_times(late)
    assert pre.split_at_gaps(smooth).max() == 0 and (np.diff(smooth) > 0).all()
    assert np.abs(smooth - true - np.median(smooth - true)).max() < 0.02
    for pause in (0.2, 0.5, 2.0):
        broken = late.copy()
        broken[500:] += pause                               # frames were really lost here
        segments = pre.split_at_gaps(live.smooth_times(broken))
        assert segments.max() == 1 and abs(int(np.argmax(segments)) - 500) <= 2, pause
        start = live.unbroken_start(make_crops(np.zeros((900, 36, 36, 3), np.uint8), broken))
        assert abs(start - 500) <= 2


def test_camera_pause_restarts_the_20_seconds():
    times = np.r_[even_times(25), even_times(10, start=25.5)]
    engine = run_engine(FakeSource(times, hold=True))
    assert wait_for(lambda: engine.stats().crops >= len(times) - 15)
    view = engine.view()
    engine.stop()
    assert view.hr is None and view.countdown is not None and 9 < view.countdown < 12, view


# ------------------------------------------------------------------ 5. losing the face
def test_losing_the_face_clears_the_hr_and_measuring_restarts():
    gate = threading.Event()

    class Gated(FakeSource):
        def read(self, stop):
            if self.i == 750:                               # 25 s: wait until the HR has been seen
                gate.wait(20)
            return super().read(stop)

    seen = {"i": 0}

    def detect(rgb):
        seen["i"] += 1
        return NO_FACE if 750 <= seen["i"] < 800 else FACE      # 1.7 s without a face

    engine = run_engine(Gated(even_times(50), hold=True), detect=detect)
    assert wait_for(lambda: engine.view().hr == 72.0), engine.view()
    gate.set()
    assert wait_for(lambda: engine.view().hr is None), "the HR stayed after the face was lost"
    assert wait_for(lambda: engine.stats().crops > 1200)
    assert wait_for(lambda: engine.view().hr == 72.0), "measuring did not start again"
    engine.stop()


def test_short_loss_keeps_the_data():
    seen = {"i": 0}

    def detect(rgb):
        seen["i"] += 1
        return NO_FACE if 300 <= seen["i"] < 320 else FACE      # 0.7 s
    engine = run_engine(FakeSource(even_times(25)), detect=detect)
    assert engine.done.wait(20)
    assert engine.stats().crops == 750 and engine.view().hr == 72.0
    engine.stop()


# ------------------------------------------------------------------ 6. and 7. errors and stopping
def expect_error(engine: LiveEngine, text: str):
    assert wait_for(lambda: engine.view().error != ""), "no error was shown"
    view = engine.view()
    assert text in view.error and view.hr is None and view.level == "none", view
    assert engine.stop() == []
    assert engine.view().hr is None


def test_failing_threads_clear_the_hr_and_show_the_error():
    source = FakeSource(even_times(60), error_at=900)
    engine = run_engine(source)
    expect_error(engine, "test camera error")
    assert source.closed

    calls = {"n": 0}

    def broken_detector(rgb):
        calls["n"] += 1
        if calls["n"] > 900:
            raise RuntimeError("test detector error")
        return FACE
    expect_error(run_engine(FakeSource(even_times(60), hold=True), detect=broken_detector), "test detector error")

    source = FakeSource(even_times(25), hold=True)
    engine = run_engine(source, model=FakePredictor(error_after=1))
    assert wait_for(lambda: engine.view().hr == 72.0 or engine.view().error)
    expect_error(engine, "test error")
    assert source.closed


def test_threads_stop_and_the_camera_is_released():
    before = threading.active_count()
    source = FakeSource(even_times(25), hold=True)
    engine = run_engine(source)
    assert wait_for(lambda: engine.view().hr == 72.0)
    assert engine.stop() == [] and source.closed and threading.active_count() == before


def test_stopping_while_a_replay_is_being_opened():
    if not VIDEO.exists():
        raise SkipTest(f"{VIDEO.name} is not there")
    engine = LiveEngine(live.ReplaySource(VIDEO), FakePredictor(), detect=lambda rgb: FACE)
    engine.start()
    time.sleep(0.5)
    start = time.perf_counter()
    assert engine.stop() == [] and time.perf_counter() - start < 3


def test_stopping_during_a_long_calculation():
    source = FakeSource(even_times(31), hold=True, picture=lambda i: np.random.default_rng(i).integers(
        90, 130, (*SHAPE, 3), dtype=np.uint8))
    engine = run_engine(source, model=predictor())
    assert wait_for(lambda: engine.stats().crops > 800, 60)
    time.sleep(1.0)                                         # the five folds are now being calculated
    start = time.perf_counter()
    left = engine.stop()
    print(f"      stopped in {time.perf_counter() - start:.1f} s")
    assert left == [] and source.closed and not engine.view().error
    assert not any(f.model._forward_pre_hooks for f in predictor().folds)


# ------------------------------------------------------------------ what the window may show
def test_warnings_are_found():
    crops = make_crops(np.full((90, 36, 36, 3), 120, np.uint8))
    assert live.find_warnings(crops) == []
    moving = make_crops(np.full((90, 36, 36, 3), 120, np.uint8))
    for i, c in enumerate(moving):
        c.centre = (320.0 + 60 * np.sin(i / 10), 240.0)
    slow = make_crops(np.full((60, 36, 36, 3), 120, np.uint8), np.arange(60) / 18)
    assert live.find_warnings(moving) == ["movement"]
    assert live.find_warnings(make_crops(np.full((90, 36, 36, 3), 120, np.uint8), outside=0.3)) == ["edge"]
    assert live.find_warnings(make_crops(np.full((90, 36, 36, 3), 20, np.uint8))) == ["dark"]
    assert live.find_warnings(make_crops(np.full((90, 36, 36, 3), 240, np.uint8))) == ["bright"]
    assert live.find_warnings(slow) == ["low_fps"]


def test_capture_diagnostics_summarize_conditions_without_changing_crops():
    crops = make_crops(np.full((90, 36, 36, 3), 120, np.uint8))
    before = crops[0].rgb.copy()
    diagnostics = live.capture_diagnostics(crops)
    assert np.isclose(diagnostics["camera_fps"], FPS)
    assert diagnostics["face_detected_pct"] == 100.0
    assert diagnostics["detection_tested_pct"] == 100.0
    assert diagnostics["mean_luma"] == 120.0 and diagnostics["luma_variation"] == 0.0
    assert diagnostics["edge_crop_pct"] == 0.0 and diagnostics["max_face_movement"] == 0.0
    assert np.array_equal(crops[0].rgb, before)


def test_duplicate_timestamps_are_rejected_without_crashing_diagnostics():
    times = np.zeros(60)
    crops = make_crops(np.full((len(times), 36, 36, 3), 120, np.uint8), times=times)
    reading = live.measure_capture(FakePredictor(), crops, 60)
    assert reading.result.hr is None
    assert reading.fps == 0.0
    assert reading.measurement.status == "unavailable"
    assert "not increasing" in reading.measurement.reason


def test_no_green_hr_with_a_warning():
    """Amber on the screen, but the predictor's own answer stays as it was."""
    result = FakePredictor().predict_faces(live.build_face_video(make_crops(np.zeros((60, 36, 36, 3), np.uint8))))
    for name in live.WARNINGS:
        for used, now in (([name], []), ([], [name])):
            view = live.View()
            live.show_reading(view, live.Reading(result, used, np.zeros(0), 30, 30, 0, 1), now)
            assert view.level == "low" and view.hr == 72.0 and view.headline == live.WARNINGS[name][0]
            assert result.confidence == "good"
    view = live.View()
    live.show_reading(view, live.Reading(result, [], np.zeros(0), 30, 30, 0, 1), [])
    assert view.level == "good"


def test_movement_turns_the_hr_amber_in_the_engine():
    seen = {"i": 0}

    def detect(rgb):
        seen["i"] += 1
        return FACE + np.array([[int(60 * np.sin(seen["i"] / 10)), 0, 0, 0]])
    engine = run_engine(FakeSource(even_times(25), hold=True), detect=detect)
    assert wait_for(lambda: engine.view().hr is not None)
    view = engine.view()
    engine.stop()
    assert view.level == "low" and view.headline == "MOVEMENT, NOT RELIABLE"


def test_old_reading_is_removed():
    engine = run_engine(FakeSource(even_times(25), hold=True))
    assert wait_for(lambda: engine.view().hr == 72.0)
    engine.stop()
    assert engine.view().hr == 72.0
    engine._reading.data_end -= live.MAX_AGE_S
    assert engine.view().hr is None


def test_missed_updates_are_skipped():
    assert live.next_update(100.0, 101.0, 1.0) == 102.0
    assert live.next_update(100.0, 103.5, 3.5) == 104.0
    assert live.next_update(100.0, 106.2, 6.2) == 108.0


# ------------------------------------------------------------------ --measure
def test_measure_60_uses_all_60_seconds():
    """A face interruption restarts capture; inference then uses one uninterrupted 60-second recording."""
    class Slow(FakePredictor):
        def predict_faces(self, video):
            time.sleep(0.4)
            return super().predict_faces(video)

    seen = {"i": 0}

    def detect(rgb):
        seen["i"] += 1
        return NO_FACE if 1200 <= seen["i"] < 1260 else FACE
    model = Slow()
    engine = run_engine(FakeSource(even_times(110), hold=True), detect=detect, model=model, measure_s=60)
    waiting = wait_for(lambda: engine.view().headline == "Processing TS-CAN models", 60)
    assert waiting, "the message was not shown"
    assert wait_for(lambda: engine.view().is_final), engine.view()
    view = engine.view()
    engine.stop()
    assert view.hr == 72.0 and view.measurement.reliable
    assert view.windows == 5 and len(model.seconds) == 1
    assert 59.9 <= model.seconds[0] < 60.1
    assert len(model.videos[0].times) == 1800
    assert model.videos[0].inputs.shape == (1800, 6, 36, 36)
    assert np.unique(model.videos[0].segment).tolist() == [0]
    assert model.videos[0].inputs.shape[0] % 10 == 0
    assert view.measurement.fold_count == 5 and len(view.measurement.fold_hr) == 5
    assert view.measurement.valid_segments == 1


def test_buffer_length():
    for measure_s, low, high in ((None, 60.0, 60.1), (60, 60.0, 60.1)):
        engine = run_engine(FakeSource(even_times(75)), measure_s=measure_s)
        assert engine.done.wait(30)
        engine.stop()
        kept = engine._crops[-1].time - engine._crops[0].time
        assert low <= kept < high, kept
        if measure_s:
            assert len(engine._final_crops) == 1800
            captured = engine._final_crops[-1].time - engine._final_crops[0].time
            assert 59.9 <= captured < 60.0


def test_capture_uses_one_exact_60_second_timeline():
    crops = make_crops(np.full((1800, 36, 36, 3), 118, np.uint8), times=even_times(60))
    assert live.capture_error(crops, 60) == ""
    assert crops[0].time == 0.0 and crops[-1].time < 60.0
    assert len(crops) == 1800
    assert np.all(np.diff([crop.time for crop in crops]) > 0)


def test_camera_interruption_rejects_the_whole_measurement():
    times = np.delete(even_times(60), np.arange(300, 330))
    crops = make_crops(np.full((len(times), 36, 36, 3), 118, np.uint8), times=times)
    model = FakePredictor()
    reading = live.measure_capture(model, crops, 60)
    assert model.calls == 0
    assert reading.result.hr is None
    assert reading.measurement.status == "unavailable"
    assert "camera pause interrupted" in reading.measurement.reason


def test_camera_failure_stops_fixed_measurement_without_inference():
    model = FakePredictor()
    source = FakeSource(even_times(60), error_at=900)
    engine = run_engine(source, model=model, measure_s=60)
    assert engine.done.wait(30)
    view = engine.view()
    engine.stop()
    assert view.error == "test camera error" and view.headline == "STOPPED"
    assert not view.is_final and model.calls == 0
    assert source.closed


def test_quality_rejection_displays_unvalidated_five_fold_median():
    class Rejected(FakePredictor):
        def predict_faces(self, video):
            self.calls += 1
            self.seconds.append(video.seconds)
            self.videos.append(video)
            names = [f"tscan_fold{i}" for i in range(5)]
            fold_hr = dict(zip(names, [84.0, 85.2, 86.2, 86.2, 88.0]))
            fold_agreement_hr = dict(zip(names, [84.0, 85.2, 86.2, 86.2, 104.0]))
            return Result(72.0, "low", "Only 10 of 24 internal windows passed.", [],
                          [WindowHR(0.0, 12.0, 85.2, -4.0, False)],
                          fold_hr=fold_hr, fold_count=5, fold_agreement=4, fold_agreement_center=85.2,
                          fold_agreement_hr=fold_agreement_hr)

    crops = make_crops(np.full((1800, 36, 36, 3), 118, np.uint8), times=even_times(60))
    reading = live.measure_capture(Rejected(), crops, 60)
    assert reading.final and reading.result.hr == 85.7
    assert reading.result.confidence == "low"
    assert reading.measurement.status == "unreliable"
    assert reading.measurement.fold_count == 5 and len(reading.measurement.fold_hr) == 5
    assert reading.measurement.quality_db is None
    assert reading.measurement.predicted_hr == 85.7
    assert reading.measurement.validated_hr is None
    assert reading.measurement.quality_status == "Low Confidence / Not Validated"
    assert reading.measurement.prediction_status == "complete"
    assert reading.measurement.reliable_fold_count == 4
    assert reading.measurement.included_folds == [f"tscan_fold{i}" for i in range(4)]
    assert reading.result.fold_hr["tscan_fold4"] == 88.0
    assert reading.result.fold_agreement_hr["tscan_fold4"] == 104.0
    assert reading.measurement.excluded_folds["tscan_fold4"] == (
        "outside existing ±6 BPM agreement tolerance around 85.2 BPM")
    assert np.isclose(reading.measurement.fold_mean_hr, np.mean([84.0, 85.2, 86.2, 86.2]))
    assert reading.measurement.fold_median_hr == 85.7
    assert np.isclose(reading.measurement.fold_std_hr, np.std([84.0, 85.2, 86.2, 86.2]))
    assert reading.measurement.fold_agreement == 4
    assert "Only 10 of 24 internal windows passed." in reading.result.reason

    view = live.View(capture_duration=60.0)
    live.show_reading(view, reading, [])
    assert view.hr == 85.7 and view.level == "low"

    sys.path.insert(0, str(ROOT / "scripts"))
    import live_webcam  # noqa: E402

    rendered_text = []
    original_put = live_webcam.put
    live_webcam.put = lambda canvas, text, *args, **kwargs: rendered_text.append(text)
    try:
        canvas = live_webcam.draw(view)
    finally:
        live_webcam.put = original_put
    assert canvas.shape == (650, 1020, 3)
    assert "Predicted HR (median of reliable folds)" in rendered_text
    assert "Quality: Low Confidence / Not Validated" in rendered_text
    assert any(text.startswith("Validated HR: --") for text in rendered_text)
    assert "Reliable folds: 4/5" in rendered_text
    assert any("tscan_fold4" in text and "EXCLUDED" in text for text in rendered_text)

    output = io.StringIO()
    with tempfile.TemporaryDirectory() as folder, redirect_stdout(output):
        logger = live_webcam.ReadingLog(Path(folder))
        try:
            logger(reading)
        finally:
            logger.close()
        path = next(Path(folder).glob("*.csv"))
        with path.open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
    assert "Predicted HR 85.7 BPM (median of reliable folds)" in output.getvalue()
    assert "Validated HR --" in output.getvalue()
    assert "Quality: Low Confidence / Not Validated" in output.getvalue()
    assert row["predicted_hr_bpm"] == "85.7" and row["validated_hr_bpm"] == ""
    assert row["quality_status"] == "Low Confidence / Not Validated"
    assert row["prediction_status"] == "complete"
    assert row["reliable_fold_count"] == "4"
    assert "tscan_fold4" in row["excluded_folds_json"]


def test_fewer_than_existing_majority_of_reliable_folds_produces_no_final_hr():
    folds = {f"tscan_fold{i}": float(value)
             for i, value in enumerate((80.0, 81.0, 100.0, 110.0, 120.0))}
    result = Result(None, "none", "the models disagree (only 2 of 5 are near the same HR)", [],
                    [WindowHR(0.0, 12.0, 80.0, 3.0, True)] * 5,
                    fold_hr=folds, fold_count=5, fold_agreement=2, fold_agreement_center=80.0,
                    fold_agreement_hr=folds)

    class TwoReliableFolds(FakePredictor):
        def predict_faces(self, video):
            self.calls += 1
            self.seconds.append(video.seconds)
            return result

    crops = make_crops(np.full((1800, 36, 36, 3), 118, np.uint8), times=even_times(60))
    reading = live.measure_capture(TwoReliableFolds(), crops, 60)
    assert reading.result.hr is None
    assert reading.measurement.predicted_hr is None and reading.measurement.validated_hr is None
    assert reading.measurement.prediction_status == "insufficient_reliable_folds"
    assert reading.measurement.reliable_fold_count == 2
    assert reading.measurement.included_folds == ["tscan_fold0", "tscan_fold1"]
    assert len(reading.measurement.excluded_folds) == 3
    assert reading.measurement.fold_mean_hr == 80.5 and reading.measurement.fold_median_hr == 80.5
    assert "at least 3 are required" in reading.measurement.reason


def test_invalid_or_missing_fold_predictions_are_not_aggregated():
    class InvalidFolds(FakePredictor):
        def __init__(self, fold_hr):
            super().__init__()
            self.fold_hr = fold_hr

        def predict_faces(self, video):
            self.calls += 1
            self.seconds.append(video.seconds)
            self.videos.append(video)
            return Result(72.0, "good", "", [],
                          [WindowHR(0.0, 12.0, 72.0, 3.0, True)] * 5,
                          fold_hr=self.fold_hr, fold_count=5, fold_agreement_center=82.0,
                          fold_agreement_hr=self.fold_hr)

    crops = make_crops(np.full((1800, 36, 36, 3), 118, np.uint8), times=even_times(60))
    valid = {f"tscan_fold{i}": 80.0 + i for i in range(5)}
    for bad_value in (None, np.nan, np.inf, 0.0, -1.0):
        folds = valid | {"tscan_fold2": bad_value}
        reading = live.measure_capture(InvalidFolds(folds), crops, 60)
        assert reading.result.hr is None
        assert reading.measurement.predicted_hr is None
        assert reading.measurement.validated_hr is None
        assert reading.measurement.prediction_status == "incomplete"
        assert reading.measurement.fold_valid_count == 4
        assert "tscan_fold2" in reading.measurement.reason

    missing = valid.copy()
    del missing["tscan_fold2"]
    reading = live.measure_capture(InvalidFolds(missing), crops, 60)
    assert reading.result.hr is None and reading.measurement.predicted_hr is None
    assert reading.measurement.prediction_status == "incomplete"
    assert reading.measurement.fold_valid_count == 4
    assert "missing tscan_fold2" in reading.measurement.reason


def test_insufficient_frames_do_not_reach_predictor():
    crops = make_crops(np.full((30, 36, 36, 3), 118, np.uint8), times=even_times(1))
    model = FakePredictor()
    reading = live.measure_capture(model, crops, 60)
    assert model.calls == 0
    assert reading.result.hr is None
    assert reading.measurement.status == "unavailable"
    assert "fewer than 12 seconds" in reading.measurement.reason


def test_one_capture_returns_five_fold_median_and_statistics():
    crops = make_crops(np.full((1800, 36, 36, 3), 118, np.uint8), times=even_times(60))
    model = FakePredictor()
    reading = live.measure_capture(model, crops, 60)
    measurement = reading.measurement
    assert model.calls == 1 and 59.9 <= model.seconds[0] < 60.1
    assert reading.final and reading.result.hr == 72.0 and reading.result.confidence == "good"
    assert measurement.predicted_hr == 72.0 and measurement.validated_hr == 72.0 and measurement.reliable
    assert measurement.reliable_fold_count == 5
    assert list(measurement.fold_hr) == [f"tscan_fold{i}" for i in range(5)]
    assert measurement.fold_mean_hr == 72.0 and measurement.fold_median_hr == 72.0
    assert np.isclose(measurement.fold_std_hr, np.std([70, 71, 72, 73, 74]))
    assert (measurement.fold_agreement, measurement.fold_count, measurement.fold_agreement_center) == (5, 5, 72.0)
    assert measurement.valid_segments == 1


def test_predictor_runs_five_folds_in_180_frame_chunks_for_one_capture():
    import torch
    from rppg.inference.predictor import Fold

    class CountingModel(torch.nn.Module):
        frame_depth = 10

        def __init__(self, scale):
            super().__init__()
            self.scale, self.chunk_sizes = scale, []

        def forward(self, inputs):
            self.chunk_sizes.append(len(inputs))
            assert len(inputs) <= 180 and len(inputs) % self.frame_depth == 0
            return inputs[:, 0].mean(dim=(1, 2)).unsqueeze(-1) * self.scale

    class CountingPredictor(HeartRatePredictor):
        calls = 0

        def predict_faces(self, video):
            self.calls += 1
            return super().predict_faces(video)

    folds = [Fold(f"tscan_fold{i}", i, CountingModel(1.0 + i / 10), []) for i in range(5)]
    model = CountingPredictor(folds)
    times = even_times(60)
    levels = np.rint(118 + 8 * np.sin(2 * np.pi * 90 / 60 * times)).clip(0, 255).astype(np.uint8)
    rgb = np.broadcast_to(levels[:, None, None, None], (len(times), 36, 36, 3)).copy()
    crops = make_crops(rgb, times=times)
    reading = live.measure_capture(model, crops, 60)
    assert model.calls == 1
    assert [fold.model.chunk_sizes for fold in folds] == [[180] * 10 for _ in folds]
    assert len(reading.measurement.fold_hr) == 5
    assert len(reading.result.fold_agreement_hr) == 5
    assert reading.measurement.reliable_fold_count == 5


def test_final_result_panel_renders_single_measurement_diagnostics():
    sys.path.insert(0, str(ROOT / "scripts"))
    import live_webcam  # noqa: E402

    view = live.View(hr=88.0, level="low", is_final=True, capture_duration=60.0,
                     capture_elapsed=60.0, fps=29.9,
                     measurement=MeasurementPrediction(
                         predicted_hr=88.0, validated_hr=88.0, confidence="good",
                         quality_db=5.3, reliable=True, status="reliable",
                         prediction_status="complete", fold_valid_count=5, reliable_fold_count=5,
                         included_folds=[f"tscan_fold{fold}" for fold in range(5)],
                         reason="A long diagnostic reason that must be clipped so it does not overlap",
                         fold_hr={f"tscan_fold{fold}": 88.0 + fold for fold in range(5)},
                         fold_mean_hr=90.0, fold_median_hr=90.0, fold_std_hr=1.4,
                         fold_agreement=5, fold_count=5, fold_agreement_center=90.0,
                         valid_segments=1, camera_fps=29.9, face_detected_pct=90.0,
                         detection_tested_pct=75.0, mean_luma=118.0, luma_variation=1.2,
                         edge_crop_pct=3.0, max_face_movement=0.04))
    canvas = live_webcam.draw(view)
    assert canvas.shape == (650, 1020, 3)
    assert canvas.dtype == np.uint8
    reading = live.Reading(Result(88.0, "good", "", [], []), [], np.zeros(0),
                           29.9, 60.0, 0.0, 1.0, True, view.measurement)
    with tempfile.TemporaryDirectory() as folder:
        logger = live_webcam.ReadingLog(Path(folder))
        try:
            logger(reading)
        finally:
            logger.close()
        path = next(Path(folder).glob("*.csv"))
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 1
        assert rows[0]["kind"] == "final" and rows[0]["valid_segments"] == "1"
        assert rows[0]["predicted_hr_bpm"] == "88.0" and rows[0]["validated_hr_bpm"] == "88.0"
        assert rows[0]["quality_status"] == "Reliable" and rows[0]["prediction_status"] == "complete"
        assert rows[0]["reliable_fold_count"] == "5"
        assert "tscan_fold4" in rows[0]["fold_predictions_json"]


def test_measure_cli_and_progress_show_one_continuous_capture():
    sys.path.insert(0, str(ROOT / "scripts"))
    import live_webcam  # noqa: E402

    assert live_webcam.measure_seconds("30") == 30.0
    assert live_webcam.measure_seconds("60") == 60.0
    assert live_webcam.gamma_value("0.8") == 0.8
    assert live_webcam.gamma_value("1.0") == 1.0
    for value in ("0", "-0.5", "nan"):
        try:
            live_webcam.gamma_value(value)
        except argparse.ArgumentTypeError:
            pass
        else:
            raise AssertionError(f"--gamma {value} should be rejected")
    for value in ("20", "40"):
        try:
            live_webcam.measure_seconds(value)
        except argparse.ArgumentTypeError:
            pass
        else:
            raise AssertionError(f"--measure {value} should not align to 30-second windows")

    engine = LiveEngine(FakeSource(even_times(40)), FakePredictor(), measure_s=60)
    engine._crops = make_crops(np.full((1200, 36, 36, 3), 118, np.uint8), times=even_times(40))
    view = engine.view()
    assert view.capture_duration == 60.0
    assert view.headline == "Capturing continuous 60-second measurement"
    assert 39.9 <= view.capture_elapsed < 40
    assert view.measurement.status == "capturing"
    engine._final_crops = engine._crops
    processing = engine.view()
    assert processing.headline == "Processing TS-CAN models"


def test_early_source_end_does_not_claim_a_complete_measurement():
    model = FakePredictor()
    engine = run_engine(FakeSource(even_times(30)), model=model, measure_s=60)
    assert engine.done.wait(30)
    view = engine.view()
    engine.stop()
    assert view.is_final and view.hr is None and view.headline == "Unable to measure"
    assert 29.0 < view.capture_elapsed < 30.0
    assert "Unable to measure" in view.messages[0]
    assert view.measurement.status == "unavailable"
    assert "capture ended before 60 seconds" in view.measurement.reason
    assert model.calls == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[""], help="parts of test names")
    only = ap.parse_args().only
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v) and any(o in k for o in only)]
    failed = skipped = 0
    for name, fn in tests:
        start = time.perf_counter()
        try:
            fn()
            print(f"PASS  {name} ({time.perf_counter() - start:.1f} s)", flush=True)
        except SkipTest as e:
            skipped += 1
            print(f"SKIP  {name}: {e}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e!r}", flush=True)
    print(f"\n{len(tests) - failed - skipped}/{len(tests)} passed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
