"""Checks of the webcam measurement and the final HR rule, with simulated frames and no camera. Runs without pytest:

    python tests/test_live.py                   everything
    python tests/test_live.py --only final      only tests whose name contains "final"

Simulated pulses show that the code does what it should, not how accurate it is on people. No saved video is used.
"""
from __future__ import annotations

import argparse
import builtins
import contextlib
import csv
import functools
import io
import itertools
import json
import re
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import live_webcam_shift5 as program  # noqa: E402
import summarize_results as summary  # noqa: E402
from rppg.inference import live  # noqa: E402
from rppg.inference import preprocess as pre  # noqa: E402
from rppg.inference import records  # noqa: E402
from rppg.inference import video as video_output  # noqa: E402
from rppg.inference import window as gui  # noqa: E402
from rppg.inference.final_hr import FinalHR, FoldReading, final_hr, fold_reading, largest_group  # noqa: E402
from rppg.inference.live import Crop, FaceFollower, Frame, LiveError, MeasureEngine, Reading  # noqa: E402
from rppg.inference.postprocess import WindowHR, window_hrs  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, Result, load_folds  # noqa: E402

FPS = 30.0
SHAPE = (480, 640)                              # height, width
FACE = np.array([[220, 120, 200, 200]])         # x, y, width, height
NO_FACE = np.zeros((0, 4), int)
PREDICTOR = None


# ------------------------------------------------------------------ helpers
def predictor() -> HeartRatePredictor:
    """The five real folds."""
    global PREDICTOR
    if PREDICTOR is None:
        PREDICTOR = HeartRatePredictor(load_folds(ROOT / "checkpoints"))
    return PREDICTOR


class FakeModels(HeartRatePredictor):
    """Five simulated folds. Everything after the models (scaling, windows, HR rule) is the real code."""

    def __init__(self, bpm=(72,) * 5, noise=(0.3,) * 5):
        model = torch.nn.Identity()
        model.frame_depth = 10
        super().__init__([SimpleNamespace(name=f"fake{k}", number=k, model=model) for k in range(5)])
        self.bpm, self.noise, self.calls = bpm, noise, 0

    def predict_faces(self, video, recorded_s=None):
        self.calls += 1
        return super().predict_faces(video, recorded_s)

    def model_output(self, inputs):
        t, rng = np.arange(len(inputs)) / FPS, np.random.default_rng(0)
        return np.stack([np.cos(2 * np.pi * b / 60 * t) + n * rng.standard_normal(len(t))
                         for b, n in zip(self.bpm, self.noise)])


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


def even_times(seconds: float, start: float = 0.0) -> np.ndarray:
    return start + np.arange(int(seconds * FPS)) / FPS


def wait_for(condition, timeout_s: float = 20.0) -> bool:
    end = time.perf_counter() + timeout_s
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def run_measurement(source, seconds=60.0, detect=lambda rgb: FACE, model=None) -> MeasureEngine:
    engine = MeasureEngine(source, model or FakeModels(), seconds, detect=detect)
    engine.start()
    return engine


def finished(engine: MeasureEngine, timeout_s: float = 120.0) -> Reading:
    assert engine.done.wait(timeout_s), engine.view()
    view = engine.view()
    assert not view.error and view.phase == "done", view.error
    return view.final


def missing(first_s: float, last_s: float):
    """A detector that finds no face between two times."""
    seen = {"i": -1}

    def detect(rgb):
        seen["i"] += 1
        return NO_FACE if first_s <= seen["i"] / FPS < last_s else FACE
    return detect


def small_pictures(bpm: float, noise: float):
    """640x480 pictures, enlarged from 64x48, with a simulated pulse. Noise is new in every frame."""
    still = cv2.GaussianBlur(np.random.default_rng(0).integers(60, 220, (48, 64, 3), dtype=np.uint8), (9, 9), 3)

    def picture(i: int) -> np.ndarray:
        beat = np.sin(2 * np.pi * bpm / 60 * i / FPS) * np.array([0.006, 0.012, 0.005]) if bpm else 0.0
        small = still * (1 + beat) + np.random.default_rng(i).normal(0, noise, still.shape)
        return cv2.resize(np.clip(np.rint(small), 0, 255).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
    return picture


def make_crops(rgb: np.ndarray, times=None, **changes) -> list[Crop]:
    times = np.arange(len(rgb)) / FPS if times is None else times
    base = dict(accepted=True, tested=True, missed=0, centre=(320.0, 240.0), width=200.0, outside=0.0,
                frame_size=(640, 480)) | changes
    return [Crop(r, float(t), 0.0, **base) for r, t in zip(rgb, times)]


def drawn_face() -> tuple[np.ndarray, np.ndarray]:
    """(BGR picture, skin mask) of a drawing that the face detector accepts. No real person."""
    im, skin, x, y = np.full((*SHAPE, 3), (95, 105, 115), np.uint8), np.zeros(SHAPE, np.uint8), 320, 240

    def oval(centre, axes, rgb, start=0, end=360):
        cv2.ellipse(im, centre, axes, 0, start, end, rgb, -1, cv2.LINE_AA)
    oval((x, y), (95, 125), (205, 160, 135))
    cv2.ellipse(skin, (x, y), (95, 125), 0, 0, 360, 1, -1)
    oval((x, y - 100), (98, 50), (50, 35, 30), 180, 360)
    cv2.ellipse(skin, (x, y - 100), (98, 50), 0, 180, 360, 0, -1)
    for e in (x - 38, x + 38):
        oval((e, y - 28), (26, 15), (140, 100, 85))
        oval((e, y - 25), (16, 8), (235, 235, 235))
        cv2.circle(im, (e, y - 25), 7, (40, 25, 20), -1, cv2.LINE_AA)
        oval((e, y - 48), (24, 5), (60, 40, 35))
    oval((x, y + 15), (9, 24), (225, 182, 158))
    oval((x, y + 38), (17, 6), (150, 105, 90))
    oval((x, y + 68), (34, 9), (160, 75, 75))
    return cv2.GaussianBlur(im, (7, 7), 0)[:, :, ::-1], skin[..., None].astype(np.float32)


def simulated_crops(bpm: float, seconds: float, noise: float = 0.0, seed: int = 0) -> list[Crop]:
    """A drawn face whose skin colour changes with a simulated pulse, through the live tracker."""
    (face, skin), rng = drawn_face(), np.random.default_rng(seed)
    face = face.astype(np.float32)
    detector = pre.load_detector()
    boxes = pre.detect_faces(detector, cv2.cvtColor(face.astype(np.uint8), cv2.COLOR_BGR2RGB))
    assert len(boxes), "the detector finds no face in the drawing"
    strength = np.array([0.006, 0.012, 0.005], np.float32)      # blue, green, red: green changes most
    # one large noise picture, moved to a new place for every frame: much faster than new noise each time
    pool = rng.normal(0, noise, (SHAPE[0] + 64, SHAPE[1] + 64, 3)).astype(np.float32)
    follower, crops = FaceFollower(), []
    for t in even_times(seconds):
        phase = 2 * np.pi * bpm / 60 * t
        beat = np.sin(phase) + 0.3 * np.sin(2 * phase + 0.9) if bpm else 0.0
        y, x = rng.integers(0, 64, 2)
        picture = face * (1 + skin * strength * beat) + pool[y:y + SHAPE[0], x:x + SHAPE[1]]
        rgb = np.clip(np.rint(picture), 0, 255).astype(np.uint8)[:, :, ::-1]
        crops += follower.add(np.ascontiguousarray(rgb), float(t), 0.0, boxes)[0]
    return crops + follower.finish()


def pulse_crops(times: np.ndarray, noise: float = 4.0) -> list[Crop]:
    """Small smooth pictures with a 75 bpm colour change. Made by the computer, no video needed."""
    rng = np.random.default_rng(0)
    still = cv2.GaussianBlur(rng.integers(60, 220, (36, 36, 3), dtype=np.uint8), (9, 9), 3).astype(np.float32)
    beat = np.sin(2 * np.pi * 75 / 60 * times)[:, None, None, None] * np.array([0.005, 0.012, 0.006])
    rgb = still * (1 + beat) + rng.normal(0, noise, (len(times), 36, 36, 3))
    return make_crops(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), times)


# ------------------------------------------------------------------ frames, tracking, times
def test_crops_match_recorded_pipeline():
    """The same boxes and pictures through the video code (reading a generated file) and the webcam code."""
    boxes, rng = random_track(200, 0.05, seed=3), np.random.default_rng(0)
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as folder:
        path = Path(folder) / "generated.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (640, 480))
        for i in range(200):
            small = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
            writer.write(cv2.resize(small, (640, 480)))
        writer.release()
        box, _, _ = pre.track_face(boxes, SHAPE)
        recorded = pre.crop_faces(path, box)
        follower, crops, cap = FaceFollower(), [], cv2.VideoCapture(str(path))
        for i, b in enumerate(boxes):
            crops += follower.add(cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB), i / FPS, 0.0, b)[0]
        cap.release()
    crops += follower.finish()
    same = [np.array_equal(c.rgb, r) for c, r in zip(crops, recorded[len(recorded) - len(crops):])]
    print(f"      {len(crops)} of {len(recorded)} frames cropped, {100 * np.mean(same):.1f}% identical")
    assert len(crops) >= 199 and np.mean(same) >= 0.9          # a missed frame next to the 15-frame border may differ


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

    engine = run_measurement(Paced(even_times(6), hold=True), detect=slow)
    assert wait_for(lambda: engine.stats().crops >= 165)
    engine.stop()
    s = engine.stats()
    print(f"      {s.crops} of {s.frames} frames cropped, detection skipped in {100 * s.skipped_share:.0f}%, "
          f"at most {s.max_waiting} waiting")
    assert s.frames == 180 and s.crops >= 165 and s.skipped_share > 0.2 and s.max_waiting < 15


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


# ------------------------------------------------------------------ simulated pulses with the real folds
def check_pulse(bpm: float):
    r = live.measure(predictor(), simulated_crops(bpm, 32, noise=6.0), 32.0)
    print(f"      simulated {bpm:.0f} bpm: read {r.hr} ({r.confidence}), folds {[f.hr for f in r.result.folds]}, {r.calc_s:.1f} s")
    assert r.hr is not None and abs(r.hr - bpm) <= 3, (bpm, r.hr, r.result.reason)


def test_pulse_60():
    check_pulse(60)


def test_pulse_90():
    check_pulse(90)


def test_pulse_130():
    check_pulse(130)


def test_still_picture_gives_no_hr():
    r = live.measure(predictor(), simulated_crops(0, 30), 30.0).result
    assert r.hr is None and "never changes" in r.reason, (r.hr, r.reason)


def check_noise(name: str, make):
    for seed in range(2):
        r = live.measure(predictor(), make(seed), 30.0).result
        print(f"      {name}, seed {seed}: HR {r.hr}, {r.confidence}")
        assert r.confidence != "good", (seed, r.hr)


def test_noise_random_pixels_never_good():
    check_noise("random pixels", lambda seed: make_crops(
        np.random.default_rng(seed).integers(0, 256, (900, 36, 36, 3), dtype=np.uint8)))


def test_noise_on_a_still_face_never_good():
    check_noise("still face with camera noise", lambda seed: simulated_crops(0, 30, noise=20.0, seed=seed))


# ------------------------------------------------------------------ errors, stopping, warnings
def expect_error(engine: MeasureEngine, text: str):
    assert wait_for(lambda: engine.view().error != "", 60), "no error was shown"
    view = engine.view()
    assert text in view.error and view.final is None, view
    assert engine.stop() == [] and engine.done.is_set()
    shown = screen_text(view)
    assert "NO FINAL HR" in shown and "FINAL RESULT" not in shown


def test_failing_threads_show_the_error_and_no_hr():
    source = FakeSource(even_times(65), error_at=900)
    expect_error(run_measurement(source), "test camera error")
    assert source.closed
    calls = {"n": 0}

    def broken_detector(rgb):
        calls["n"] += 1
        if calls["n"] > 900:
            raise RuntimeError("test detector error")
        return FACE
    expect_error(run_measurement(FakeSource(even_times(65), hold=True), detect=broken_detector), "test detector error")

    class Broken(FakeModels):
        def model_output(self, inputs):
            raise ValueError("test model error")
    source = FakeSource(even_times(25))
    expect_error(run_measurement(source, 20.0, model=Broken()), "test model error")
    assert source.closed


def test_threads_stop_and_the_camera_is_released():
    before = threading.active_count()
    source = FakeSource(even_times(25))
    engine = run_measurement(source, 20.0)
    assert finished(engine).hr == 72.0
    assert engine.stop() == [] and source.closed and threading.active_count() == before


def test_stopping_during_a_long_calculation():
    source = FakeSource(even_times(25), small_pictures(75, 4.0))
    engine = run_measurement(source, 20.0, model=predictor())
    assert wait_for(engine._ended.is_set, 60)
    time.sleep(1.0)                                         # the five folds are now being calculated
    start = time.perf_counter()
    left = engine.stop()
    print(f"      stopped in {time.perf_counter() - start:.1f} s")
    assert left == [] and source.closed and not engine.view().error and engine.view().final is None
    assert engine.unfinished() == "Closed before the calculation was finished. No final HR."
    assert not any(f.model._forward_pre_hooks for f in predictor().folds)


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


# ------------------------------------------------------------------ one continuous measurement
def test_measurement_60_seconds_two_passes_and_the_median_of_the_folds():
    """The real folds on 60 s of simulated pictures."""
    model, calls, videos = predictor(), [], []
    source = FakeSource(even_times(65), small_pictures(75, 4.0))

    class Spy(HeartRatePredictor):
        def predict_faces(self, video, recorded_s=None):
            videos.append(video)
            return super().predict_faces(video, recorded_s)
    engine = MeasureEngine(source, Spy(model.folds), detect=lambda rgb: FACE)
    hooks = [f.model.register_forward_pre_hook(
        lambda _, x, k=f.number: calls.append((k, x[0].numpy().copy(), engine._ended.is_set()))) for f in model.folds]
    engine.start()
    recording = 0
    while not engine._ended.is_set() and not engine.done.is_set():
        view = engine.view()
        if view.phase == "recording":
            recording += 1
            assert view.final is None
        time.sleep(0.02)
    final = finished(engine, 300)
    engine.stop()
    for h in hooks:
        h.remove()
    assert recording > 10 and len(videos) == 1, "one recording, one calculation"
    assert all(ended for *_, ended in calls), "a model ran while recording"
    assert source.closed and 1801 <= source.i <= 1810
    video, r = videos[0], final.result
    assert len(video.times) == 1801 and video.times[0] == 0.0 and abs(video.times[-1] - 60.0) < 0.01
    # every fold: frames 0 to 1800, then 5 to 1795, and nothing else
    for k in range(5):
        seen = np.concatenate([x for fold, x, _ in calls if fold == k])
        assert np.array_equal(seen, np.concatenate([video.inputs[:1800], video.inputs[5:1795]])), k
    # every fold's HR from its own wave, then the median of the folds that agree
    out, t = r.outputs[0], r.parts[0][0]
    assert out.shape == (5, 1800) and np.allclose(r.parts[0][1], np.mean([o / o.std() for o in out], axis=0), atol=1e-5)
    own = [window_hrs(o / o.std(), t) for o in out]
    clear = [[w.hr for w in ws if w.quality_db >= 0] for ws in own]
    hrs = [float(np.median(c if 2 * len(c) >= len(ws) else [w.hr for w in ws])) for c, ws in zip(clear, own)]
    assert [f.hr for f in r.folds] == hrs and max(hrs) - min(hrs) <= 6
    assert r.final.used == [0, 1, 2, 3, 4] and final.hr == np.median(hrs) and abs(final.hr - 75) < 2
    assert final.confidence == "good" and r.usable_s == 60.0
    print(f"      {final.hr} bpm, {final.confidence}, folds {hrs}, {final.calc_s:.1f} s")


def test_measurement_weak_signal_gives_no_hr():
    engine = run_measurement(FakeSource(even_times(25), small_pictures(0, 40.0)), 20.0, model=predictor())
    final, view = finished(engine), engine.view()
    engine.stop()
    agree, shown = final.result.final.agree, screen_text(view)
    print(f"      {final.hr} ({final.confidence}), {agree} folds agree, {final.result.quality_db:.2f} dB: {final.result.reason}")
    assert final.result.quality_db < -3 and final.hr is None and final.confidence == "rejected"
    assert "Can't measure: pulse signal too weak" in shown and not any("CONFIDENCE" in t for t in shown)


def test_measurement_too_few_frames():
    engine = run_measurement(FakeSource(even_times(25)), 20.0, detect=missing(3, 99), model=predictor())
    final = finished(engine)
    engine.stop()
    assert final.hr is None and "12 seconds" in final.result.reason and final.result.usable_s == 0.0


def test_measurement_missing_face_is_not_joined_and_never_green():
    model = FakeModels()
    engine = run_measurement(FakeSource(even_times(65)), detect=missing(20, 52), model=model)
    final, view = finished(engine), engine.view()
    engine.stop()
    print(f"      {final.result.reason}")
    assert final.warnings == [], "the time without a face is not a slow camera"
    assert model.calls == 1 and final.recorded_s == 60.0 and 19 <= final.result.usable_s < 21     # the last 8 s are too short
    assert final.hr == 72.0 and final.confidence == "low" and "of 60 s were usable" in final.result.reason
    shown = screen_text(view)
    assert "LOW CONFIDENCE" in shown and final.result.reason in " ".join(shown)
    assert has_colour(view, gui.AMBER) and not has_colour(view, gui.GREEN)


def test_measurement_short_gap_keeps_the_rest():
    engine = run_measurement(FakeSource(even_times(65)), detect=missing(25, 28))
    final, view = finished(engine), engine.view()
    engine.stop()
    assert 55 < final.result.usable_s < 58 and final.confidence == "good" and has_colour(view, gui.GREEN)


def test_measurement_camera_pause_is_not_joined():
    engine = run_measurement(FakeSource(np.r_[even_times(25), even_times(40, start=30)]))
    r = finished(engine).result
    engine.stop()
    parts = [(t[0], t[-1]) for t, _ in r.parts]
    assert len(parts) == 2 and parts[0][1] < 25 and parts[1][0] >= 30, parts
    assert 54 < r.usable_s < 56 and all(np.all(np.diff(t) > 0) for t, _ in r.parts)


def test_measurement_warning_turns_the_final_hr_amber():
    seen = {"i": 0}

    def detect(rgb):
        seen["i"] += 1
        return FACE + np.array([[int(60 * np.sin(seen["i"] / 10)), 0, 0, 0]])
    engine = run_measurement(FakeSource(even_times(40)), 35.0, detect=detect)
    final, view = finished(engine), engine.view()
    engine.stop()
    assert final.warnings == ["movement"] and final.result.confidence == "good" and final.confidence == "low"
    assert has_colour(view, gui.AMBER) and not has_colour(view, gui.GREEN)


def test_measurement_stopped_early_gives_no_hr():
    for source, text in ((FakeSource(even_times(65), error_at=1200), "test camera error"), (FakeSource(even_times(40)), "of 60 s")):
        model = FakeModels()
        engine = run_measurement(source, model=model)
        assert engine.done.wait(60)
        view = engine.view()
        assert not engine.stop() and source.closed
        assert text in view.error and view.final is None and model.calls == 0 and "NO FINAL HR" in screen_text(view)
    engine = run_measurement(FakeSource(even_times(30), hold=True), model=model)
    assert wait_for(lambda: engine.view().elapsed > 29)
    assert engine.view().final is None and not engine.stop() and model.calls == 0
    assert engine.unfinished() == "Closed after 29 of 60 s. No final HR."


def test_measurement_waits_for_a_face():
    engine = run_measurement(FakeSource(even_times(30), hold=True), detect=lambda rgb: NO_FACE)
    assert wait_for(lambda: engine._count == 900)
    view = engine.view()
    engine.stop()
    assert view.phase == "waiting" and view.elapsed == 0.0 and any("No face" in m for m in view.messages)
    engine = run_measurement(FakeSource(even_times(75)), detect=missing(0, 10))
    final = finished(engine)
    engine.stop()
    assert 9.5 <= engine._started <= 10.5 and final.result.usable_s == 60.0


# ------------------------------------------------------------------ final HR from the largest group of folds
def readings(hrs, quality=(0.0,) * 5, clear=(25,) * 5) -> list[FoldReading]:
    return [FoldReading(k, float(h), q, c, 25) for k, (h, q, c) in enumerate(zip(hrs, quality, clear))]


def choose(hrs, combined=75.0, combined_clear=25, combined_db=1.0, quality=(0.0,) * 5, clear=(25,) * 5, usable=60.0,
           recorded=60.0) -> Reading:
    """A measurement with these fold HRs. `combined` is the HR of the combined wave, which must never matter."""
    windows = [WindowHR(0.0, 12.0, combined, combined_db, i < combined_clear) for i in range(25)]
    folds = readings(hrs, quality, clear)
    result = Result(final_hr(windows, folds, usable, recorded), folds, windows=windows, usable_s=usable)
    return Reading(result, [], np.zeros(0), 30.0, 1.0, recorded)


def final_view(final: Reading) -> live.View:
    return live.View("done", final=final)


def test_final_five_folds_agree():
    r = choose((79.5, 82, 83, 82, 82))
    assert (r.hr, r.result.final.agree, r.result.final.used) == (82.0, 5, [0, 1, 2, 3, 4])
    assert (r.confidence, r.result.final.reasons) == ("good", [])
    shown = screen_text(final_view(r))
    assert "82" in shown and "5 of 5 folds agree" in shown and shown.count("USED") == 5 and "NOT USED" not in shown
    text = gui.final_text(r)
    assert (text.mean, text.median, text.spread) == ("81.7 bpm", "82.0 bpm", "1.3 bpm")


def test_final_three_folds_agree():
    r = choose((83.5, 85, 76.5, 81.5, 88))              # 83.5, 85, 88 has the same size but a larger spread
    assert (r.hr, r.result.final.agree, r.result.final.used) == (83.5, 3, [0, 1, 3])
    view = final_view(r)
    shown, text = screen_text(view), gui.final_text(r)
    assert "3 of 5 folds agree" in shown and shown.count("USED") == 3 and shown.count("NOT USED") == 2
    assert shown.count("too far from the group") == 2
    assert [f.used for f in text.folds] == [True, True, False, True, False]
    assert (text.mean, text.median, text.spread) == ("83.3 bpm", "83.5 bpm", "1.8 bpm")


def test_final_folds_do_not_agree():
    for hrs, size in (((60, 61, 80, 95, 110), 2), ((40, 60, 80, 100, 120), 1), ((70, 70, 90, 90, 120), 2)):
        r = choose(hrs)                                     # the combined wave is clear, but must not replace the folds
        assert (r.hr, r.confidence, r.result.final.reasons) == (None, "none", ["the folds do not agree"])
        assert r.result.final.agree == size and r.result.final.used == []
        view = final_view(r)
        shown = screen_text(view)
        assert "Can't measure" in shown and f"{size} of 5 folds agree" in shown
        assert shown.count("NOT USED") == 5 and "USED" not in shown and not has_colour(view, gui.GREEN)
        assert gui.final_text(r).mean == "--"


def check_hidden(text: str, *hidden: float) -> None:
    """None of these HRs may be in the text, neither rounded nor exact."""
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}
    for hr in hidden:
        assert not numbers & {hr, round(hr, 1), float(f"{hr:.0f}")}, (hr, text)


def test_final_weak_signal_shows_no_hr_anywhere():
    """Below -3 dB no HR is on the screen, in the terminal or in the plot, and none is the result in summary.json."""
    import matplotlib.pyplot as plt
    headline = "Can't measure: pulse signal too weak"
    for hrs, median, agree in (((87.5,) * 5, 87.5, 5), ((83.5, 85, 76.5, 81.5, 88), 83.5, 3), ((61, 62, 80, 95, 110), None, 2)):
        for db in (-3.01, -40.0):
            r = choose(hrs, combined=140.0, combined_db=db, combined_clear=0, usable=59.0, recorded=59.0)
            final = r.result.final
            assert (r.hr, final.rejected_hr, final.agree, final.used) == (None, median, agree, [])
            for r.warnings in ([], ["movement"]):
                view = final_view(r)
                shown = screen_text(view)
                assert r.confidence == "rejected" and headline in shown and shown.count("NOT USED") == 5
                check_hidden(" ".join(shown), *hrs, 140.0)
                assert not any(has_colour(view, c) for c in (gui.RED, gui.AMBER, gui.GREEN))
            r.result.fold_windows = [[WindowHR(0.0, 12.0, hr, 1.0, True)] * 3 for hr in hrs]
            out, figures, close = io.StringIO(), [], plt.close
            plt.close = figures.append
            try:
                with tempfile.TemporaryDirectory(dir=ROOT / "results") as d, contextlib.redirect_stdout(out):
                    gui.print_final(r)
                    video_output.print_result(r.result, 72.0)
                    video_output.save_result(Path(d), r.result, Path("x.mp4"), [], 72.0)
                    saved = json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
                    row, = read_csv(Path(d) / "result.csv")
            finally:
                plt.close = close
            check_hidden(out.getvalue(), *hrs, 140.0)
            assert out.getvalue().count(headline) == 2
            plot = figures[0].axes[1]
            assert headline in plot.get_title() and [line.get_label() for line in plot.get_lines()] == ["your oximeter value"]
            close(figures[0])
            assert (saved["hr_bpm"], saved["status"]) == (None, "rejected")
            assert (row["hr_bpm"], row["rejected_hr_bpm"], row["status"]) == ("", "" if median is None else str(median), "rejected")
            assert [float(row[f"fold{k}_hr_bpm"]) for k in range(1, 6)] == list(hrs)
    for db, clear, confidence in ((-3.0, 0, "low"), (-3.0, 13, "good")):        # exactly at the limit: shown as before
        r = choose((75,) * 5, combined_db=db, combined_clear=clear)
        assert (r.hr, r.confidence, r.result.final.rejected_hr) == (75.0, confidence, None) and "75" in screen_text(final_view(r))


def test_final_equal_groups():
    group = lambda *a: [f.number for f in largest_group(readings(*a))]  # noqa: E731
    assert sorted(group((70, 71, 90, 93, 120))) == [0, 1]                           # smaller spread
    assert sorted(group((70, 73, 90, 91, 120))) == [2, 3]
    assert sorted(group((70, 72, 90, 92, 120), (1, 1, 2, 2, 9))) == [2, 3]          # same spread: higher quality
    assert sorted(group((70, 72, 90, 92, 120), (3, 2, 2, 2, 9))) == [0, 1]
    assert sorted(group((70, 72, 90, 92, 120))) == [0, 1]                           # everything the same: lower HR
    assert sorted(group((70, 73, 76, 79, 120), (0, 1, 1, 5, 9))) == [1, 2, 3]       # three folds, same spread
    assert sorted(group((70, 73, 76, 79, 120), (5, 1, 1, 0, 9))) == [0, 1, 2]
    assert sorted(group((70, 76, 73, 76.5, 120))) == [1, 2, 3]                      # smaller spread wins
    assert len(group((70, 73, 76, 76, 76))) == 5 and len(group((70, 76.5, 76, 76, 76))) == 4      # 6 bpm is the limit


def test_final_group_equals_a_search_through_every_set_of_folds():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        folds = readings(rng.integers(140, 180, 5) / 2, rng.integers(-3, 4, 5).astype(float))
        best = None
        for size in range(1, 6):
            for g in itertools.combinations(folds, size):
                hrs = [f.hr for f in g]
                if max(hrs) - min(hrs) <= 6:
                    key = (-size, max(hrs) - min(hrs), -np.mean([f.quality_db for f in g]), np.median(hrs))
                    best = key if best is None or key < best else best
        got = largest_group(folds)
        hrs = [f.hr for f in got]
        assert (-len(got), max(hrs) - min(hrs)) == best[:2], hrs
        assert abs(-np.mean([f.quality_db for f in got]) - best[2]) < 1e-9, hrs


def test_final_a_fold_with_few_clear_windows_still_counts():
    r = choose((75, 76, 77, 110, 120), clear=(0, 1, 2, 25, 25), quality=(-9.0, -8.0, -7.0, 9.0, 9.0))
    assert r.hr == 76.0 and r.result.final.used == [0, 1, 2]


def test_final_hr_of_one_fold():
    make = lambda n, hr, q: [WindowHR(0.0, 12.0, hr, q, q >= 0)] * n    # noqa: E731
    half = fold_reading(3, make(5, 70.0, 2.0) + make(5, 90.0, -2.0))
    assert (half.number, half.hr, half.clear, half.windows) == (3, 70.0, 5, 10)       # half are clear: only those
    assert fold_reading(0, make(4, 70.0, 2.0) + make(6, 90.0, -2.0)).hr == 90.0       # fewer: all windows


def test_final_never_uses_the_hr_of_the_combined_wave():
    """The combined wave says something else than the folds. Its HR must not change the result or appear anywhere."""
    for combined in (40.0, 81.5, 143.0, 190.0):
        r = choose((75,) * 5, combined=combined)
        assert (r.hr, r.confidence, r.result.final.reasons) == (75.0, "good", [])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gui.print_final(r)
        for text in (" ".join(screen_text(final_view(r))), out.getvalue()):
            numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}
            assert 75.0 in numbers and not numbers & {combined, float(f"{combined:.0f}")}, (combined, text)
            assert not re.search(r"\bold\b|\bcomparison\b", text.lower()), text


def test_final_confidence_rules():
    same = (75,) * 5
    assert choose(same, combined_clear=13).confidence == choose((50,) * 5).confidence == choose(same, usable=30.0).confidence == "good"
    low = [choose(same, combined_clear=12), choose((49,) * 5), choose(same, usable=29.9), choose(same, usable=22.0, recorded=22.0)]
    for r, part in zip(low, ("weak (only 12 of 25", "breathing", "only 29 of 60 s were usable", "only 22 s were usable, 30 s are needed")):
        assert r.hr is not None and r.confidence == "low" and len(r.result.final.reasons) == 1 and part in r.result.reason
    moved = choose(same)
    for warning in live.WARNINGS:
        moved.warnings = [warning]
        assert moved.confidence == "low" and any(t.startswith("Seen in the recording") for t in screen_text(final_view(moved)))
    for r in [*low, moved]:
        view = final_view(r)
        assert "LOW CONFIDENCE" in screen_text(view) and has_colour(view, gui.AMBER) and not has_colour(view, gui.GREEN)
    view = final_view(choose(same))
    assert "GOOD CONFIDENCE" in screen_text(view) and has_colour(view, gui.GREEN) and not has_colour(view, gui.AMBER)


def test_final_whole_measurement_with_a_wrong_fold():
    model = FakeModels(bpm=(72, 72, 73, 130, 72), noise=(0.3, 0.3, 0.3, 0.3, 12))
    engine = run_measurement(FakeSource(even_times(65)), model=model)
    final, view = finished(engine), engine.view()
    engine.stop()
    rows, shown = gui.final_text(final).folds, screen_text(view)
    assert model.calls == 1 and [f.used for f in rows][:4] == [True, True, True, False], rows
    assert final.hr == 72.0 and f"{final.result.final.agree} of 5 folds agree" in shown


def test_final_is_the_same_for_webcam_and_video():
    """The same crops through measure() of the webcam and predict_faces() of the video program, real folds."""
    crops = simulated_crops(80, 32, noise=6.0)
    webcam = live.measure(predictor(), crops, 32.0).result
    rgb, t = np.stack([c.rgb for c in crops]), np.array([c.time for c in crops])
    segment = pre.split_at_gaps(t)
    video = predictor().predict_faces(pre.FaceVideo(pre.to_model_input(rgb, segment), rgb, t, segment, np.ones(len(t), bool),
                                                    30.0, 1.0, 32.0, (640, 480), False))
    print(f"      webcam {webcam.hr} {webcam.confidence}, video {video.hr} {video.confidence}")
    assert webcam.hr is not None and webcam.final == video.final and len(webcam.folds) == len(video.folds) == 5
    for a, b in zip(webcam.folds, video.folds):         # the frame times may differ in the last digit
        assert (a.number, a.clear, a.windows) == (b.number, b.clear, b.windows)
        assert abs(a.hr - b.hr) <= 1e-6 and abs(a.quality_db - b.quality_db) <= 1e-6


def drawn_text(view) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Every text on the screen with its box: left, top, right, bottom."""
    texts, put = [], gui.put

    def note(canvas, text, x, y, size, colour=gui.TEXT, thick=1):
        (w, h), _ = cv2.getTextSize(text, gui.FONT, size, thick)
        texts.append((text, (x, y - h, x + w, y)))
        put(canvas, text, x, y, size, colour, thick)
    gui.put = note
    try:
        gui.draw(view)
    finally:
        gui.put = put
    return texts


def screen_text(view) -> list[str]:
    return [text for text, _ in drawn_text(view)]


def has_colour(view, colour) -> bool:
    return bool((gui.draw(view) == np.array(colour, np.uint8)).all(axis=2).any())


def test_screens_have_no_overlapping_text():
    windows, wave = [WindowHR(0.0, 12.0, 176.0, -1.5, i < 9) for i in range(25)], np.sin(np.linspace(0, 60, 240))
    # the longest texts: every reason at once, and three-digit HRs
    low = ["only 22 of 60 s were usable", "the pulse signal is weak (only 9 of 25 windows are clear)",
           "below 50 bpm this may be breathing or movement, check with an oximeter"]
    finals = [FinalHR(176.0, "good", [], [0, 1, 2], 3), FinalHR(176.0, "low", low, [0, 1, 2], 3),
              FinalHR(None, "none", ["the folds do not agree"], [], 2),
              FinalHR(None, "rejected", ["pulse signal too weak", "the folds do not agree"], [], 2)]
    folds = readings([175.5, 176, 177.5, 100, 110.5], (12.3, 8, 2, -1, -12.3), (25, 20, 13, 9, 0))
    done = [Reading(Result(f, folds, windows=windows, usable_s=22.0), warnings, wave, 30.0, 123.4, 60.0)
            for f, warnings in zip(finals, ([], *[list(live.WARNINGS)] * 3))]
    base = dict(elapsed=37.0, picture=grey_picture(0), box=np.array([180, 90, 260, 260]), fps=29.9)
    views = [live.View("done", final=r) for r in done]
    views += [live.View("waiting", messages=["No face: look at the camera"], **base), live.View("processing", processing_s=45.0),
              live.View("recording", messages=[text for _, text in live.WARNINGS.values()], **base),
              live.View("recording", error="This computer can't keep up with the camera. Close other programs, then start again.")]
    for view in views:
        texts, border = drawn_text(view), gui.EXTRA_X if view.phase == "done" else None
        for i, (text, (left, top, right, bottom)) in enumerate(texts):
            assert left >= 0 and right <= 1020 and top >= 0 and bottom <= 650, (view.phase, text)
            assert not border or bottom > 622 or not left < border < right, (view.phase, text)
            for other, box in texts[i + 1:]:
                assert right <= box[0] or box[2] <= left or bottom <= box[1] or box[3] <= top, (view.phase, text, other)


# ------------------------------------------------------------------ a photo in front of the camera
def check_photo(seeds) -> None:
    """A still drawn face with new camera noise in every frame, 60 s, the five real folds. There is no pulse.

    Every HR that is shown is a wrong one. They are printed, not hidden: the limits are not made to fit this test.
    """
    face, _ = drawn_face()
    rgb = cv2.cvtColor(face.astype(np.uint8), cv2.COLOR_BGR2RGB)
    box = live.square_crop(pre.detect_faces(pre.load_detector(), rgb)[0].astype(float), SHAPE)
    x, y, side = (int(round(v)) for v in box[:3])
    face, whole = rgb[y:y + side, x:x + side].astype(np.float32), np.array([0, 0, side, side], float)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pool = rng.normal(0, 6.0, (side + 64, side + 64, 3)).astype(np.float32)
        frames = []
        for dy, dx in rng.integers(0, 65, (1800, 2)):
            frames.append(pre.crop_one(np.clip(np.rint(face + pool[dy:dy + side, dx:dx + side]), 0, 255).astype(np.uint8), whole))
        r = live.measure(predictor(), make_crops(np.stack(frames)), 60.0)
        final, db = r.result.final, r.result.quality_db
        print(f"      PHOTO seed {seed}: {'HR SHOWN ' + str(r.hr) if r.hr is not None else 'no HR'}, {r.confidence}, {db:.2f} dB, "
              f"{final.agree} folds agree, hidden {final.rejected_hr}", flush=True)
        assert db is not None and (r.hr is None or db >= -3.0) and (db >= -3.0 or r.confidence == "rejected")
        assert r.confidence != "good", "a photo was shown as good"


# 20 seeds in four parts, which can run at the same time
def test_photo_seeds_0_to_4():
    check_photo(range(0, 5))


def test_photo_seeds_5_to_9():
    check_photo(range(5, 10))


def test_photo_seeds_10_to_14():
    check_photo(range(10, 15))


def test_photo_seeds_15_to_19():
    check_photo(range(15, 20))


# ------------------------------------------------------------------ the command
def test_command_wrong_options_are_refused():
    argv = sys.argv
    try:
        for arguments in (["--compare"], ["--measure", "30"], ["--oximeter", "nan"], ["--oximeter", "7"], ["--seconds", "20"], ["--no-window"], ["--replay", "missing.mp4"]):
            sys.argv, out = ["script", *arguments], io.StringIO()
            try:
                with contextlib.redirect_stderr(out):
                    program.parse_args()
            except SystemExit as e:
                assert e.code == 2 and "error" in out.getvalue()
                continue
            raise AssertionError(f"not refused: {arguments}")
        for arguments in ([], ["--measure", "60"]):
            sys.argv = ["script", *arguments]
            assert program.parse_args().measure == 60.0
    finally:
        sys.argv = argv


def run_command(arguments: list[str], log_folder: Path, typed: str = "", model=FakeModels) -> tuple[int, str, str, list]:
    """main() of the webcam script with simulated pictures. Returns exit code, printed text, window title, screen."""
    seen, answers = {}, []

    def show(engine, title):
        assert engine.done.wait(120)
        seen["title"], seen["screen"] = title, screen_text(engine.view())
    changes = [(program, "CameraSource", lambda number: FakeSource(even_times(65))), (gui, "show_window", show),
               (program, "MeasureEngine", functools.partial(MeasureEngine, detect=lambda rgb: FACE)),
               (program, "HeartRatePredictor", lambda folds: model()), (program, "LOG_FOLDER", log_folder),
               (builtins, "input", lambda question: answers.append(question) or typed)]
    kept, argv, out = [(m, k, getattr(m, k)) for m, k, _ in changes], sys.argv, io.StringIO()
    try:
        for m, k, v in changes:
            setattr(m, k, v)
        sys.argv = ["script", *arguments]
        with contextlib.redirect_stdout(out):
            code = program.main()
        assert len(answers) == (0 if "--oximeter" in arguments else 1) and all("Oximeter average, or Enter to skip" in a for a in answers)
    finally:
        sys.argv = argv
        for m, k, v in kept:
            setattr(m, k, v)
    return code, out.getvalue(), seen["title"], seen["screen"]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_command_oximeter_is_saved_and_never_changes_the_result():
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as folder:
        runs = [run_command(a, Path(folder), typed) for a, typed in
                ((["--log"], ""), ([], "76,5"), (["--oximeter", "140"], "not asked"), ([], ""))]
        rows = read_csv(Path(folder) / "webcam_results.csv")
        assert len(list(Path(folder).iterdir())) == 1
    assert [r["oximeter_bpm"] for r in rows] == ["", "76.5", "140.0"], "no --log and no value: nothing is saved"
    for key in set(rows[0]) - {"time", "oximeter_bpm", "calculation_s", "fps"}:
        assert len({r[key] for r in rows}) == 1, key
    assert all("72 bpm, good confidence" in text for _, text, _, _ in runs) and "difference -4.5 bpm" in runs[1][1]


def test_command_rejected_result_is_saved():
    class Weak(FakeModels):
        def predict_faces(self, video, recorded_s=None):
            result = super().predict_faces(video, recorded_s)
            result.windows = [WindowHR(w.start, w.end, 150.0, -4.0, False) for w in result.windows]
            result.final = final_hr(result.windows, result.folds, result.usable_s, recorded_s)
            return result
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as folder:
        code, text, _, screen = run_command(["--log"], Path(folder), "80", Weak)
        row, = read_csv(Path(folder) / "webcam_results.csv")
    assert code == 0 and "Can't measure: pulse signal too weak" in text and "Can't measure: pulse signal too weak" in screen
    check_hidden(text + " ".join(screen), 72.0, 150.0)
    assert "difference" not in text
    assert [row[k] for k in ("hr_bpm", "rejected_hr_bpm", "status", "quality_db", "oximeter_bpm", "folds_agree")] == \
        ["", "72.0", "rejected", "-4.0", "80.0", "5"]
    assert [row[f"fold{k}_hr_bpm"] for k in range(1, 6)] == ["72.0"] * 5


# ------------------------------------------------------------------ CSV files and summary
def test_records_question():
    for typed, want in ((["76"], 76.0), (["abc", "7", "nan", " 76,5 "], 76.5), ([""], None), (["x", ""], None)):
        answers, out = iter(typed), io.StringIO()
        with contextlib.redirect_stdout(out):
            assert records.ask_oximeter(lambda _: next(answers)) == want
        assert out.getvalue().count("Please enter a number") == len(typed) - 1

    def closed(_):
        raise EOFError
    assert records.ask_oximeter(closed) is None


def test_records_old_files_are_never_changed():
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as d:
        folder, r = Path(d), choose((75, 76, 77, 110, 120))
        old = {"webcam_results.csv": b"time,hr_bpm,confidence\r\n1,70,good\r\n", "webcam_results_2.csv": b"",
               "webcam_results_3.csv": (",".join(records.WEBCAM_COLUMNS) + "\r\nhalf a row").encode(), "live_20261229.csv": b"x\r\n"}
        for name, content in old.items():
            (folder / name).write_bytes(content)
        paths = [gui.save_log(folder, r, oximeter) for oximeter in (None, 74.0)]
        assert [p.name for p in paths] == ["webcam_results_4.csv"] * 2
        assert all((folder / name).read_bytes() == content for name, content in old.items())
        rows = read_csv(paths[0])
        assert len(rows) == 2 and list(rows[0]) == records.WEBCAM_COLUMNS
        assert [rows[1][f"fold{k}_hr_bpm"] for k in range(1, 6)] == ["75.0", "76.0", "77.0", "110.0", "120.0"]
        assert (rows[1]["folds_agree"], rows[1]["folds_used"], rows[1]["oximeter_bpm"]) == ("3", "1 2 3", "74.0")
        opened, real = [], open

        def locked(path, *a, **k):              # the file is open in Excel
            if Path(path).name == "webcam_results_4.csv":
                opened.append(path)
                raise PermissionError
            return real(path, *a, **k)
        builtins.open = locked
        try:
            path = gui.save_log(folder, r)
        finally:
            builtins.open = real
        assert opened and path.name == "webcam_results_5.csv" and len(read_csv(paths[0])) == 2


def test_summary():
    """Known errors: good 2 and 4, low 9, rejected 30. Webcam and videos stay apart."""
    def save(folder, video=None, when=None, hr=75.0, oximeter=None, **how):
        r = choose((hr,) * 5, **how) if hr else choose((60, 61, 80, 95, 110))
        if video is None:
            return gui.save_log(folder, r, oximeter)
        row = dict(time=when, hr_bpm=records.number(r.hr), rejected_hr_bpm="", status=r.confidence, oximeter_bpm=records.number(oximeter), video=video)
        return records.append_row(folder, records.VIDEO_FILE, records.VIDEO_COLUMNS, row)
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as d:
        webcam, videos = Path(d) / "webcam", Path(d) / "videos"
        save(webcam, oximeter=77.0)
        save(webcam, oximeter=71.0)
        save(webcam)
        save(webcam, oximeter=84.0, combined_clear=0)
        save(webcam, oximeter=105.0, combined_db=-4.0)
        save(webcam, combined_db=-4.0)
        save(webcam, hr=None, oximeter=70.0)
        gui.save_log(webcam, choose((75,) * 5), 200.0, records.REPLAY_FILE)         # a replayed video is not a webcam result
        (webcam / "webcam_results_2.csv").write_text("old,columns\n1,2\n", encoding="utf-8")
        save(videos / "a", "x/a.mp4", "2027-01-01T10:00:00", oximeter=175.0)        # an older run of the same video
        save(videos / "a", "a.mp4", "2027-01-02T10:00:00", oximeter=76.0)
        before = {p: p.read_bytes() for p in Path(d).rglob("*.csv")}
        argv, out = sys.argv, io.StringIO()
        sys.argv = ["script", "--webcam", str(webcam), "--videos", str(videos)]
        try:
            with contextlib.redirect_stdout(out):
                assert summary.main() == 0
        finally:
            sys.argv = argv
        assert before == {p: p.read_bytes() for p in Path(d).rglob("*.csv")}
        s = summary.summarize(summary.read_rows([webcam / "webcam_results.csv"], records.WEBCAM_COLUMNS)[0])
    assert (s["results"], s["no_hr"], s["no_oximeter"]) == (7, 3, 2) and s["rejected"]["average"] is None
    assert [(s[k]["results"], s[k]["compared"], s[k]["mae"]) for k in ("good", "good_low", "rejected")] == [(3, 2, 3.0), (4, 3, 5.0), (2, 1, 30.0)]
    text = out.getvalue()
    lines = [line for line in text.splitlines() if "not part of the main MAE" in line]
    assert len(lines) == 2 and all("rejected" in line and "average" not in line for line in lines)
    assert "WEBCAM: 7 results" in text and "VIDEOS: 1 results" in text and "MAE 1.0 bpm from 1" in text
    assert "1 older runs" in text and text.count("left out, other columns") == 1
    empty = summary.summarize([])
    assert empty["results"] == 0 and empty["good"]["mae"] is None


def test_command_with_and_without_measure_60():
    """Real start: the five checkpoints are loaded. Only camera, face detector, models and window are replaced."""
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as folder:
        results = [run_command(a, Path(folder)) for a in ([], ["--measure", "60", "--log"])]
        rows = read_csv(Path(folder) / "webcam_results.csv")
    for code, text, title, screen in results:
        assert code == 0 and "SHIFT 5" in title and "NORMAL" not in title + text + " ".join(screen)
        assert all(f"tscan_fold{k}" in text for k in range(5))
        assert text.count("FINAL RESULT, SHIFT 5: 72 bpm, good confidence") == 1 and "72" in screen and "5 of 5 folds agree" in screen
    assert len(rows) == 1 and None not in rows[0] and None not in rows[0].values()
    assert [rows[0][k] for k in ("hr_bpm", "status", "usable_s", "folds_agree", "folds_used", "fold5_hr_bpm")] == \
        ["72.0", "good", "60.0", "5", "1 2 3 4 5", "72.0"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[""], help="parts of test names")
    only = ap.parse_args().only
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v) and any(o in k for o in only)]
    failed = 0
    for name, fn in tests:
        start = time.perf_counter()
        try:
            fn()
            print(f"PASS  {name} ({time.perf_counter() - start:.1f} s)", flush=True)
        except (Exception, SystemExit):  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}\n{traceback.format_exc()}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
