"""Checks of the live heart rate code, without a camera. Runs without pytest:

    python tests/test_live.py                   everything
    python tests/test_live.py --only crops      only tests whose name contains "crops"

Simulated pulses show that the code does what it should, not how accurate it is on people.
Tests that need a recorded face are skipped if the video is missing.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import io
import itertools
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import live_webcam as gui  # noqa: E402
from rppg.inference import live  # noqa: E402
from rppg.inference import preprocess as pre  # noqa: E402
from rppg.inference.live import Crop, FaceFollower, FoldRecorder, Frame, LiveEngine, LiveError  # noqa: E402
from rppg.inference.frame_modes import Shift5Predictor  # noqa: E402
from rppg.inference.postprocess import WindowHR, overall_hr, window_hrs  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, Result, find_folds  # noqa: E402

VIDEO = ROOT / "input_videos" / "Sarthak_normal.mp4"
FPS = 30.0
SHAPE = (480, 640)                              # height, width
FACE = np.array([[220, 120, 200, 200]])         # x, y, width, height
NO_FACE = np.zeros((0, 4), int)
PREDICTOR = None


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
        self.calls, self.error_after, self.seconds = 0, error_after, []

    def predict_faces(self, video: pre.FaceVideo) -> Result:
        self.calls += 1
        self.seconds.append(video.seconds)
        if self.error_after is not None and self.calls > self.error_after:
            raise ValueError("test error")
        windows = [WindowHR(0.0, 12.0, 72.0, 3.0, True)] * 5
        return Result(72.0, "good", "", [], windows, [(video.times, np.sin(video.times * 7.5))])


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


def run_engine(source, detect=lambda rgb: FACE, model=None, **options) -> LiveEngine:
    engine = LiveEngine(source, model or FakePredictor(), detect=detect, **options)
    engine.start()
    return engine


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
    assert s.crops == s.frames == 180 and s.skipped_share > 0.2 and s.max_waiting < 15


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


# ------------------------------------------------------------------ every fold alone
def pulse_crops(times: np.ndarray, noise: float = 4.0) -> list[Crop]:
    """Small smooth pictures with a 75 bpm colour change. Made by the computer, no video needed."""
    rng = np.random.default_rng(0)
    still = cv2.GaussianBlur(rng.integers(60, 220, (36, 36, 3), dtype=np.uint8), (9, 9), 3).astype(np.float32)
    beat = np.sin(2 * np.pi * 75 / 60 * times)[:, None, None, None] * np.array([0.005, 0.012, 0.006])
    rgb = still * (1 + beat) + rng.normal(0, noise, (len(times), 36, 36, 3))
    return make_crops(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), times)


def check_folds(times: np.ndarray, parts: int):
    """Main result with and without the fold values, and every fold against its own, separately run model."""
    plain, crops = predictor(), pulse_crops(times)
    video = live.build_face_video(crops)
    expected = plain.predict_faces(video)
    calls = {"n": 0}
    count = lambda *_: calls.__setitem__("n", calls["n"] + 1)  # noqa: E731
    hooks = [f.model.register_forward_pre_hook(count) for f in plain.folds]
    reading = live.measure(FoldRecorder(plain.folds), crops)
    for h in hooks:
        h.remove()
    got = reading.result
    assert (got.hr, got.confidence, got.reason, got.windows, got.fold_hr, got.warnings) == \
        (expected.hr, expected.confidence, expected.reason, expected.windows, expected.fold_hr, expected.warnings)
    assert len(got.parts) == len(expected.parts) == parts
    assert all(np.array_equal(a, b) for p, q in zip(got.parts, expected.parts) for a, b in zip(p, q))
    chunks = sum(-(-len(t) // 180) for t, _ in got.parts)
    assert calls["n"] == chunks * len(plain.folds), "the models ran more than once"

    assert [f.number for f in reading.folds] == [f.number for f in plain.folds]
    for fold, model in zip(reading.folds, plain.folds):
        alone, windows = HeartRatePredictor([model]), []
        for t, _ in expected.parts:
            a = int(np.searchsorted(video.times, t[0]))
            out = alone.model_output(video.inputs[a:a + len(t)])[0]
            windows += window_hrs(out / out.std(), t)
        clear = [w for w in windows if w.trusted]
        used = clear if 2 * len(clear) >= len(windows) else windows
        assert (fold.clear, fold.windows) == (len(clear), len(windows))
        assert abs(fold.hr - np.median([w.hr for w in used])) < 1e-6
        assert abs(fold.quality_db - np.median([w.quality_db for w in windows])) < 0.01
        assert len(fold.wave) > 100
    print(f"      main {got.hr} ({got.confidence}), folds " + ", ".join(
        f"{f.hr:.1f} {f.quality_db:.1f} dB {f.clear}/{f.windows}" for f in reading.folds))


def test_folds_keep_the_main_hr_and_match_their_own_output():
    check_folds(even_times(30), parts=1)


def test_folds_with_a_pause_in_the_data():
    check_folds(np.r_[even_times(13), even_times(15, start=14)], parts=2)


def test_folds_weak_rule_and_no_data():
    make = lambda clear: live.FoldReading(0, 70.0, 0.0, clear, 10, np.zeros(0))  # noqa: E731
    assert make(4).weak and not make(5).weak
    assert live.fold_readings([], [], [0, 1, 2, 3, 4]) == []


def test_folds_are_shown_and_cleared_with_the_main_hr():
    folds = [live.FoldReading(i, 70.0 + i, 1.0, 5, 10, np.zeros(0)) for i in range(5)]
    engine = run_engine(FakeSource(even_times(25), hold=True))
    assert wait_for(lambda: engine.view().hr == 72.0)
    engine._reading.folds = folds
    assert engine.view().folds == folds
    engine._reading.result.hr = None                        # "can't measure": folds stay, for checking only
    view = engine.view()
    assert view.hr is None and view.folds == folds and view.headline == "Can't measure"
    engine._reading.data_end -= live.MAX_AGE_S
    assert engine.view().folds == []
    engine._reading.data_end += live.MAX_AGE_S
    assert engine.view().folds == folds
    engine._start_again()                                   # what happens when the face is lost
    assert engine.view().folds == []
    engine.stop()


# ------------------------------------------------------------------ --measure
def test_measure_60_uses_all_60_seconds():
    """The face is lost at 40 s, so the 60 s start again. The slow calculation must not cost any data."""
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
    waiting = wait_for(lambda: "Calculating final result" in engine.view().messages, 60)
    assert waiting, "the message was not shown"
    assert wait_for(lambda: engine.view().is_final), engine.view()
    view = engine.view()
    engine.stop()
    print(f"      final result from {model.seconds[-1]:.2f} s of data")
    assert view.hr == 72.0 and view.windows == 5 and 60.0 <= model.seconds[-1] < 60.1


def test_buffer_length():
    for measure_s, low, high in ((None, 60.0, 60.1), (60, 65.0, 65.1)):
        engine = run_engine(FakeSource(even_times(75)), measure_s=measure_s)
        assert engine.done.wait(30)
        engine.stop()
        kept = engine._crops[-1].time - engine._crops[0].time
        assert low <= kept < high, kept


# ------------------------------------------------------------------ one continuous measurement
FULL = [(live.FoldReading(i, 175.0 + i, -1.5, 9, 25, np.sin(np.linspace(0, 60, 240)))) for i in range(5)]


class FakeModels(HeartRatePredictor):
    """Five simulated folds. Everything after the models (scaling, windows, HR rules) is the real code."""

    def __init__(self, bpm=(72,) * 5, noise=(0.3,) * 5):
        model = torch.nn.Identity()
        model.frame_depth = 10
        self.folds = [SimpleNamespace(name=f"fake{k}", number=k, model=model) for k in range(5)]
        self.bpm, self.noise, self.calls = bpm, noise, 0

    def predict_faces(self, video):
        self.calls += 1
        return super().predict_faces(video)

    def model_output(self, inputs):
        t, rng = np.arange(len(inputs)) / FPS, np.random.default_rng(0)
        return np.stack([np.cos(2 * np.pi * b / 60 * t) + n * rng.standard_normal(len(t))
                         for b, n in zip(self.bpm, self.noise)])


class FakeFolds(FoldRecorder, FakeModels):
    """The same, and it remembers every fold, as the real programs do."""


def run_measurement(source, seconds=60.0, detect=lambda rgb: FACE, predictors=None, **options) -> live.MeasureEngine:
    engine = live.MeasureEngine(source, predictors or {"NORMAL": FakeFolds()}, seconds, detect=detect, **options)
    engine.start()
    return engine


def finished(engine: live.MeasureEngine, timeout_s: float = 120.0) -> list[live.Reading]:
    assert engine.done.wait(timeout_s), engine.view()
    view = engine.view()
    assert not view.error and view.measurement.phase == "done", view.error
    return view.measurement.finals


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


def test_measurement_one_recording_then_all_folds_for_both_methods():
    """The real models on 60 s of simulated pictures, as with --compare."""
    folds = predictor().folds
    assert [f.number for f in folds] == [0, 1, 2, 3, 4]
    source, videos, calls, readings = FakeSource(even_times(65), small_pictures(75, 4.0)), [], [], []

    def spy(kind, name):
        class Spy(kind):
            def predict_faces(self, video):
                videos.append((name, video))
                return super().predict_faces(video)
        return Spy(folds)
    predictors = {name: spy(kind, name) for name, kind in live.METHODS.items()}
    engine = live.MeasureEngine(source, predictors, 60.0, detect=lambda rgb: FACE, on_reading=readings.append)
    hooks = [f.model.register_forward_pre_hook(
        lambda _, x, k=f.number: calls.append((len(videos), k, len(x[0]), engine._ended.is_set()))) for f in folds]
    engine.start()
    recording = 0
    while not engine._ended.is_set() and not engine.done.is_set():
        view = engine.view()
        if view.measurement.phase == "recording":
            recording += 1
            assert view.hr is None and not view.folds and not view.measurement.finals
        time.sleep(0.02)
    finals = finished(engine, 300)
    engine.stop()
    for h in hooks:
        h.remove()
    # one recording, one calculation per method, nothing while recording
    assert recording > 10 and [name for name, _ in videos] == ["NORMAL", "SHIFT 5"]
    assert videos[0][1] is videos[1][1], "the methods must get the same prepared recording"
    assert len(readings) == len(finals) == 2 and [r.method for r in finals] == ["NORMAL", "SHIFT 5"]
    assert all(ended for *_, ended in calls), "a model ran while recording"
    assert source.closed and 1801 <= source.i <= 1810 and max(n for _, _, n, _ in calls) == 180
    video = videos[0][1]
    assert len(video.times) == 1801 and video.times[0] == 0.0 and abs(video.times[-1] - 60.0) < 0.01
    # all five folds: 1800 frames in chunks of 180, and shift 5 a second time from frame 5 to n - 5
    for method, frames in ((1, [180] * 10), (2, [180] * 10 + [180] * 9 + [170])):
        for k in range(5):
            assert [n for m, fold, n, _ in calls if (m, fold) == (method, k)] == frames, (method, k)
    # each result is that of the method alone, and NORMAL is the existing predict_faces()
    threads = torch.get_num_threads()
    torch.set_num_threads(live.TORCH_THREADS)
    try:
        for final, kind in zip(finals, (HeartRatePredictor, Shift5Predictor)):
            alone, got = kind(folds).predict_faces(video), final.result
            assert (got.hr, got.confidence, got.reason, got.windows, got.fold_hr) == \
                (alone.hr, alone.confidence, alone.reason, alone.windows, alone.fold_hr)
            assert all(np.array_equal(a, b) for p, q in zip(got.parts, alone.parts) for a, b in zip(p, q))
    finally:
        torch.set_num_threads(threads)
    for final, p in zip(finals, predictors.values()):
        # every fold is scaled first, then the waves are averaged
        out = p.outputs[0]
        assert out.shape == (5, 1800)
        assert np.allclose(final.result.parts[0][1], np.mean([o / o.std() for o in out], axis=0), atol=1e-5)
        text = gui.final_text(final)
        # the final HR: each fold's HR from its own wave, then the median of the folds that agree
        own = [window_hrs(o / o.std(), final.result.parts[0][0]) for o in out]
        clear = [[w.hr for w in ws if w.quality_db >= 0] for ws in own]
        hrs = [float(np.median(c if 2 * len(c) >= len(ws) else [w.hr for w in ws])) for c, ws in zip(clear, own)]
        assert [f.hr for f in final.folds] == hrs and max(hrs) - min(hrs) <= 6
        assert final.from_folds.used == [0, 1, 2, 3, 4] and final.hr == np.median(hrs) and abs(final.hr - 75) < 2
        assert final.from_folds.old_agree == 5 and final.usable_s == 60.0, text
        print(f"      {final.method}: {text.hr} bpm, {text.confidence}, {text.agree}, {text.time}")
        for f in text.folds:
            print(f"        {f.name} {f.hr} {f.quality} {f.clear} {f.status}")
    assert finals[0].result.windows != finals[1].result.windows


def test_measurement_weak_signal_gives_no_hr():
    folds = predictor().folds
    engine = run_measurement(FakeSource(even_times(25), small_pictures(0, 40.0)), 20.0,
                             predictors={name: kind(folds) for name, kind in live.METHODS.items()})
    finals = finished(engine)
    view = engine.view()
    engine.stop()
    shown = screen_text(view)
    for r in finals:
        print(f"      {r.method}: {r.reason}")
        assert r.hr is None and r.reason
    assert shown.count("Can't measure") == 2 and not any("CONFIDENCE" in t for t in shown)


def test_measurement_too_few_frames():
    source, models = FakeSource(even_times(25)), {"NORMAL": predictor()}
    engine = run_measurement(source, 20.0, detect=missing(3, 99), predictors=models)
    final = finished(engine)[0]
    engine.stop()
    print(f"      {final.reason}")
    assert final.hr is None and "12 seconds" in final.reason and final.usable_s == 0.0


def test_measurement_missing_face_is_not_joined_and_never_green():
    model = FakeFolds()
    engine = run_measurement(FakeSource(even_times(65)), detect=missing(20, 52), predictors={"NORMAL": model})
    final = finished(engine)[0]
    view = engine.view()
    engine.stop()
    print(f"      {final.reason}")
    assert final.warnings == [], "the time without a face is not a slow camera"
    assert model.calls == 1 and final.recorded_s == 60.0 and 19 <= final.usable_s < 21     # the last 8 s are too short
    assert final.result.confidence == "good" and final.confidence == "low" and "of 60 s were usable" in final.reason
    shown = screen_text(view)
    assert "LOW CONFIDENCE" in shown and final.reason in " ".join(shown)
    assert has_colour(view, gui.AMBER) and not has_colour(view, gui.GREEN)


def test_measurement_short_gap_keeps_the_rest():
    engine = run_measurement(FakeSource(even_times(65)), detect=missing(25, 28))
    final = finished(engine)[0]
    view = engine.view()
    engine.stop()
    assert 55 < final.usable_s < 58 and final.confidence == "good" and has_colour(view, gui.GREEN), final.usable_s


def test_measurement_camera_pause_is_not_joined():
    times = np.r_[even_times(25), even_times(40, start=30)]
    engine = run_measurement(FakeSource(times), predictors={"NORMAL": predictor()})
    final = finished(engine)[0]
    engine.stop()
    parts = [(t[0], t[-1]) for t, _ in final.result.parts]
    assert len(parts) == 2 and parts[0][1] < 25 and parts[1][0] >= 30, parts
    assert 54 < final.usable_s < 56 and all(np.all(np.diff(t) > 0) for t, _ in final.result.parts)


def test_measurement_30_seconds_limit():
    windows = [WindowHR(0.0, 12.0, 72.0, 3.0, True)]

    def make(hr, usable):
        result = Result(hr, "good" if hr else "none", "" if hr else "weak", [], windows)
        return live.Reading(result, [], np.zeros(0), 30.0, 60.0, 0.0, 1.0, True, [], "NORMAL", 60.0, usable)
    assert (make(72.0, 29.9).confidence, make(72.0, 29.9).reason) == ("low", "only 29 of 60 s were usable")
    assert (make(72.0, 30.0).confidence, make(72.0, 30.0).reason) == ("good", "")
    assert (make(None, 10.0).confidence, make(None, 10.0).reason) == ("none", "weak")


def test_measurement_warning_turns_the_final_hr_amber():
    seen = {"i": 0}

    def detect(rgb):
        seen["i"] += 1
        return FACE + np.array([[int(60 * np.sin(seen["i"] / 10)), 0, 0, 0]])
    engine = run_measurement(FakeSource(even_times(25)), 20.0, detect=detect)
    final = finished(engine)[0]
    view = engine.view()
    engine.stop()
    assert "movement" in final.warnings and has_colour(view, gui.AMBER) and not has_colour(view, gui.GREEN)


def test_measurement_stopped_early_gives_no_hr():
    for source, text in ((FakeSource(even_times(65), error_at=1200), "test camera error"),
                         (FakeSource(even_times(40)), "of 60 s")):
        model = FakeFolds()
        engine = run_measurement(source, predictors={"NORMAL": model})
        assert engine.done.wait(60)
        view = engine.view()
        assert not engine.stop() and source.closed
        print(f"      {view.error}")
        assert text in view.error and not view.measurement.finals and model.calls == 0
        assert "NO FINAL HR" in screen_text(view)
    engine = run_measurement(FakeSource(even_times(30), hold=True), predictors={"NORMAL": model})
    assert wait_for(lambda: engine.view().measurement.elapsed > 29)
    view = engine.view()
    assert not engine.stop() and model.calls == 0 and not view.measurement.finals
    assert engine.unfinished() == "Closed after 29 of 60 s. No final HR."


def test_measurement_waits_for_a_face_and_keeps_the_result():
    engine = run_measurement(FakeSource(even_times(30), hold=True), detect=lambda rgb: NO_FACE)
    assert wait_for(lambda: engine._count == 900)
    view = engine.view()
    engine.stop()
    assert view.measurement.phase == "waiting" and view.measurement.elapsed == 0.0
    assert any("No face" in m for m in view.messages)
    engine = run_measurement(FakeSource(even_times(75)), detect=missing(0, 10))
    final = finished(engine)[0]
    assert 9.5 <= engine._started <= 10.5 and final.usable_s == 60.0
    final.data_end -= 1000                                  # live readings are removed after 20 s, this one stays
    assert engine.view().measurement.finals == [final]
    engine.stop()


def test_measurement_agreement_is_the_one_of_the_existing_rule():
    make = lambda hrs, clear: [WindowHR(0.0, 12.0, h, 1.0, c) for h, c in zip(hrs, clear)]  # noqa: E731
    clear = (True, True, True, False)
    main, folds = make((70, 71, 72, 140), clear), [make((h, h, h, 40), clear) for h in (70, 71, 78, 90, 120)]
    hrs, agree = live.fold_agreement(main, folds)
    result = overall_hr(main, [[w.hr for w in f] for f in folds])
    assert hrs == [70, 71, 78, 90, 120] and agree == 2 and "2 of 5" in result[2], result


# ------------------------------------------------------------------ final HR from the largest group of folds
def readings(hrs, quality=(0.0,) * 5, clear=(25,) * 5) -> list[live.FoldReading]:
    return [live.FoldReading(k, float(h), q, c, 25, np.zeros(0)) for k, (h, q, c) in enumerate(zip(hrs, quality, clear))]


def choose(hrs, combined=None, combined_clear=25, combined_db=1.0, quality=(0.0,) * 5, clear=(25,) * 5) -> live.Reading:
    """A measurement with these fold HRs. The averaged wave has the median HR unless `combined` is given."""
    combined = float(np.median(hrs)) if combined is None else combined
    windows = [WindowHR(0.0, 12.0, combined, combined_db, i < combined_clear) for i in range(25)]
    result, folds = Result(*overall_hr(windows), [], windows), readings(hrs, quality, clear)
    return live.Reading(result, [], np.zeros(0), 30.0, 60.0, 0.0, 1.0, True, folds, "NORMAL", 60.0, 60.0,
                        live.final_from_folds(result, folds, 5))


def final_view(*finals: live.Reading) -> live.View:
    return live.View(measurement=live.Measurement("done", 60.0, 60.0, [r.method for r in finals], finals=list(finals)))


def test_final_five_folds_agree():
    r = choose((79.5, 82, 83, 82, 82))
    assert (r.hr, r.from_folds.agree, r.from_folds.used) == (82.0, 5, [0, 1, 2, 3, 4])
    assert (r.confidence, r.reasons) == ("good", [])
    shown = screen_text(final_view(r))
    assert "82" in shown and "5 of 5 folds agree" in shown and shown.count("USED") == 5 and "NOT USED" not in shown
    text = gui.final_text(r)
    assert (text.mean, text.median, text.spread) == ("81.7 bpm", "82.0 bpm", "1.3 bpm")


def test_final_three_folds_agree():
    r = choose((83.5, 85, 76.5, 81.5, 88))              # 83.5, 85, 88 has the same size but a larger spread
    assert (r.hr, r.from_folds.agree, r.from_folds.used) == (83.5, 3, [0, 1, 3])
    view = final_view(r)
    shown, text = screen_text(view), gui.final_text(r)
    assert "3 of 5 folds agree" in shown and shown.count("USED") == 3 and shown.count("NOT USED") == 2
    assert shown.count("too far from the group") == 2
    assert [f.used for f in text.folds] == [True, True, False, True, False]
    assert (text.mean, text.median, text.spread) == ("83.3 bpm", "83.5 bpm", "1.8 bpm")


def test_final_folds_do_not_agree():
    for hrs, size in (((60, 61, 80, 95, 110), 2), ((40, 60, 80, 100, 120), 1), ((70, 70, 90, 90, 120), 2)):
        r = choose(hrs)
        assert (r.hr, r.confidence, r.reasons) == (None, "none", ["the folds do not agree"])
        assert r.from_folds.agree == size and r.from_folds.used == []
        assert r.result.hr is not None, "a good averaged wave must not replace the folds"
        view = final_view(r)
        shown = screen_text(view)
        assert "Can't measure" in shown and f"{size} of 5 folds agree" in shown
        assert shown.count("NOT USED") == 5 and "USED" not in shown and not has_colour(view, gui.GREEN)
        assert gui.final_text(r).mean == "--"


def test_final_no_clear_pulse():
    r = choose((75,) * 5, combined_db=-3.1, combined_clear=0)
    assert (r.hr, r.reasons, r.from_folds.agree, r.from_folds.used) == (None, ["no clear pulse"], 5, [])
    shown = screen_text(final_view(r))
    assert "Can't measure" in shown and shown.count("NOT USED") == 5 and shown.count("no clear pulse") == 6
    r = choose((75,) * 5, combined_db=-3.0, combined_clear=0)                   # exactly at the limit still passes
    assert (r.hr, r.confidence) == (75.0, "low")
    assert choose((60, 61, 80, 95, 110), combined_db=-5.0).reasons == ["no clear pulse", "the folds do not agree"]


def test_final_equal_groups():
    group = lambda *a: [f.number for f in live.largest_group(readings(*a))]  # noqa: E731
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
        got = live.largest_group(folds)
        hrs = [f.hr for f in got]
        assert (-len(got), max(hrs) - min(hrs)) == best[:2], hrs
        assert abs(-np.mean([f.quality_db for f in got]) - best[2]) < 1e-9, hrs


def test_final_a_fold_with_few_clear_windows_still_counts():
    r = choose((75, 76, 77, 110, 120), clear=(0, 1, 2, 25, 25), quality=(-9.0, -8.0, -7.0, 9.0, 9.0), combined=76.0)
    assert r.hr == 76.0 and r.from_folds.used == [0, 1, 2]


def test_final_confidence_rules():
    same = (75,) * 5
    assert choose(same, combined_clear=13).confidence == "good"
    low = [choose(same, combined_clear=12), choose(same, combined=81.5), choose(same, combined=68.5), choose((49,) * 5)]
    for r, part in zip(low, ("weak (only 12 of 25", "differs from the combined-wave HR", "differs from", "breathing")):
        assert r.hr is not None and r.confidence == "low" and len(r.reasons) == 1 and part in r.reasons[0]
    assert choose(same, combined=81.0).confidence == choose((50,) * 5).confidence == "good"     # exactly at the limits
    short = choose(same)
    short.usable_s = 29.9
    assert short.confidence == "low" and short.reasons == ["only 29 of 60 s were usable"]
    moved = choose(same)
    for warning in live.WARNINGS:
        moved.warnings = [warning]
        assert moved.confidence == "low"
        assert any(t.startswith("Seen in the recording") for t in screen_text(final_view(moved)))
    for r in [*low, short, moved]:
        view = final_view(r)
        assert "LOW CONFIDENCE" in screen_text(view)
        assert has_colour(view, gui.AMBER) and not has_colour(view, gui.GREEN)
    view = final_view(choose(same))
    assert "GOOD CONFIDENCE" in screen_text(view) and has_colour(view, gui.GREEN) and not has_colour(view, gui.AMBER)


def test_final_no_face_and_still_picture_keep_their_reasons():
    for reason in ("there is no unbroken part of at least 12 seconds", "the picture never changes"):
        r = live.final_from_folds(Result(None, "none", reason), [], 0)
        assert (r.hr, r.reasons, r.used, r.old_hr) == (None, [reason], [], None)


def test_final_whole_measurement_with_a_wrong_fold():
    model = FakeFolds(bpm=(72, 72, 73, 130, 72), noise=(0.3, 0.3, 0.3, 0.3, 12))
    engine = run_measurement(FakeSource(even_times(65)), predictors={"NORMAL": model})
    final, view = finished(engine)[0], engine.view()
    engine.stop()
    rows, shown = gui.final_text(final).folds, screen_text(view)
    assert model.calls == 1 and [f.used for f in rows][:4] == [True, True, True, False], rows
    assert final.hr == 72.0 and f"{final.from_folds.agree} of 5 folds agree" in shown


def test_final_rules_are_the_same_for_both_methods_and_unused_in_live_mode():
    class FakeShift5(live.Shift5Recorder, FakeModels):          # the same outputs, through the SHIFT 5 class
        def model_output(self, inputs):
            self.outputs.append(FakeModels.model_output(self, inputs))
            return self.outputs[-1]
    noisy = dict(bpm=(72, 72, 73, 130, 45), noise=(0.3, 0.3, 0.3, 12, 12))
    crops = pulse_crops(even_times(30))
    video, both = live.build_face_video(crops), []
    for name, kind in (("NORMAL", FakeFolds), ("SHIFT 5", FakeShift5)):
        predictor_ = kind(**noisy)
        both.append(live.measure_final(predictor_, video, crops, name, 30.0))
        assert predictor_.calls == 1, "the models ran again"
    assert both[0].from_folds == both[1].from_folds and both[0].hr == 72.0
    reading = live.measure(FakeFolds(**noisy), crops, final=True)
    assert reading.from_folds is None and (reading.hr, reading.reason) == (reading.result.hr, reading.result.reason)
    reading.warnings = ["movement"]
    assert reading.confidence == reading.result.confidence, "live mode shows the predictor's own confidence"


# ------------------------------------------------------------------ the window and the commands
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
    windows, wave = [WindowHR(0.0, 12.0, 176.0, -1.5, i < 9) for i in range(49)], np.sin(np.linspace(0, 60, 240))
    why = ("the pulse signal is weak (only 9 of 49 windows are clear), "
           "and the models disagree (only 2 of 5 are near the same HR)")

    def final(hr, method, usable=60.0, warnings=()):
        result = Result(hr, "good" if hr else "none", "" if hr and usable > 30 else why, [], windows)
        # the longest texts: every reason at once, and three-digit HRs
        weak = "the pulse signal is weak (only 9 of 25 windows are clear)"
        low = [weak, "differs from the combined-wave HR (142 bpm)",
               "below 50 bpm this may be breathing or movement, check with an oximeter"]
        none = ["the folds do not agree", "no clear pulse"]             # the longer one first: it is in every row
        made = live.FinalHR(hr, "none", none, [], 2, 176.0, 2) if hr is None else \
            live.FinalHR(hr, "low", low, [0, 1, 2], 3, 142.0, 4) if usable < 30 else \
            live.FinalHR(hr, "good", [], [0, 1, 2], 3, 176.0, 5)
        values = zip(FULL, (25, 20, 13, 9, 0), (12.3, 8, 2, -1, -12.3))
        folds = [replace(f, clear=c, quality_db=q) for f, c, q in values]
        return live.Reading(result, list(warnings), wave, 30.0, 60.0, 0.0, 123.4, True, folds, method, 60.0, usable,
                            made)
    every = list(live.WARNINGS)
    results = [final(176.0, "SHIFT 5"), final(176.0, "SHIFT 5", 22.0, every), final(None, "NORMAL", 0.0, every)]
    states = [("done", [r]) for r in results] + [("done", [a, b]) for a in results for b in results]
    states += [("waiting", []), ("recording", []), ("processing", []), ("error", [])]
    for phase, finals in states:
        view = live.View(picture=grey_picture(0), box=np.array([180, 90, 260, 260]), fps=29.9)
        view.measurement = live.Measurement(phase, 300.0, 137.0, list(live.METHODS), "SHIFT 5", 45.0, finals)
        view.messages = ["No face: look at the camera"]
        if phase == "recording":
            view.messages = [text for _, text in live.WARNINGS.values()]
        if phase == "error":
            view.headline = "NO FINAL HR"
            view.error = "This computer can't keep up with the camera. Close other programs, then start again."
        texts, border = drawn_text(view), {1: gui.EXTRA_X, 2: 510}.get(len(finals))
        for i, (text, (left, top, right, bottom)) in enumerate(texts):
            assert left >= 0 and right <= 1020 and top >= 0 and bottom <= 650, (phase, text)
            assert not border or bottom > 622 or not left < border < right, (phase, text)
            for other, box in texts[i + 1:]:
                assert right <= box[0] or box[2] <= left or bottom <= box[1] or box[3] <= top, (phase, text, other)


def refused(arguments: list[str], part: str) -> None:
    """The program must stop with a clear message before it opens anything."""
    argv, sys.argv, out = sys.argv, ["live_webcam.py", *arguments], io.StringIO()
    try:
        with contextlib.redirect_stderr(out):
            args = gui.parse_args()
            gui.load_folds(args)
    except SystemExit as e:
        assert part in out.getvalue() + str(e.code), out.getvalue() + str(e.code)
        return
    finally:
        sys.argv = argv
    raise AssertionError(f"not refused: {arguments}")


def test_command_wrong_options_are_refused():
    refused(["--compare"], "--compare needs --measure 60")
    refused(["--compare", "--measure", "30"], "--compare needs --measure 60")
    refused(["--measure", "60", "--seconds", "20"], "--seconds is for the live HR")
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as empty:
        refused(["--measure", "60", "--checkpoints", empty], "tscan_fold3.pth")


def run_command(main, arguments: list[str]) -> tuple[int, str, str, list]:
    """main() of a webcam script with simulated pictures. Returns exit code, printed text, window title, screen."""
    seen = {}

    def window(engine, title):
        assert engine.done.wait(120)
        seen["title"], seen["screen"] = title, screen_text(engine.view())
    changes = dict(CameraSource=lambda number: FakeSource(even_times(65)), show_window=window,
                   MeasureEngine=functools.partial(live.MeasureEngine, detect=lambda rgb: FACE),
                   METHODS={name: lambda folds: FakeFolds() for name in live.METHODS})
    kept, argv, out = {k: getattr(gui, k) for k in changes}, sys.argv, io.StringIO()
    try:
        for k, v in changes.items():
            setattr(gui, k, v)
        sys.argv = ["script", *arguments]
        with contextlib.redirect_stdout(out):
            code = main()
    finally:
        sys.argv = argv
        for k, v in kept.items():
            setattr(gui, k, v)
    return code, out.getvalue(), seen["title"], seen["screen"]


def test_command_measure_60():
    code, text, title, screen = run_command(gui.main, ["--measure", "60"])
    assert code == 0 and title.endswith("NORMAL") and "SHIFT 5" not in title
    assert text.count("FINAL RESULT") == screen.count("FINAL RESULT") == 1
    assert "FINAL RESULT, NORMAL: 72 bpm" in text and "72" in screen and "NORMAL" in screen


def test_command_compare():
    code, text, title, screen = run_command(gui.main, ["--measure", "60", "--compare"])
    assert code == 0 and "NORMAL and SHIFT 5" in title and screen.count("72") == 2
    assert text.count("FINAL RESULT") == 2 and "Same recording, same frames" in text
    table = text.split("Same recording")[1]
    assert table.count("5 of 5 folds agree") == 4      # the final HR and the old one
    print("\n".join(table.splitlines()[1:]))


def test_measurement_log():
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as folder:
        log = gui.ReadingLog(Path(folder), True)
        engine = run_measurement(FakeSource(even_times(25)), 20.0, on_reading=log)
        with contextlib.redirect_stdout(io.StringIO()):
            finished(engine)
            engine.stop()
        log.close()
        rows = list(csv.DictReader(next(Path(folder).glob("*.csv")).open(encoding="utf-8")))
    assert len(rows) == 1 and None not in rows[0] and None not in rows[0].values()
    got = [rows[0][name] for name in ("method", "kind", "confidence", "usable_s")]
    assert got == ["NORMAL", "final", "low", "20.0"], got
    got = [rows[0][name] for name in ("hr_bpm", "folds_agree", "folds_used", "old_hr_bpm", "old_folds_agree")]
    assert got == ["72.0", "5", "1 2 3 4 5", "72.0", "5"], got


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
