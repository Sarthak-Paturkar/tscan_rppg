"""Checks of the live heart rate code, without a camera. Runs without pytest:

    python tests/test_live.py                   everything
    python tests/test_live.py --only crops      only tests whose name contains "crops"

Simulated pulses show that the code does what it should, not how accurate it is on people.
Tests that need a recorded face are skipped if the video is missing.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rppg.inference import live  # noqa: E402
from rppg.inference import preprocess as pre  # noqa: E402
from rppg.inference.live import Crop, FaceFollower, Frame, LiveEngine, LiveError  # noqa: E402
from rppg.inference.postprocess import WindowHR  # noqa: E402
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
