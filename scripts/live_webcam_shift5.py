"""Heart rate from the webcam: one continuous 60 s measurement with TS-CAN, five folds and shift 5.

    python scripts/live_webcam_shift5.py                     built-in camera
    python scripts/live_webcam_shift5.py --camera 1 --log    another camera, result always saved

First 60 s are recorded, then the camera goes off and the models run once. The final HR is the median of the folds that
agree (see README.md). After closing the window, the terminal asks for your oximeter average. It is only saved and compared.
Saved in results/live_shift5/webcam_results.csv: with --log every result, else only results with an oximeter value. Close with Q, Esc or the window's X. No picture or video is ever saved.
Research software, not a medical device.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from rppg.inference import window  # noqa: E402
from rppg.inference.live import MEASURE_S, CameraSource, MeasureEngine, ReplaySource  # noqa: E402
from rppg.inference.predictor import HeartRatePredictor, load_folds  # noqa: E402
from rppg.inference.records import REPLAY_FILE, WEBCAM_FILE, ask_oximeter, oximeter_value  # noqa: E402

TITLE = f"TS-CAN {MEASURE_S:.0f}-second measurement - {window.METHOD}"
LOG_FOLDER = ROOT / "results" / "live_shift5"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="0 is usually the built-in camera")
    ap.add_argument("--measure", type=float, choices=[MEASURE_S], default=MEASURE_S, metavar=f"{MEASURE_S:.0f}",
                    help=f"may be left out: a measurement always takes {MEASURE_S:.0f} s")
    ap.add_argument("--replay", type=Path, help="a recorded video instead of the camera")
    ap.add_argument("--no-window", action="store_true", help="with --replay: only print the result")
    ap.add_argument("--log", action="store_true", help="always save the result in results/live_shift5/ (numbers only)")
    ap.add_argument("--oximeter", type=oximeter_value, help="oximeter average, if you know it already. Never changes the result")
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    args = ap.parse_args()
    if args.no_window and not args.replay:
        ap.error("--no-window needs --replay")
    if args.replay and not args.replay.exists():
        ap.error(f"file not found: {args.replay}")
    return args


def main() -> int:
    args = parse_args()
    folds = load_folds(args.checkpoints)
    print(f"Models: {', '.join(f.name for f in folds)}, {window.METHOD}\n{window.NOTICE}")
    source = ReplaySource(args.replay) if args.replay else CameraSource(args.camera)
    engine = MeasureEngine(source, HeartRatePredictor(folds), args.measure)
    engine.start()
    try:
        if args.no_window:
            while not engine.done.wait(0.2):
                pass
        else:
            window.show_window(engine, TITLE)
    except KeyboardInterrupt:
        pass
    finally:
        view = engine.view()
        still_running = engine.stop()
        cv2.destroyAllWindows()
    if view.final:
        window.print_final(view.final)
        # only now, when the result is final
        oximeter = args.oximeter if args.oximeter is not None or args.replay else ask_oximeter()
        if oximeter is not None and view.final.hr is not None:
            print(f"Your oximeter: {oximeter:.1f} bpm, difference {view.final.hr - oximeter:+.1f} bpm")
        if args.log or oximeter is not None:
            print(f"Saved in: {window.save_log(LOG_FOLDER, view.final, oximeter, REPLAY_FILE if args.replay else WEBCAM_FILE)}")
    window.print_camera(engine.stats())
    if still_running:
        print(f"These threads did not stop in time: {', '.join(still_running)}")
    if view.error:
        print(f"Stopped: {view.error} No final HR.")
    elif not view.final:
        print(engine.unfinished())
    return 0 if view.final and not still_running else 1


if __name__ == "__main__":
    sys.exit(main())
