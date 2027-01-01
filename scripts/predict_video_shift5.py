"""Heart rate from a recorded face video, with TS-CAN, five folds and shift 5.

    python scripts/predict_video_shift5.py input_videos/my_video.mp4
    python scripts/predict_video_shift5.py input_videos/my_video.mp4 --oximeter 76

The final HR is the median of the folds that agree, by the same rule as for the webcam (see README.md).
--oximeter is only compared with the finished result. It never changes it.
Saved in results/predictions_shift5/VIDEO_NAME/: result.csv, hr_over_time.csv, plot.png, summary.json. No picture of the face.
Research software, not a medical device.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rppg.inference.predictor import HeartRatePredictor, load_folds  # noqa: E402
from rppg.inference.records import oximeter_value  # noqa: E402
from rppg.inference.video import print_result, save_result  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--oximeter", type=oximeter_value, default=None, help="oximeter HR, only for comparison")
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints", help="folder with the five folds")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "predictions_shift5")
    args = ap.parse_args()

    if not args.video.exists():
        print(f"File not found: {args.video}")
        return 2
    folds = load_folds(args.checkpoints)
    print(f"Models: {', '.join(f.name for f in folds)}, SHIFT 5")
    if re.fullmatch(r"subject\d+", args.video.resolve().parent.name):
        print("Note: this looks like a UBFC video. Most folds were trained on it, so this is not a fair test.")
    print("Reading the video and finding the face (about as long as the video itself) ...", flush=True)

    def progress(i, total):
        print(f"\r  frame {i}" + (f" of {total}" if total > 0 else ""), end="", flush=True)

    res = HeartRatePredictor(folds).predict(args.video, progress=progress)
    print()
    print_result(res, args.oximeter)
    out = args.out / args.video.stem
    save_result(out, res, args.video, [f.name for f in folds], args.oximeter)
    print(f"Saved in:        {out}")
    return 0 if res.hr is not None else 1


if __name__ == "__main__":
    sys.exit(main())
