"""Heart rate from a recorded face video as in predict_video.py, but with "shift5" model output.

    python scripts/predict_video_shift5.py input_videos/my_video.mp4
    python scripts/predict_video_shift5.py input_videos/my_video.mp4 --oximeter 76

Every fold looks at the frames twice, the second time with its groups of 10 frames moved by 5, and both passes are
averaged. Each fold's wave is then scaled, the waves are averaged, and the HR is calculated as in predict_video.py.
The models need about twice the time. It is not known whether this makes the HR more accurate.

All options are those of predict_video.py. Saved in results/predictions_shift5/VIDEO_NAME/. No picture of the face.
Research software, not a medical device.
"""
from __future__ import annotations

import sys

import predict_video as video   # also makes src/ importable
from rppg.inference.frame_modes import Shift5Predictor, find_five_folds

OUT = video.ROOT / "results" / "predictions_shift5"


def configure() -> None:
    """Put the shift-5 predictor into predict_video, in memory only."""
    video.__doc__ = __doc__
    video.find_folds, video.HeartRatePredictor = find_five_folds, Shift5Predictor


def main() -> int:
    configure()
    sys.argv[1:1] = ["--out", str(OUT)]             # first, so that the user's own --out replaces it
    print("Frame mode: shift5")
    return video.main()


if __name__ == "__main__":
    sys.exit(main())
