"""Heart rate as in live_webcam.py, with the "shift5" frame mode for the final result.

    python scripts/live_webcam_shift5.py --measure 60        one continuous 60 s measurement, one final HR
    python scripts/live_webcam_shift5.py                     live readings, and a final result after 60 s
    python scripts/live_webcam_shift5.py --camera 1 --log    another camera, readings saved in results/live_shift5/

With --measure no model runs while recording. Without it, the live readings are the normal ones and only the
final result uses "shift5", which is too slow for every live reading. "shift5" means: every fold looks at the
frames twice, the second time with its groups of 10 frames moved by 5, and both passes are averaged. This
doubles the calculation time. It is not known whether it makes the HR more accurate.

All options and keys are those of live_webcam.py. No picture or video is ever saved.
Research software, not a medical device.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import live_webcam as live      # also makes src/ importable
from rppg.inference.frame_modes import Shift5Predictor, find_five_folds
from rppg.inference.live import Crop, FoldRecorder, LiveEngine
from rppg.inference.predictor import HeartRatePredictor

TITLE = "TS-CAN live heart rate - SHIFT 5 final result"
LOG_FOLDER = "live_shift5"
METHOD = "SHIFT 5"
FINAL_AFTER_S = 60.0            # live mode, without --measure


class SwitchPredictor(Shift5Predictor):
    """Normal model output, or "shift5" while `shift5` is True."""
    shift5 = False

    def model_output(self, inputs: np.ndarray) -> np.ndarray:
        if self.shift5:
            return super().model_output(inputs)
        return HeartRatePredictor.model_output(self, inputs)


class SwitchRecorder(FoldRecorder, SwitchPredictor):
    """The same, and it remembers every fold's output for the fold panel."""


class Shift5FinalEngine(LiveEngine):
    """LiveEngine that uses "shift5" for the final result only. Both kinds of reading run in the HR thread."""

    def _finish_measurement(self, crops: list[Crop]) -> None:
        self._predictor.shift5 = True
        try:
            super()._finish_measurement(crops)
        finally:
            self._predictor.shift5 = False


class Shift5Log(live.ReadingLog):
    """The normal log in its own folder, so the two programs' files can't be mixed up."""

    def __init__(self, folder: Path | None, measurement: bool = False):
        super().__init__(None if folder is None else folder.with_name(LOG_FOLDER), measurement)


def configure() -> None:
    """Put the parts above into live_webcam, in memory only."""
    live.__doc__, live.TITLE = __doc__, TITLE
    live.find_folds, live.FoldRecorder = find_five_folds, SwitchRecorder
    live.LiveEngine, live.ReadingLog = Shift5FinalEngine, Shift5Log
    live.METHOD, live.FINAL_AFTER_S = METHOD, FINAL_AFTER_S


def main() -> int:
    configure()
    return live.main()


if __name__ == "__main__":
    sys.exit(main())
