"""Different ways of giving the frames of one unbroken part to a trained TS-CAN model.

TS-CAN shares information only inside groups of 10 consecutive frames. Which frames form a group depends on
where a model call starts, so a frame can get a different prediction when the start moves by 5 frames.

  none      groups from frame 0, as in predictor.py
  stride90  180-frame windows every 90 frames. All starts are multiples of 10: the same groups as "none"
  stride45  180-frame windows every 45 frames. Every second window has groups moved by 5 frames
  shift5    one pass over frames 0 to n and one over 5 to n-5, averaged. The first and last 5 frames use pass 1

Inputs must already be normalised over the whole recording. Nothing is normalised again here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .predictor import HeartRatePredictor, find_folds

WINDOW = 180                # frames per model call, as in training
SHIFT = 5                   # half a group
STRIDES = {"stride90": 90, "stride45": 45}
MODES = ("none", "stride90", "stride45", "shift5")


def window_starts(n: int, stride: int) -> list[int]:
    """Starts of the windows for n >= WINDOW frames. A last window ending at frame n is added if needed."""
    starts = list(range(0, n - WINDOW + 1, stride))
    if starts[-1] != n - WINDOW:
        starts.append(n - WINDOW)
    return starts


def _run(model: torch.nn.Module, inputs: np.ndarray) -> np.ndarray:
    """One pass over consecutive frames, WINDOW frames per call."""
    device = next(model.parameters()).device
    return np.concatenate([model(x.to(device)).reshape(-1).cpu().numpy() for x in torch.from_numpy(inputs).split(WINDOW)])


@torch.inference_mode()
def predict_frames(model: torch.nn.Module, inputs: np.ndarray, mode: str) -> np.ndarray:
    """(n, 6, 36, 36) from ONE unbroken part, n a multiple of 10 -> n predictions."""
    n, depth = len(inputs), model.frame_depth
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, use one of {MODES}")
    if n == 0 or n % depth:
        raise ValueError(f"{n} frames is not a multiple of {depth}")
    if mode == "none" or n < WINDOW:
        return _run(model, inputs)
    if mode == "shift5":
        out = _run(model, inputs)
        out[SHIFT:n - SHIFT] = (out[SHIFT:n - SHIFT] + _run(model, inputs[SHIFT:n - SHIFT])) / 2
        return out
    total, count = np.zeros(n), np.zeros(n)
    for a in window_starts(n, STRIDES[mode]):
        total[a:a + WINDOW] += _run(model, inputs[a:a + WINDOW])
        count[a:a + WINDOW] += 1
    return (total / count).astype(np.float32)


class Shift5Predictor(HeartRatePredictor):
    """HeartRatePredictor whose folds use "shift5". Scaling, averaging and the HR calculation are inherited."""

    def model_output(self, inputs: np.ndarray) -> np.ndarray:
        """(n, 6, 36, 36) from one unbroken part, n a multiple of 10 -> (folds, n)."""
        return np.stack([predict_frames(f.model, inputs, "shift5") for f in self.folds])


def find_five_folds(where: Path, only: int | None = None):
    """find_folds(), but stops if one of the five folds is missing. One chosen fold or file is still allowed."""
    folds, notes = find_folds(where, only)
    missing = sorted(set(range(5)) - {f.number for f in folds})
    if only is None and not Path(where).is_file() and (missing or len(folds) != 5):
        details = "\n".join(notes)
        raise SystemExit(f"All five checkpoints are needed in {where}. "
                         f"Missing or unusable: {', '.join(f'tscan_fold{k}.pth' for k in missing) or 'see below'}\n{details}")
    return folds, notes
