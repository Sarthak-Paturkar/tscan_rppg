"""Shift 5: how every fold looks at the frames of one unbroken part. There is no other way in these programs.

TS-CAN shares information only inside groups of 10 consecutive frames. Which frames form a group depends on where
a pass starts, so every fold runs twice, the second time with its groups moved by 5 frames:

  pass 1  frames 0 to n
  pass 2  frames 5 to n-5

Both are averaged frame by frame. The first and last 5 frames have pass 1 only.
Inputs must already be normalised over the whole recording. Nothing is normalised again here.
"""
from __future__ import annotations

import numpy as np
import torch

WINDOW = 180                # frames per model call, as in training
SHIFT = 5                   # half a group


def _run(model: torch.nn.Module, inputs: np.ndarray) -> np.ndarray:
    """One pass over consecutive frames, WINDOW frames per call."""
    device = next(model.parameters()).device
    return np.concatenate([model(x.to(device)).reshape(-1).cpu().numpy() for x in torch.from_numpy(inputs).split(WINDOW)])


@torch.inference_mode()
def predict_shift5(model: torch.nn.Module, inputs: np.ndarray) -> np.ndarray:
    """(n, 6, 36, 36) from ONE unbroken part -> n predictions. n: a multiple of 10, at least 20."""
    n, depth = len(inputs), model.frame_depth
    if n % depth or n < 2 * depth:
        raise ValueError(f"{n} frames: shift 5 needs a multiple of {depth} and at least {2 * depth}")
    out = _run(model, inputs)
    out[SHIFT:n - SHIFT] = (out[SHIFT:n - SHIFT] + _run(model, inputs[SHIFT:n - SHIFT])) / 2
    return out
