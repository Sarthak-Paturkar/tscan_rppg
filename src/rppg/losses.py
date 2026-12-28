"""Training loss.

Toolbox TS-CAN uses plain MSE between the predicted and the label first-difference pulse, frame by frame.
We use the same MSE but skip label samples marked invalid (label_mask False). In this dataset that is
only a segment's last frame (the difference to the next frame would cross a timing gap), so it touches
almost no samples; it just avoids training on a value that is undefined.
"""
from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """pred, target, mask: same number of elements (pred may be (N, 1)). Mean over valid samples."""
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    if mask is None:
        return torch.mean((pred - target) ** 2)
    m = mask.reshape(-1).to(pred.dtype)
    return torch.sum(m * (pred - target) ** 2) / m.sum().clamp_min(1.0)


LOSSES = {"masked_mse": masked_mse, "mse": lambda p, t, m=None: masked_mse(p, t, None)}
