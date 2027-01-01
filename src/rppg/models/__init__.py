"""Model registry: the config's model.name picks the class, so TS-CAN+ is a config change, not a code copy."""
from __future__ import annotations

from .tscan import TSCAN, TSM, AttentionMask, dense_input_size

MODELS = {"tscan": TSCAN}


def build_model(cfg: dict):
    m = dict(cfg["model"])
    name = m.pop("name")
    m = {k: v for k, v in m.items() if not k.startswith("_")}
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](img_size=cfg["data"]["img_size"], **m)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
