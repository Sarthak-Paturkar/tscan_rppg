"""Config loading and path resolution.

Configs are JSON (no extra package needed on the server). A config may name a "base" file in the same
folder; its values are loaded first and then overridden key by key (nested dicts are merged).
Keys starting with "_" are comments and are ignored by the code.

Paths work on Windows and Linux: "~" is expanded, and forward slashes are fine on both.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]          # .../rppg_tscan
ENV_DATA_ROOT = "RPPG_DATA_ROOT"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    """Load a JSON config, following its "base" chain. Returns a plain dict."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / "configs" / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = _merge(base, cfg)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_data_root(cfg: dict | None = None, cli_value: str | None = None) -> Path:
    """Find the dataset folder. Order: --data-root, $RPPG_DATA_ROOT, then cfg["data"]["data_roots"] in order."""
    tried = []
    candidates = []
    if cli_value:
        candidates.append(("--data-root", cli_value))
    if os.environ.get(ENV_DATA_ROOT):
        candidates.append((ENV_DATA_ROOT, os.environ[ENV_DATA_ROOT]))
    for p in (cfg or {}).get("data", {}).get("data_roots", []):
        candidates.append(("config", p))
    for source, p in candidates:
        q = Path(os.path.expanduser(p))
        tried.append(f"{source}: {q}")
        if (q / "temporal_windows" / "windows.csv").exists():
            return q.resolve()
        if source != "config":          # an explicit path that is wrong is an error, not a fallback
            raise FileNotFoundError(f"{source} points to {q}, which has no temporal_windows/windows.csv")
    raise FileNotFoundError("Dataset folder not found. Tried:\n  " + "\n  ".join(tried)
                            + "\nPass --data-root <folder> or set RPPG_DATA_ROOT.")


def resolve_results_root(cfg: dict | None = None, cli_value: str | None = None) -> Path:
    """Folder for run outputs: --out, else the first cfg["output"]["results_roots"] entry whose parent exists."""
    if cli_value:
        return Path(os.path.expanduser(cli_value)).resolve()
    for p in (cfg or {}).get("output", {}).get("results_roots", ["results"]):
        q = Path(os.path.expanduser(p))
        if not q.is_absolute():
            q = REPO_ROOT / q
        if q.parent.exists():
            return q.resolve()
    return (REPO_ROOT / "results").resolve()
