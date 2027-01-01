"""Step A0: record the software and hardware this machine offers, and test the compute device.

    python scripts/check_env.py                 # auto: GPU if available, else CPU
    python scripts/check_env.py --device cpu

Prints a short report and saves it as JSON under <results>/checks/. Changes nothing else.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from rppg.utils.config import load_config, resolve_results_root  # noqa: E402
from rppg.utils.device import describe_device, get_device  # noqa: E402


def version(mod: str) -> str:
    try:
        return getattr(importlib.import_module(mod), "__version__", "installed")
    except ImportError:
        return "MISSING"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="tscan_ubfc_cv5.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="results folder (default from config)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(args.device)
    info = describe_device(device)
    info["packages"] = {m: version(m) for m in ["numpy", "scipy", "pandas", "tqdm", "matplotlib", "cv2"]}

    # A small conv workload the size of one TS-CAN batch (4 windows x 180 frames, 3 x 36 x 36), run
    # forward + backward. It proves the device works and gives a first speed figure.
    x = torch.randn(720, 3, 36, 36, device=device, requires_grad=True)
    conv = torch.nn.Conv2d(3, 32, 3, padding=1).to(device)
    for _ in range(2):                                        # warm-up
        conv(x).tanh().sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        conv(x).tanh().sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    info["conv_test_ms_per_iter"] = round((time.perf_counter() - t0) / 10 * 1000, 2)
    info["checked_at"] = datetime.now().isoformat(timespec="seconds")

    print("Environment")
    for k, v in info.items():
        print(f"  {k:24s} {v}")
    missing = [m for m, v in info["packages"].items() if v == "MISSING" and m not in ("cv2", "matplotlib")]
    ok = not missing
    print("\nRESULT:", "PASS" if ok else f"FAIL, missing packages: {missing}")

    out = resolve_results_root(cfg, args.out) / "checks"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"env_{info['host']}_{datetime.now():%Y%m%d_%H%M%S}.json"
    f.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("saved:", f)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
