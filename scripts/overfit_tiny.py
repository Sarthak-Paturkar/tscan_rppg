"""Step A4: can the network learn at all? Train on 2 windows until it memorises them.

    python scripts/overfit_tiny.py                 # 400 steps (about 1 min on the GPU)
    python scripts/overfit_tiny.py --steps 40      # quick code check (laptop CPU)

Why: a correct network with a correct loss and correct labels can memorise 2 windows almost perfectly.
If it can't, something is wired wrong (inputs, labels, shapes, loss), and a 30-epoch run would only
waste GPU hours. Dropout is switched off and the learning rate is fixed (1e-3) so that nothing but a
bug can stop it. The 2 windows come from round 0's TRAINING subjects.

PASS when: the loss falls below 5% of its starting value, and the HR of the memorised prediction is within
3 bpm of the label HR on both windows.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rppg.data import UBFCWindows, flatten_frames, get_split  # noqa: E402
from rppg.eval import fft_hr, to_pulse  # noqa: E402
from rppg.losses import masked_mse  # noqa: E402
from rppg.models import build_model  # noqa: E402
from rppg.utils.config import load_config, resolve_data_root, resolve_results_root  # noqa: E402
from rppg.utils.device import describe_device, get_device  # noqa: E402
from rppg.utils.seed import set_seed  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="tscan_ubfc_cv5.json")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    cfg["model"]["dropout_rate1"] = cfg["model"]["dropout_rate2"] = 0.0
    set_seed(cfg["train"]["seed"])
    root = resolve_data_root(cfg, args.data_root)
    device = get_device(args.device)
    print(f"device {device}, data {root}")

    subj = get_split(root, cfg["data"]["protocol"], cfg["data"]["rounds"][0])["train"][:2]
    ds = UBFCWindows(root, subj, cfg["data"]["window_kind"], cfg["data"]["img_size"], preload=True, verbose=False)
    idx = [0, int(np.flatnonzero(ds.meta.subject == subj[1])[0])]          # first window of each subject
    batch = {k: torch.stack([ds[i][k] for i in idx]) for k in ("inputs", "label", "label_mask")}
    fd = cfg["model"]["frame_depth"]
    x, y, m = (t.to(device) for t in flatten_frames(batch, fd))
    print("windows:", ", ".join(ds.meta.window_id.iloc[i] for i in idx))

    model = build_model(cfg).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    hist = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = masked_mse(model(x), y, m)
        loss.backward()
        opt.step()
        hist.append(loss.item())
        if step == 1 or step % max(1, args.steps // 10) == 0:
            print(f"step {step:4d}  loss {loss.item():.5f}")
    secs = time.time() - t0

    model.eval()
    with torch.no_grad():
        p = model(x).reshape(len(idx), -1).cpu().numpy()
    lab = np.where(batch["label_mask"].numpy(), batch["label"].numpy(), 0.0)
    hr = []
    for k, i in enumerate(idx):
        fs = float(ds.meta.fs_est.iloc[i])
        hr.append((fft_hr(to_pulse(p[k], fs, True), fs), fft_hr(to_pulse(lab[k], fs, True), fs)))
    ratio = hist[-1] / hist[0]
    ok = ratio < 0.05 and all(abs(a - b) <= 3 for a, b in hr)
    print(f"\nloss {hist[0]:.4f} -> {hist[-1]:.5f} ({ratio * 100:.2f}% of start) in {secs:.0f} s")
    for (a, b), i in zip(hr, idx):
        print(f"  {ds.meta.window_id.iloc[i]}: HR predicted {a:.1f}, label {b:.1f} bpm")
    print("RESULT:", "PASS" if ok else "FAIL (loss did not fall enough or HR does not match)")

    out = resolve_results_root(cfg, args.out) / "checks"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"overfit_tiny_{datetime.now():%Y%m%d_%H%M%S}.json"
    f.write_text(json.dumps({"result": "PASS" if ok else "FAIL", "steps": args.steps, "lr": args.lr,
                             "loss_start": hist[0], "loss_end": hist[-1], "seconds": secs,
                             "hr_pred_label": hr, "windows": [ds.meta.window_id.iloc[i] for i in idx],
                             "loss_curve": hist[::max(1, len(hist) // 100)],
                             "environment": describe_device(device)}, indent=2), encoding="utf-8")
    print("saved:", f)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
