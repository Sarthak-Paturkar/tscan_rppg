"""Training loop for one round of a protocol (rPPG-Toolbox TscanTrainer settings).

Per round:
  * data: the round's train and validation subjects only. Test subjects are never loaded here.
  * each batch: B windows (B, 180, 6, 36, 36) -> flattened to (B*180, 6, 36, 36) frames
  * loss: masked MSE on the DiffNormalized label; optimiser AdamW (lr 9e-3, weight decay 0);
    OneCycleLR over all steps (toolbox)
  * after every epoch: validation loss + validation HR error (subject and window level, same scorer as the
    final test). The epoch with the lowest validation LOSS is kept as best.pth (toolbox model selection);
    the HR errors are logged for information.

Writes to the run folder: config.json, environment.json, split.json, log.csv (one row per epoch),
best.pth, last.pth, val_predictions_best.npz, summary.json.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..data import UBFCWindows, flatten_frames, get_split, load_reference_loader
from ..eval import evaluate
from ..losses import LOSSES
from ..models import build_model, count_parameters
from ..utils.device import describe_device
from ..utils.seed import set_seed, worker_seed


@torch.no_grad()
def predict(model, ds, device, batch_size: int = 4, frame_depth: int = 10):
    """Predictions for every window of ds, in ds order: returns pred, label, mask arrays (n, 180), mean loss."""
    model.eval()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    preds, labels, masks, losses, ns = [], [], [], [], []
    for batch in dl:
        x, y, m = flatten_frames(batch, frame_depth)
        x, y, m = x.to(device, non_blocking=True), y.to(device), m.to(device)
        p = model(x).reshape(-1)
        L = batch["inputs"].shape[1]
        losses.append(LOSSES["masked_mse"](p, y, m).item())
        ns.append(int(m.sum()))
        preds.append(p.cpu().numpy().reshape(-1, L))
        labels.append(batch["label"].numpy())
        masks.append(batch["label_mask"].numpy())
    return (np.concatenate(preds), np.concatenate(labels), np.concatenate(masks),
            float(np.average(losses, weights=ns)))


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def train_round(cfg: dict, data_root, round_: int, run_dir: Path, device, epochs: int | None = None,
                max_train_windows: int | None = None, max_val_windows: int | None = None,
                log=print) -> dict:
    d, tr, ev = cfg["data"], cfg["train"], cfg["eval"]
    epochs = int(epochs or tr["epochs"])
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(tr["seed"] + round_, tr.get("deterministic", True))

    split = get_split(data_root, d["protocol"], round_)
    _write_json(run_dir / "config.json", cfg)
    _write_json(run_dir / "split.json", {"protocol": d["protocol"], "round": round_, **split})
    env = describe_device(device)
    _write_json(run_dir / "environment.json", env)
    log(f"run folder: {run_dir}")
    log(f"device: {env['device']} {env.get('gpu_name', '')}  torch {env['torch']}")
    log(f"{d['protocol']} round {round_}: train {len(split['train'])} subjects, val {len(split['val'])}, "
        f"test {len(split['test'])} (test not loaded)")

    reader = load_reference_loader(data_root)
    t0 = time.time()
    train_ds = UBFCWindows(data_root, split["train"], d["window_kind"], d["img_size"], d.get("preload", True), reader)
    val_ds = UBFCWindows(data_root, split["val"], d["window_kind"], d["img_size"], d.get("preload", True), reader)
    if max_train_windows:
        train_ds = Subset(train_ds, range(min(max_train_windows, len(train_ds))))
    val_meta = val_ds.meta
    if max_val_windows:
        val_meta = val_ds.meta.iloc[:max_val_windows]
        val_ds = Subset(val_ds, range(min(max_val_windows, len(val_ds))))
    log(f"loaded {len(train_ds)} train / {len(val_ds)} val windows in {time.time() - t0:.0f} s")

    g = torch.Generator().manual_seed(tr["seed"] + round_)
    train_dl = DataLoader(train_ds, batch_size=tr["batch_size"], shuffle=True, generator=g,
                          num_workers=tr.get("num_workers", 0), worker_init_fn=worker_seed,
                          pin_memory=device.type == "cuda", drop_last=False)

    model = build_model(cfg).to(device)
    fd = cfg["model"]["frame_depth"]
    log(f"model {cfg['model']['name']}: {count_parameters(model):,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr.get("weight_decay", 0.0))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tr["lr"], epochs=epochs,
                                                steps_per_epoch=len(train_dl))
    loss_fn = LOSSES[tr.get("loss", "masked_mse")]

    fields = ["epoch", "train_loss", "val_loss", "val_mae_subject", "val_rmse_subject", "val_mae_window",
              "lr_end", "epoch_seconds", "is_best"]
    log_f = open(run_dir / "log.csv", "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_f, fieldnames=fields)
    writer.writeheader()
    best = {"val_loss": float("inf"), "epoch": -1}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_train = time.time()
    try:
        for ep in range(epochs):
            model.train()
            t_ep = time.time()
            tl, tn = 0.0, 0
            for batch in train_dl:
                x, y, m = flatten_frames(batch, fd)
                x, y, m = x.to(device, non_blocking=True), y.to(device), m.to(device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y, m)
                loss.backward()
                opt.step()
                sched.step()
                k = int(m.sum())
                tl += loss.item() * k
                tn += k
            pv, yv, mv, vloss = predict(model, val_ds, device, tr["batch_size"], fd)
            res = evaluate(pv, yv, mv, val_meta, pred_is_diff=True, ev=ev)
            ms, mw = res["metrics"]["subject"]["vs_label_fft"], res["metrics"]["window"]["vs_label_fft"]
            is_best = vloss < best["val_loss"]
            row = dict(epoch=ep, train_loss=tl / max(tn, 1), val_loss=vloss, val_mae_subject=ms["MAE"],
                       val_rmse_subject=ms["RMSE"], val_mae_window=mw["MAE"], lr_end=sched.get_last_lr()[0],
                       epoch_seconds=time.time() - t_ep, is_best=is_best)
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
            log_f.flush()
            state = {"model": model.state_dict(), "epoch": ep, "val_loss": vloss, "config": cfg}
            torch.save(state, run_dir / "last.pth")
            if is_best:
                best = {"val_loss": vloss, "epoch": ep, "val_mae_subject": ms["MAE"], "val_mae_window": mw["MAE"]}
                torch.save(state, run_dir / "best.pth")
                np.savez_compressed(run_dir / "val_predictions_best.npz", pred=pv, label=yv, mask=mv,
                                    window_id=val_meta.window_id.to_numpy())
            log(f"epoch {ep + 1:2d}/{epochs}  train {row['train_loss']:.4f}  val {vloss:.4f}  "
                f"val HR MAE subj {ms['MAE']:5.2f} win {mw['MAE']:5.2f} bpm  "
                f"{row['epoch_seconds']:.0f} s{'  *best' if is_best else ''}")
    finally:
        log_f.close()

    summary = {"round": round_, "epochs": epochs, "best": best,
               "train_windows": len(train_ds), "val_windows": len(val_ds),
               "train_seconds": round(time.time() - t_train, 1),
               "seconds_per_epoch": round((time.time() - t_train) / max(epochs, 1), 1)}
    if device.type == "cuda":
        summary["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    _write_json(run_dir / "summary.json", summary)
    log(f"done: best epoch {best['epoch'] + 1} (val loss {best['val_loss']:.4f}), "
        f"{summary['seconds_per_epoch']} s/epoch" + (f", peak GPU {summary['peak_gpu_memory_gb']} GB"
                                                       if "peak_gpu_memory_gb" in summary else ""))
    return summary
