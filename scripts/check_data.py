"""Step A1: prove the dataset is complete, undamaged and loads exactly as the training code will see it.

    python scripts/check_data.py                       # data folder found from the config
    python scripts/check_data.py --data-root /path/to/UBFC_TS_CAN_Ready
    python scripts/check_data.py --skip-checksums      # faster, skips the file fingerprint check

Checks, in order (each prints PASS/FAIL):
  1. files      every file the code reads is there; SHA-256 matches data_checksums.csv (made on the laptop
                from the original data), so nothing was damaged or left out in the copy
  2. arrays     per subject: motion/appearance shapes and dtypes, same frame count as the signals
  3. windows    every valid window in windows.csv loads: shape (180, 6, 36, 36), no NaN/Inf, one segment,
                label mask and motion mask counts and frame rate agree with the manifest
  4. splits     cv5 and 30_12: train/val/test never share a subject, all 42 used, cv5 tests each once
  5. torch      the PyTorch Dataset + DataLoader give the expected batch shapes on this device

Only reads the dataset. Writes one JSON report under <results>/checks/. Exit code 0 = all PASS.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from rppg.data import UBFCWindows, check_protocol, flatten_frames, get_split, load_reference_loader  # noqa: E402
from rppg.utils.config import REPO_ROOT, load_config, resolve_data_root, resolve_results_root  # noqa: E402
from rppg.utils.device import describe_device, get_device  # noqa: E402
from rppg.utils.seed import set_seed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_checksums import sha256  # noqa: E402


class Report:
    def __init__(self):
        self.sections = {}

    def add(self, name: str, problems: list[str], facts: dict) -> bool:
        ok = not problems
        self.sections[name] = {"pass": ok, "problems": problems[:50], "n_problems": len(problems), **facts}
        print(f"\n[{'PASS' if ok else 'FAIL'}] {name}")
        for k, v in facts.items():
            print(f"    {k}: {v}")
        for p in problems[:15]:
            print(f"    ! {p}")
        if len(problems) > 15:
            print(f"    ! ... and {len(problems) - 15} more (see the JSON report)")
        return ok


def check_files(root: Path, checksum_file: Path, skip: bool) -> tuple[list[str], dict]:
    problems, facts = [], {}
    if not checksum_file.exists():
        return [f"{checksum_file} not found (run scripts/make_checksums.py on the laptop)"], facts
    with open(checksum_file, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t0, done, nbytes = time.time(), 0, 0
    for i, r in enumerate(rows, 1):
        p = root / r["path"]
        if not p.exists():
            problems.append(f"missing: {r['path']}")
            continue
        size = p.stat().st_size
        if size != int(r["bytes"]):
            problems.append(f"size differs: {r['path']} has {size} bytes, expected {r['bytes']}")
            continue
        if not skip:
            if sha256(p) != r["sha256"]:
                problems.append(f"content differs (SHA-256): {r['path']}")
            print(f"\r    fingerprint {i}/{len(rows)}", end="", flush=True)
        done += 1
        nbytes += size
    if not skip:
        print()
    facts.update(files_listed=len(rows), files_ok=done - len([p for p in problems if "SHA" in p]),
                 gigabytes=round(nbytes / 1e9, 2), sha256_checked=not skip,
                 seconds=round(time.time() - t0, 1))
    return problems, facts


def check_arrays(reader, root: Path, size: int) -> tuple[list[str], dict]:
    problems, frames = [], 0
    for sid in reader.subjects():
        mot = np.load(root / "motion" / str(size) / f"{sid}.npy", mmap_mode="r")
        app = np.load(root / "appearance" / str(size) / f"{sid}.npy", mmap_mode="r")
        mval = np.load(root / "motion" / str(size) / f"{sid}_valid.npy")
        sig = np.load(root / "processed_signals" / sid / "signals.npz")
        n = len(sig["t_orig"])
        for name, a in (("motion", mot), ("appearance", app)):
            if a.shape != (n, 3, size, size):
                problems.append(f"{sid} {name} shape {a.shape}, expected ({n}, 3, {size}, {size})")
            if a.dtype != np.float32:
                problems.append(f"{sid} {name} dtype {a.dtype}, expected float32")
        for key in ("bvp_diffnormalized", "label_valid", "bvp_standardized", "segment_id"):
            if len(sig[key]) != n:
                problems.append(f"{sid} signals.npz '{key}' has {len(sig[key])} samples, video has {n} frames")
        if len(mval) != n:
            problems.append(f"{sid} motion valid mask has {len(mval)} entries, expected {n}")
        frames += n
    return problems, {"subjects": len(reader.subjects()), "frames_total": frames}


def check_windows(reader, root: Path, size: int, kinds: list[str], chunk: int) -> tuple[list[str], dict]:
    problems, facts = [], {}
    mval_cache = {}
    for kind in kinds:
        w = reader.windows(kind=kind, valid_only=True)
        w = w.assign(_sn=w.subject.str.replace("subject", "").astype(int)).sort_values(["_sn", "start"])
        n_bad_before = len(problems)
        fs_list = []
        for _, row in w.iterrows():
            tag = row.window_id
            try:
                x = reader.get_window(row)
            except Exception as e:   # noqa: BLE001  any failure to load is a problem to report
                problems.append(f"{tag}: cannot load ({e})")
                continue
            inp, lab, msk = x["inputs"], x["label"], x["label_mask"]
            if inp.shape != (chunk, 6, size, size) or inp.dtype != np.float32:
                problems.append(f"{tag}: inputs {inp.shape} {inp.dtype}")
            if not np.isfinite(inp).all():
                problems.append(f"{tag}: inputs contain NaN/Inf")
            if lab.shape != (chunk,) or msk.shape != (chunk,):
                problems.append(f"{tag}: label {lab.shape} mask {msk.shape}")
            if not np.isfinite(lab[msk]).all():
                problems.append(f"{tag}: label NaN/Inf where mask says valid")
            if int((~msk).sum()) != int(row.n_label_masked):
                problems.append(f"{tag}: {int((~msk).sum())} masked labels, manifest says {row.n_label_masked}")
            if row.subject not in mval_cache:
                mval_cache = {row.subject: np.load(root / "motion" / str(size) / f"{row.subject}_valid.npy")}
            n_mot = int((~mval_cache[row.subject][int(row.start):int(row.end)].astype(bool)).sum())
            if n_mot != int(row.n_motion_masked):
                problems.append(f"{tag}: {n_mot} masked motion frames, manifest says {row.n_motion_masked}")
            if abs(x["fs"] - row.fs_est) > 1e-6 * row.fs_est:
                problems.append(f"{tag}: frame rate {x['fs']:.6f} vs manifest {row.fs_est:.6f}")
            if abs(float(x["t"][0]) - row.t_start) > 1e-3:
                problems.append(f"{tag}: first timestamp {x['t'][0]} vs manifest {row.t_start}")
            fs_list.append(float(x["fs"]))
        facts[f"{kind}_valid_windows"] = len(w)
        facts[f"{kind}_windows_with_problems"] = len({p.split(":")[0] for p in problems[n_bad_before:]})
        if fs_list:
            facts[f"{kind}_fps_range"] = [round(min(fs_list), 2), round(max(fs_list), 2)]
    return problems, facts


def check_splits(root: Path, reader) -> tuple[list[str], dict]:
    problems, facts = [], {}
    all_subj = reader.subjects()
    for protocol in ("cv5", "30_12"):
        problems += check_protocol(root, protocol, all_subj)
    w = reader.windows(kind="nonoverlap", valid_only=True)
    counts = {}
    for r in range(5):
        s = get_split(root, "cv5", r)
        counts[f"cv5_round{r}"] = {k: f"{len(v)} subj / {int(w.subject.isin(v).sum())} win" for k, v in s.items()}
    s = get_split(root, "30_12", 0)
    counts["30_12"] = {k: f"{len(v)} subj / {int(w.subject.isin(v).sum())} win" for k, v in s.items()}
    facts["windows_per_split"] = counts
    return problems, facts


def check_torch(root: Path, reader, cfg: dict, device) -> tuple[list[str], dict]:
    problems, facts = [], {}
    d = cfg["data"]
    split = get_split(root, d["protocol"], d["rounds"][0])
    t0 = time.time()
    ds = UBFCWindows(root, split["train"], window_kind=d["window_kind"], img_size=d["img_size"],
                     preload=d.get("preload", True), reader=reader)
    facts["train_round0"] = ds.summary()
    facts["preload_seconds"] = round(time.time() - t0, 1)
    g = torch.Generator().manual_seed(cfg["train"]["seed"])
    bs = cfg["train"]["batch_size"]
    dl = DataLoader(ds, batch_size=bs, shuffle=True, generator=g, num_workers=0, drop_last=False)
    batch = next(iter(dl))
    fd = cfg["model"]["frame_depth"]
    x, y, m = flatten_frames(batch, fd)
    x, y, m = x.to(device), y.to(device), m.to(device)
    exp = (bs * d["chunk_length"], 6, d["img_size"], d["img_size"])
    if tuple(x.shape) != exp:
        problems.append(f"flattened inputs {tuple(x.shape)}, expected {exp}")
    if tuple(y.shape) != (bs * d["chunk_length"],):
        problems.append(f"flattened labels {tuple(y.shape)}")
    facts["batch_inputs"] = list(batch["inputs"].shape)
    facts["flattened_inputs"] = list(x.shape)
    facts["flattened_labels"] = list(y.shape)
    facts["batch_fs"] = [round(float(v), 2) for v in batch["fs"]]
    facts["device"] = str(x.device)
    # channel statistics over the whole training set: motion and appearance should be near mean 0, std ~1
    if ds.preload:
        X = ds._x
        mean = X.mean(axis=(0, 1, 3, 4), dtype=np.float64)
        std = X.std(axis=(0, 1, 3, 4), dtype=np.float64)
        facts["channel_mean_motion_RGB"] = np.round(mean[:3], 3).tolist()
        facts["channel_std_motion_RGB"] = np.round(std[:3], 3).tolist()
        facts["channel_mean_appearance_RGB"] = np.round(mean[3:], 3).tolist()
        facts["channel_std_appearance_RGB"] = np.round(std[3:], 3).tolist()
        lab = ds._y[ds._m]
        facts["label_mean_std"] = [round(float(lab.mean()), 3), round(float(lab.std()), 3)]
        if (std == 0).any():
            problems.append("a channel is constant over the training set")
    return problems, facts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="tscan_ubfc_cv5.json")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="results folder (default from config)")
    ap.add_argument("--checksums", default=str(REPO_ROOT / "data_checksums.csv"))
    ap.add_argument("--skip-checksums", action="store_true", help="check file sizes only")
    ap.add_argument("--expect-windows", type=int, default=397,
                    help="valid non-overlapping windows expected (397 per the dataset README)")
    ap.add_argument("--kinds", default="nonoverlap,stride90",
                    help="window kinds to load, comma separated (default: both lists in windows.csv)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["train"]["seed"])
    root = resolve_data_root(cfg, args.data_root)
    device = get_device(args.device)
    size, chunk = cfg["data"]["img_size"], cfg["data"]["chunk_length"]
    print(f"data root : {root}\ndevice    : {device}\nconfig    : {cfg['_config_path']}")

    reader = load_reference_loader(root)
    known_kinds = sorted(reader.windows_table.window_kind.unique())
    kinds = [k for k in args.kinds.split(",") if k in known_kinds]

    rep = Report()
    t_start = time.time()
    rep.add("1 files", *check_files(root, Path(args.checksums), args.skip_checksums))
    rep.add("2 arrays", *check_arrays(reader, root, size))
    p, f = check_windows(reader, root, size, kinds, chunk)
    n = f.get("nonoverlap_valid_windows")
    if n != args.expect_windows:
        p.insert(0, f"{n} valid non-overlapping windows, expected {args.expect_windows}")
    rep.add("3 windows", p, f)
    rep.add("4 splits", *check_splits(root, reader))
    rep.add("5 torch", *check_torch(root, reader, cfg, device))

    all_ok = all(s["pass"] for s in rep.sections.values())
    print(f"\nRESULT: {'ALL PASS' if all_ok else 'FAIL'}  ({time.time() - t_start:.0f} s)")

    out = resolve_results_root(cfg, args.out) / "checks"
    out.mkdir(parents=True, exist_ok=True)
    info = describe_device(device)
    f = out / f"data_check_{info['host']}_{datetime.now():%Y%m%d_%H%M%S}.json"
    f.write_text(json.dumps({"result": "PASS" if all_ok else "FAIL", "data_root": str(root),
                             "environment": info, "sections": rep.sections}, indent=2, default=str),
                 encoding="utf-8")
    print("saved:", f)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
