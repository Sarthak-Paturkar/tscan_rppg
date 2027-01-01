"""PyTorch Dataset over the prepared UBFC-rPPG windows.

Where the numbers come from
  The dataset folder ships its own reader, <data_root>/code/ubfc_tscan_loader.py. We load that file
  directly instead of re-implementing it, so the way a window is cut (which frames, which label
  samples, the mask, the frame rate) has a single source of truth shared with the data preparation.

One item = one 180-frame window:
  inputs      float32 (180, 6, 36, 36)  channels 0-2 motion (DiffNormalized), 3-5 appearance (Standardized)
  label       float32 (180,)            DiffNormalized BVP (first difference of the pulse, toolbox convention)
  label_mask  bool    (180,)            False = do not use this label sample (only at a segment's last frame)
  fs          float32 ()                this window's measured frame rate (about 30, or 23 for subjects 25-27)
  index       int64   ()                row in self.meta (subject, segment, start frame, reference HR, ...)

TS-CAN works on single frames, so the trainer flattens a batch (B, 180, 6, 36, 36) to (B*180, 6, 36, 36)
with flatten_frames(). The temporal shift (TSM) then regroups every 10 consecutive frames; 180 is a
multiple of 10, so a group never mixes two windows.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

META_COLUMNS = ["window_id", "subject", "segment_id", "start", "end", "t_start", "t_end",
                "fs_est", "hr_bvp_beats_bpm", "n_label_masked", "n_motion_masked"]


def load_reference_loader(data_root):
    """Import <data_root>/code/ubfc_tscan_loader.py and return an UBFCTSCANReady object."""
    data_root = Path(data_root)
    path = data_root / "code" / "ubfc_tscan_loader.py"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: the dataset folder must include code/ubfc_tscan_loader.py")
    name = "ubfc_tscan_loader"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
    return sys.modules[name].UBFCTSCANReady(str(data_root))


class UBFCWindows(Dataset):
    """Valid windows of the given subjects.

    preload=True reads every window into RAM once (about 5.6 MB per window, so about 2.2 GB for all
    397). Training then never waits for the disk. preload=False reads each window when asked
    (slower, for machines with little memory).
    """

    def __init__(self, data_root, subjects, window_kind: str = "nonoverlap", img_size: int = 36,
                 preload: bool = True, reader=None, verbose: bool = True):
        self.data_root = Path(data_root)
        self.reader = reader or load_reference_loader(self.data_root)
        if img_size != self.reader.size:
            raise ValueError(f"img_size {img_size} but the reader was built for {self.reader.size}")
        subjects = list(subjects)
        w = self.reader.windows(kind=window_kind, valid_only=True, subjects=subjects)
        missing = sorted(set(subjects) - set(w.subject))
        if missing:
            raise ValueError(f"no valid {window_kind} windows for subjects {missing}")
        # stable order: by subject number, then time. Makes runs and reports reproducible.
        w = w.assign(_sn=w.subject.str.replace("subject", "").astype(int)) \
             .sort_values(["_sn", "start"]).drop(columns="_sn").reset_index(drop=True)
        self.windows = w
        self.meta = w[META_COLUMNS].copy()
        self.subjects = sorted(set(w.subject), key=lambda s: int(s.replace("subject", "")))
        self.preload = preload
        self._x = self._y = self._m = self._fs = None
        if preload:
            self._load_all(verbose)

    def _read(self, i: int) -> dict:
        return self.reader.get_window(self.windows.iloc[i])

    def _load_all(self, verbose: bool) -> None:
        n = len(self.windows)
        first = self._read(0)
        self._x = np.empty((n,) + first["inputs"].shape, dtype=np.float32)
        self._y = np.empty((n,) + first["label"].shape, dtype=np.float32)
        self._m = np.empty((n,) + first["label_mask"].shape, dtype=bool)
        self._fs = np.empty(n, dtype=np.float32)
        it = range(n)
        if verbose:
            try:
                from tqdm import tqdm
                it = tqdm(it, desc=f"loading {n} windows", ncols=80)
            except ImportError:
                pass
        for i in it:
            x = first if i == 0 else self._read(i)
            self._x[i], self._y[i], self._m[i], self._fs[i] = x["inputs"], x["label"], x["label_mask"], x["fs"]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict:
        if self.preload:
            x, y, m, fs = self._x[i], self._y[i], self._m[i], self._fs[i]
        else:
            d = self._read(i)
            x, y, m, fs = d["inputs"], d["label"], d["label_mask"], np.float32(d["fs"])
        return {"inputs": torch.from_numpy(np.ascontiguousarray(x)),
                "label": torch.from_numpy(np.ascontiguousarray(y)),
                "label_mask": torch.from_numpy(np.ascontiguousarray(m)),
                "fs": torch.tensor(fs, dtype=torch.float32),
                "index": torch.tensor(i, dtype=torch.int64)}

    def summary(self) -> dict:
        return {"windows": len(self), "subjects": len(self.subjects),
                "frames": int((self.meta.end - self.meta.start).sum()),
                "seconds": float((self.meta.t_end - self.meta.t_start).sum()),
                "preloaded_gb": round(self._x.nbytes / 1e9, 2) if self.preload else 0.0}


def flatten_frames(batch: dict, frame_depth: int = 10):
    """(B, D, C, H, W) inputs and (B, D) labels/masks -> (B*D, C, H, W), (B*D,), (B*D,).

    Same reshaping as rPPG-Toolbox TscanTrainer. D must be a multiple of frame_depth so that the
    temporal-shift groups of `frame_depth` frames never straddle two windows.
    """
    x, y, m = batch["inputs"], batch["label"], batch["label_mask"]
    B, D = x.shape[:2]
    if D % frame_depth:
        raise ValueError(f"window length {D} is not a multiple of frame_depth {frame_depth}")
    return x.reshape(B * D, *x.shape[2:]), y.reshape(B * D), m.reshape(B * D)
