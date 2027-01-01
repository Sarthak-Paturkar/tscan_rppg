"""Joins the three parts: preprocessing -> trained TS-CAN model(s) -> post-processing.

With more than one fold, every fold predicts the pulse. The predictions are scaled to the same size and
averaged: the pulse is the same in all of them and stays, their random errors partly cancel.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from rppg.models import MODELS, build_model

from .postprocess import WindowHR, fold_diagnostics, overall_hr, window_hrs
from .preprocess import TRAIN_FPS, FaceVideo, VideoError, is_still, preprocess_video

CHUNK = 180                 # frames per model call, as in training
UNTRAINED_LOSS = 0.9        # an untrained model scores about 1.0 on validation


@dataclass
class Fold:
    name: str
    number: int | None              # 0-4
    model: torch.nn.Module
    unseen: list | None             # UBFC subjects this fold was never trained or selected on


@dataclass
class Result:
    hr: float | None                                    # None = can't measure
    confidence: str = "none"                            # "good", "low" or "none"
    reason: str = ""                                    # why it is not "good"
    warnings: list = field(default_factory=list)
    windows: list = field(default_factory=list)         # WindowHR for the whole video
    parts: list = field(default_factory=list)           # (times, model output) per unbroken part
    fold_hr: dict = field(default_factory=dict)         # fold name -> HR from that fold alone
    video: FaceVideo | None = None
    fold_count: int = 0
    fold_agreement: int | None = None
    fold_agreement_center: float | None = None
    fold_agreement_hr: dict = field(default_factory=dict)      # per-fold HRs used by fold_diagnostics()


def find_folds(where: Path, only: int | None = None):
    """Load every trained TS-CAN checkpoint at or below `where`. Returns (folds, messages about skipped files)."""
    where = Path(where)
    files = [where] if where.is_file() else sorted(p for p in where.rglob("*.pth") if p.name != "last.pth")
    folds, notes, seen = [], [], []
    for p in files:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if not isinstance(ck, dict) or "model" not in ck or "config" not in ck:
            notes.append(f"skipped {p}: not a checkpoint of this project")
            continue
        if ck["config"]["model"]["name"] not in MODELS:
            notes.append(f"skipped {p}: this is a {ck['config']['model']['name']} model")
            continue
        if ck.get("val_loss", 0) > UNTRAINED_LOSS:
            notes.append(f"skipped {p}: validation loss {ck['val_loss']:.2f}, only a short test run")
            continue
        split = next((s for s in (p.with_name("split.json"), p.with_name(p.stem + "_split.json")) if s.exists()), None)
        split = json.loads(split.read_text(encoding="utf-8")) if split else {}
        found = re.search(r"_r(\d+)(?:_|$)", p.parent.name)
        number = split.get("round", int(found.group(1)) if found else None)
        first = next(iter(ck["model"].values()))
        if any(first.shape == s.shape and torch.equal(first, s) for s in seen):
            notes.append(f"skipped {p}: same weights as an earlier file")
            continue
        seen.append(first)
        if only is not None and number != only:
            continue
        model = build_model(ck["config"])
        model.load_state_dict(ck["model"])
        folds.append(Fold(p.parent.name if p.name == "best.pth" else p.stem, number, model.eval(), split.get("test")))
    return folds, notes


class HeartRatePredictor:
    def __init__(self, folds: list, device: str | torch.device = "cpu"):
        if not folds:
            raise ValueError("no trained checkpoint was given")
        self.folds, self.device = folds, torch.device(device)
        for f in folds:
            f.model.to(self.device).eval()

    @torch.inference_mode()
    def model_output(self, inputs: np.ndarray) -> np.ndarray:
        """(n, 6, 36, 36) from one unbroken part, n a multiple of 10 -> (folds, n)."""
        x = torch.from_numpy(inputs)
        out = [[f.model(c.to(self.device)).reshape(-1).cpu().numpy() for c in x.split(CHUNK)] for f in self.folds]
        return np.stack([np.concatenate(o) for o in out])

    def predict(self, path, times=None, progress=None) -> Result:
        try:
            video = preprocess_video(path, times, progress)
        except VideoError as e:
            return Result(None, reason=str(e), fold_count=len(self.folds))
        return self.predict_faces(video)

    def predict_faces(self, video: FaceVideo) -> Result:
        res = Result(None, video=video, fold_count=len(self.folds))
        if video.fps < TRAIN_FPS[0] - 1:
            res.warnings.append(f"the video has {video.fps:.1f} fps, the model was trained on 23-30. "
                                "High heart rates suffer most. Record at 30 fps with more light.")
        if video.resampled:
            res.warnings.append(f"the video has {video.fps:.1f} fps and was brought down to 30 for the model.")
        if video.face_found < 0.8:
            res.warnings.append(f"the face was found in only {100 * video.face_found:.0f}% of the frames.")
        if is_still(video.crops):
            res.reason = "the picture never changes (a photo or a frozen video)"
            return res

        # one part = same segment, face visible, length a multiple of the model's 10-frame groups
        depth = self.folds[0].model.frame_depth
        label = np.where(video.usable, video.segment, -1)
        edges = np.r_[0, np.flatnonzero(np.diff(label)) + 1, len(label)]
        per_fold = [[] for _ in self.folds]
        for a, b in zip(edges[:-1], edges[1:]):
            b = a + (b - a) // depth * depth
            if label[a] < 0 or b - a < depth:
                continue
            out = self.model_output(video.inputs[a:b])
            scaled = out / np.maximum(out.std(axis=1, keepdims=True), 1e-9)
            t = video.times[a:b]
            mixed = scaled.mean(axis=0)
            res.parts.append((t, mixed))
            res.windows += window_hrs(mixed, t)
            for k, o in enumerate(scaled):
                per_fold[k] += window_hrs(o, t)

        fold_hrs = [[w.hr for w in ws] for ws in per_fold]
        res.hr, res.confidence, res.reason = overall_hr(res.windows, fold_hrs)
        center, agreement_hrs, res.fold_agreement, _ = fold_diagnostics(res.windows, fold_hrs)
        res.fold_agreement_center = center
        if len(self.folds) > 1 and res.windows:
            res.fold_hr = {f.name: float(np.median(h)) for f, h in zip(self.folds, fold_hrs)}
            res.fold_agreement_hr = {f.name: value for f, value in zip(self.folds, agreement_hrs)}
        return res
