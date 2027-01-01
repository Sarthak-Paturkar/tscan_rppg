"""Joins the parts: preprocessing -> five trained TS-CAN folds with shift 5 -> final HR.

Used by the webcam and by recorded videos, so that both give the same result for the same frames.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from rppg.models import MODELS, build_model

from .final_hr import FinalHR, FoldReading, final_hr, fold_reading, usable_seconds
from .frame_modes import predict_shift5
from .postprocess import window_hrs
from .preprocess import TRAIN_FPS, FaceVideo, VideoError, is_still, preprocess_video

FOLDS = 5
UNTRAINED_LOSS = 0.9        # an untrained model scores about 1.0 on validation


@dataclass
class Fold:
    name: str
    number: int             # 0-4
    model: torch.nn.Module


@dataclass
class Result:
    final: FinalHR = field(default_factory=FinalHR)
    folds: list[FoldReading] = field(default_factory=list)
    warnings: list = field(default_factory=list)
    windows: list = field(default_factory=list)         # WindowHR of the combined wave: signal check only
    fold_windows: list = field(default_factory=list)    # for each fold, its WindowHRs
    parts: list = field(default_factory=list)           # (times, combined model output) per unbroken part
    outputs: list = field(default_factory=list)         # (folds, n) model output per unbroken part
    usable_s: float = 0.0
    video: FaceVideo | None = None

    @property
    def hr(self) -> float | None:
        return self.final.hr

    @property
    def confidence(self) -> str:
        return self.final.confidence

    @property
    def reason(self) -> str:
        return "; ".join(self.final.reasons)

    @property
    def clear(self) -> int:
        return sum(w.trusted for w in self.windows)

    @property
    def quality_db(self) -> float | None:
        return float(np.median([w.quality_db for w in self.windows])) if self.windows else None


def load_folds(where: Path) -> list[Fold]:
    """All five trained folds in `where`, or SystemExit with the reason. Never fewer."""
    folds, notes, seen = {}, [], []
    for p in sorted(Path(where).glob("*.pth")):
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if not isinstance(ck, dict) or "model" not in ck or "config" not in ck or ck["config"]["model"]["name"] not in MODELS:
            notes.append(f"skipped {p.name}: not a TS-CAN checkpoint of this project")
            continue
        if ck.get("val_loss", 0) > UNTRAINED_LOSS:
            notes.append(f"skipped {p.name}: validation loss {ck['val_loss']:.2f}, only a short test run")
            continue
        split, named = p.with_name(p.stem + "_split.json"), re.fullmatch(r"tscan_fold(\d)", p.stem)
        number = json.loads(split.read_text(encoding="utf-8"))["round"] if split.exists() else int(named[1]) if named else None
        first = next(iter(ck["model"].values()))
        if number not in range(FOLDS) or number in folds or any(torch.equal(first, s) for s in seen):
            notes.append(f"skipped {p.name}: unknown fold number, or the same fold as an earlier file")
            continue
        seen.append(first)
        model = build_model(ck["config"])
        model.load_state_dict(ck["model"])
        folds[number] = Fold(p.stem, number, model.eval())
    missing = [f"tscan_fold{k}.pth" for k in range(FOLDS) if k not in folds]
    if missing:
        raise SystemExit("\n".join([f"All five checkpoints are needed in {where}. Missing or unusable: {', '.join(missing)}", *notes]))
    return [folds[k] for k in range(FOLDS)]


class HeartRatePredictor:
    def __init__(self, folds: list[Fold], device: str | torch.device = "cpu"):
        if len(folds) != FOLDS:
            raise ValueError(f"{len(folds)} folds were given, {FOLDS} are needed")
        self.folds, self.device = folds, torch.device(device)
        for f in folds:
            f.model.to(self.device).eval()

    def model_output(self, inputs: np.ndarray) -> np.ndarray:
        """(n, 6, 36, 36) from one unbroken part, n a multiple of 10 -> (folds, n)."""
        return np.stack([predict_shift5(f.model, inputs) for f in self.folds])

    def predict(self, path, times=None, progress=None) -> Result:
        try:
            video = preprocess_video(path, times, progress)
        except VideoError as e:
            return Result(FinalHR(reasons=[str(e)]))
        return self.predict_faces(video)

    def predict_faces(self, video: FaceVideo, recorded_s: float | None = None) -> Result:
        """recorded_s: planned length of a webcam measurement; else the length of the video."""
        recorded_s = video.seconds if recorded_s is None else recorded_s
        res = Result(video=video, usable_s=min(usable_seconds(video), recorded_s))
        if video.fps < TRAIN_FPS[0] - 1:
            res.warnings.append(f"the video has {video.fps:.1f} fps, the model was trained on 23-30. "
                                "High heart rates suffer most. Record at 30 fps with more light.")
        if video.resampled:
            res.warnings.append(f"the video has {video.fps:.1f} fps and was brought down to 30 for the model.")
        if video.face_found < 0.8:
            res.warnings.append(f"the face was found in only {100 * video.face_found:.0f}% of the frames.")
        if is_still(video.crops):
            res.final = FinalHR(reasons=["the picture never changes (a photo or a frozen video)"])
            return res

        # one part = same segment, face visible, length a multiple of the model's 10-frame groups
        depth = self.folds[0].model.frame_depth
        label = np.where(video.usable, video.segment, -1)
        edges = np.r_[0, np.flatnonzero(np.diff(label)) + 1, len(label)]
        res.fold_windows = [[] for _ in self.folds]
        for a, b in zip(edges[:-1], edges[1:]):
            b = a + (b - a) // depth * depth
            if label[a] < 0 or b - a < 2 * depth:       # too short for pass 2, and far too short for a 12 s window
                continue
            out = self.model_output(video.inputs[a:b])
            scaled = out / np.maximum(out.std(axis=1, keepdims=True), 1e-9)     # every fold counts the same
            t, mixed = video.times[a:b], scaled.mean(axis=0)
            res.outputs.append(out)
            res.parts.append((t, mixed))
            res.windows += window_hrs(mixed, t)
            for ws, o in zip(res.fold_windows, out):
                ws += window_hrs(o / max(float(o.std()), 1e-9), t)
        res.folds = [fold_reading(f.number, ws) for f, ws in zip(self.folds, res.fold_windows) if ws]
        res.final = final_hr(res.windows, res.folds, res.usable_s, recorded_s)
        return res
