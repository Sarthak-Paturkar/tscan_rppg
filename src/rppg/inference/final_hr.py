"""The final heart rate, for the webcam and for recorded videos.

Every fold gives one HR. The final HR is the median of the largest group of folds that agree. The combined wave (the
average of all five) is only a check of the signal: too weak = "rejected", no HR; fewer than half of its windows clear =
"low". Its own HR is never used or shown.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .postprocess import AGREE_BPM, BREATHING_BPM, MIN_TRUSTED, WEAK_QUALITY_DB, WINDOW_S, WindowHR
from .preprocess import FaceVideo

MIN_GROUP = 3                   # this many folds must agree
TOO_WEAK = "pulse signal too weak"
MIN_USABLE_S = 30.0             # a result from less usable video is never shown as "good"


@dataclass
class FoldReading:
    """What one fold alone says."""
    number: int                 # 0-4, shown as Fold 1-5
    hr: float
    quality_db: float           # median of its windows
    clear: int
    windows: int


@dataclass
class FinalHR:
    hr: float | None = None     # None = can't measure
    confidence: str = "none"    # "good", "low", "rejected" (signal too weak) or "none"
    reasons: list[str] = field(default_factory=list)        # why it is not "good"
    used: list[int] = field(default_factory=list)           # numbers of the folds that made the HR
    agree: int = 0              # size of the largest group, also if it is too small
    rejected_hr: float | None = None    # median of the agreeing folds of a rejected result. Only for the CSV, never shown


def whole(seconds: float) -> int:
    """Full seconds, rounded down (59.99 from rounding of frame times counts as 60)."""
    return int(seconds + 0.05)


def fold_reading(number: int, windows: list[WindowHR]) -> FoldReading:
    """HR of one fold: median of its clear windows if at least half are clear, else of all its windows."""
    clear = [w for w in windows if w.trusted]
    used = clear if len(clear) >= MIN_TRUSTED * len(windows) else windows
    return FoldReading(number, float(np.median([w.hr for w in used])),
                       float(np.median([w.quality_db for w in windows])), len(clear), len(windows))


def largest_group(folds: list[FoldReading]) -> list[FoldReading]:
    """The most folds whose HRs all lie within AGREE_BPM of each other (highest minus lowest).

    Equal sizes: the smallest spread, then the higher average quality, then the lower HR.
    """
    by_hr = sorted(folds, key=lambda f: f.hr)
    groups = [by_hr[a:b] for a in range(len(by_hr)) for b in range(a + 1, len(by_hr) + 1)
              if by_hr[b - 1].hr - by_hr[a].hr <= AGREE_BPM]
    return min(groups, default=[], key=lambda g: (-len(g), g[-1].hr - g[0].hr,
                                                  -float(np.mean([f.quality_db for f in g])), g[0].hr))


def usable_seconds(video: FaceVideo) -> float:
    """Length of all unbroken parts with a visible face that are long enough for an HR."""
    label = np.where(video.usable, video.segment, -1)
    edges = np.r_[0, np.flatnonzero(np.diff(label)) + 1, len(label)]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if label[a] < 0 or b - a < 2:
            continue
        seconds = float(video.times[b - 1] - video.times[a]) * (b - a) / (b - a - 1)
        total += seconds if seconds >= WINDOW_S else 0.0
    return total


def final_hr(combined: list[WindowHR], folds: list[FoldReading], usable_s: float, recorded_s: float) -> FinalHR:
    """combined: windows of the averaged wave, for the signal check only.

    Every fold may take part, also one with few clear windows. Folds can also agree on noise or on a movement, so
    agreement alone does not prove a pulse. That is why a weak signal gives no HR.
    """
    if not combined:
        return FinalHR(reasons=[f"there is no unbroken part of at least {WINDOW_S:.0f} seconds with a visible face"])
    group, weak = largest_group(folds), float(np.median([w.quality_db for w in combined])) < WEAK_QUALITY_DB
    if len(group) < MIN_GROUP:
        return FinalHR(None, "rejected" if weak else "none", [TOO_WEAK] * weak + ["the folds do not agree"], agree=len(group))
    hr = float(np.median([f.hr for f in group]))
    if weak:
        return FinalHR(None, "rejected", [TOO_WEAK], agree=len(group), rejected_hr=hr)

    clear, low = sum(w.trusted for w in combined), []
    if usable_s < MIN_USABLE_S:
        low.append(f"only {whole(usable_s)} of {whole(recorded_s)} s were usable" if recorded_s >= MIN_USABLE_S
                   else f"only {whole(usable_s)} s were usable, {MIN_USABLE_S:.0f} s are needed")
    if clear < MIN_TRUSTED * len(combined):
        low.append(f"the pulse signal is weak (only {clear} of {len(combined)} windows are clear)")
    if hr < BREATHING_BPM:
        low.append(f"below {BREATHING_BPM:.0f} bpm this may be breathing or movement, check with an oximeter")
    return FinalHR(hr, "low" if low else "good", low, sorted(f.number for f in group), len(group))
