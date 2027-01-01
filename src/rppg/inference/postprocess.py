"""Post-processing: one predicted wave -> heart rate and quality of every 12 s window.

The model gives one number per frame: how much the pulse wave CHANGES until the next frame.

  1. clean        rppg.eval.to_pulse(), unchanged: add the changes up to a wave, remove drift, keep 0.6-3.3 Hz
  2. windows      cut into overlapping 12 s windows, a new one every 2 s
  3. spectrum     how strong is each possible heart rate in this window?   (balance, see below)
  4. track        choose the HR line through all windows that is strong AND does not jump
  5. quality      how clearly does the chosen HR stand out? 0 dB or more = clear

The final HR is made from these windows in final_hr.py. A steady rhythm that is not the pulse, such as rocking the
head at 80 per minute, can still fool this code.

Why "balance" (step 3): adding up changes makes slow rhythms look stronger. For equally big changes, a
rhythm at 42 per minute gets about 8 times the power of one at 120 per minute (power ~ 1 / frequency^2). When
the pulse is weak, slow breathing, swaying or light changes then win, and a high HR is reported as 40-45.
Multiplying the spectrum by frequency^BALANCE takes that advantage away: 0 = the old method,
2 = all of it removed. 2 goes too far at low HR, where the second beat harmonic (2 x HR) then wins.

The evaluation code in rppg/eval is not changed, so the published UBFC numbers stay as they are.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from rppg.eval.postprocess import to_pulse

BAND = (0.6, 3.3)           # Hz = 36-198 bpm, same as in evaluation
WINDOW_S = 12.0
STEP_S = 2.0
BALANCE = 1.5
MAX_CHANGE = 5.0            # bpm per second the HR line may change
JUMP_COST = 0.03            # price per bpm of change between two windows
AGREE_BPM = 6.0             # folds agree when their HRs lie within this range
PEAK_HZ = 0.12              # half width of a spectrum peak of a 12 s window
MIN_QUALITY_DB = 0.0
MIN_TRUSTED = 0.5           # confidence "good": at least half of the combined wave's windows are clear
WEAK_QUALITY_DB = -3.0      # below this (middle window of the combined wave) no HR is shown
BREATHING_BPM = 50.0        # below this it may be breathing: never more than "low"
GRID = np.arange(BAND[0] * 60, BAND[1] * 60 + 0.25, 0.5)        # candidate heart rates, bpm


@dataclass
class WindowHR:
    start: float            # seconds
    end: float
    hr: float               # bpm on the chosen line, also when it is not trusted
    quality_db: float
    trusted: bool


def spectrum(change: np.ndarray, fs: float, balance: float = BALANCE) -> np.ndarray:
    """Strength of every heart rate in GRID for one window; sums to 1 (all zero if there is no signal)."""
    if np.std(change) < 1e-9:
        return np.zeros(len(GRID))
    pulse = to_pulse(change, fs, is_diff=True, band=BAND)
    f, p = sps.periodogram(pulse, fs=fs, nfft=8192, detrend=False, window="hann")
    s = np.interp(GRID / 60, f, p) * (GRID / 60) ** balance
    return s / s.sum() if s.sum() > 0 else np.zeros(len(GRID))


def track(spectra: np.ndarray, step_s: float = STEP_S) -> np.ndarray:
    """Best HR line through all windows (dynamic programming). Returns one GRID index per window.

    Each window adds the log-strength of the chosen HR; every bpm of change costs JUMP_COST, and more
    than MAX_CHANGE bpm per second is not allowed.
    """
    reward = np.log(spectra + 1e-4 / len(GRID))
    change = np.abs(GRID[:, None] - GRID[None, :])
    price = np.where(change <= MAX_CHANGE * step_s, JUMP_COST * change, np.inf)
    total = reward[0]
    came_from = []
    for r in reward[1:]:
        options = total[None, :] - price        # row: HR now, column: HR one window earlier
        came_from.append(options.argmax(1))
        total = options.max(1) + r
    line = [int(total.argmax())]
    for back in reversed(came_from):
        line.append(int(back[line[-1]]))
    return np.array(line[::-1])


def quality_db(s: np.ndarray, hr: float) -> float:
    """Strength at the chosen HR and its double (a pulse wave has both), against everything else, in dB."""
    f, f0 = GRID / 60, hr / 60
    near = (np.abs(f - f0) <= PEAK_HZ) | (np.abs(f - 2 * f0) <= PEAK_HZ)
    signal, rest = s[near].sum(), s[~near].sum()
    if signal <= 0:
        return -99.0
    return float(10 * np.log10(signal / rest)) if rest > 0 else 99.0


def window_hrs(change: np.ndarray, times: np.ndarray) -> list[WindowHR]:
    """Steps 1-5 for one unbroken part of the video. change: model output, times: seconds, same length."""
    n = len(change)
    if n < 2 or times[-1] <= times[0]:
        return []
    fs = (n - 1) / (times[-1] - times[0])
    size, step = int(round(WINDOW_S * fs)), max(1, int(round(STEP_S * fs)))
    if n < size - 1:
        return []
    starts = list(range(0, max(n - size, 0) + 1, step))
    pieces = [slice(a, min(a + size, n)) for a in starts]
    rates = [(p.stop - p.start - 1) / (times[p.stop - 1] - times[p.start]) for p in pieces]
    spectra = np.array([spectrum(change[p], r) for p, r in zip(pieces, rates)])
    out = []
    for p, s, k in zip(pieces, spectra, track(spectra)):
        q = quality_db(s, GRID[k])
        out.append(WindowHR(float(times[p.start]), float(times[p.stop - 1]), float(GRID[k]), q,
                            bool(q >= MIN_QUALITY_DB)))
    return out
