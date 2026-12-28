"""From a predicted pulse signal to a heart rate (HR), following rPPG-Toolbox evaluation/post_process.py.

Steps for one continuous piece of signal (calculate_metric_per_video in the toolbox):
  1. if the signal is a first difference (TS-CAN output and its DiffNormalized label): cumulative sum
     turns it back into a pulse wave
  2. detrend with the smoothness-prior method (Tarvainen 2002), lambda = 100: removes slow drift
  3. band-pass, Butterworth order 1, zero phase (filtfilt), 0.6-3.3 Hz = 36-198 bpm
  4. periodogram with nfft = next power of 2 of the length; HR = 60 * frequency of the highest peak
     inside the band

SNR (toolbox _calculate_SNR): power within +-6 bpm of the reference HR and of its 2nd harmonic, divided
by the rest of the power in the band, in dB. Higher = cleaner pulse.

Differences from the toolbox, both numerically equivalent:
  * detrend solves a sparse linear system instead of inverting an N x N matrix (same result, faster)
  * fs is the measured frame rate of the piece of signal, not a fixed 30
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy import sparse
from scipy.sparse.linalg import spsolve


def next_power_of_2(x: int) -> int:
    return 1 if x == 0 else 2 ** (int(x) - 1).bit_length()


def detrend(x: np.ndarray, lam: float = 100.0) -> np.ndarray:
    """Smoothness-prior detrending: x - (I + lam^2 D'D)^-1 x, D = second-difference matrix."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 3:
        return x - x.mean()
    ones = np.ones(n)
    D = sparse.spdiags(np.vstack([ones, -2 * ones, ones]), [0, 1, 2], n - 2, n)
    A = sparse.identity(n, format="csc") + (lam ** 2) * (D.T @ D).tocsc()
    return x - spsolve(A, x)


def bandpass(x: np.ndarray, fs: float, band=(0.6, 3.3), order: int = 1) -> np.ndarray:
    b, a = sps.butter(order, [band[0] / fs * 2, band[1] / fs * 2], btype="bandpass")
    return sps.filtfilt(b, a, np.asarray(x, dtype=np.float64))


def to_pulse(x: np.ndarray, fs: float, is_diff: bool, lam: float = 100.0, band=(0.6, 3.3),
             order: int = 1, use_bandpass: bool = True) -> np.ndarray:
    """Steps 1-3: (cumsum) -> detrend -> band-pass."""
    x = np.asarray(x, dtype=np.float64)
    if is_diff:
        x = np.cumsum(x)
    x = detrend(x, lam)
    if use_bandpass:
        x = bandpass(x, fs, band, order)
    return x


def fft_hr(pulse: np.ndarray, fs: float, band=(0.6, 3.3), nfft: int | None = None) -> float:
    """Step 4: HR in bpm from the highest periodogram peak inside the band."""
    n = nfft or next_power_of_2(len(pulse))
    f, p = sps.periodogram(pulse, fs=fs, nfft=n, detrend=False)
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(p[m])] * 60.0)


def snr_db(pulse: np.ndarray, hr_ref: float, fs: float, band=(0.6, 3.3), nfft: int | None = None) -> float:
    n = nfft or next_power_of_2(len(pulse))
    f, p = sps.periodogram(pulse, fs=fs, nfft=n, detrend=False)
    f1, dev = hr_ref / 60.0, 6.0 / 60.0
    h1 = (f >= f1 - dev) & (f <= f1 + dev)
    h2 = (f >= 2 * f1 - dev) & (f <= 2 * f1 + dev)
    rest = (f >= band[0]) & (f <= band[1]) & ~h1 & ~h2
    pr = p[rest].sum()
    return float(10 * np.log10((p[h1].sum() + p[h2].sum()) / pr)) if pr > 0 else 0.0
