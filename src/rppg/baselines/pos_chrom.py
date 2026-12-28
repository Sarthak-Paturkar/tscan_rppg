"""Two classic, training-free rPPG methods, ported from rPPG-Toolbox unsupervised_methods.

Both start from the mean colour of the face box in every frame, (N, 3) RGB, and return a pulse signal (N,).

POS  (Wang et al., 2017, "Algorithmic principles of remote PPG"), toolbox POS_WANG.py:
     in sliding 1.6 s windows, normalise each colour by its window mean, project onto the plane
     orthogonal to skin tone, S1 = G - B, S2 = -2R + G + B, combine h = S1 + (std S1 / std S2) * S2,
     overlap-add. Then detrend (lambda 100) and band-pass 0.75-3 Hz (order 1).
CHROM (de Haan & Jeanne, 2013), toolbox CHROME_DEHAAN.py:
     in half-overlapping 1.6 s Hann windows, X = 3R - 2G, Y = 1.5R + G - 1.5B, band-pass both
     0.7-2.5 Hz (order 3), S = X - (std X / std Y) * Y, overlap-add.

They need no training, so they show what the data and the HR code give before any network is involved.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

from ..eval.postprocess import detrend


def pos(rgb: np.ndarray, fs: float) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    n = rgb.shape[0]
    h_sum = np.zeros(n)
    l = math.ceil(1.6 * fs)
    P = np.array([[0, 1, -1], [-2, 1, 1]], dtype=np.float64)
    for end in range(l, n):                       # toolbox: for n in range(N): m = n - l; if m >= 0
        m = end - l
        cn = rgb[m:end] / rgb[m:end].mean(axis=0)
        s = P @ cn.T
        h = s[0] + (np.std(s[0]) / np.std(s[1])) * s[1]
        h_sum[m:end] += h - h.mean()
    bvp = detrend(h_sum, 100)
    b, a = sps.butter(1, [0.75 / fs * 2, 3 / fs * 2], btype="bandpass")
    return sps.filtfilt(b, a, bvp)


def chrom(rgb: np.ndarray, fs: float) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    fn = rgb.shape[0]
    nyq = fs / 2
    b, a = sps.butter(3, [0.7 / nyq, 2.5 / nyq], "bandpass")
    win_l = math.ceil(1.6 * fs)
    if win_l % 2:
        win_l += 1
    half = win_l // 2
    n_win = math.floor((fn - half) / half)
    s_out = np.zeros(half * (n_win + 1))
    ws, wm, we = 0, half, win_l
    hann = sps.windows.hann(win_l)
    for _ in range(n_win):
        norm = rgb[ws:we] / rgb[ws:we].mean(axis=0)
        xs = 3 * norm[:, 0] - 2 * norm[:, 1]
        ys = 1.5 * norm[:, 0] + norm[:, 1] - 1.5 * norm[:, 2]
        xf = sps.filtfilt(b, a, xs)
        yf = sps.filtfilt(b, a, ys)
        sw = (xf - (np.std(xf) / np.std(yf)) * yf) * hann
        s_out[ws:wm] += sw[:half]
        s_out[wm:we] = sw[half:]
        ws, wm, we = wm, wm + half, wm + win_l
    out = np.zeros(fn)                             # toolbox output is a little shorter; pad the tail
    k = min(fn, len(s_out))
    out[:k] = s_out[:k]
    return out
