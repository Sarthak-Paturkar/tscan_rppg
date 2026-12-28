"""Turn per-window predictions into HR results at three levels. Used for every method (POS, CHROM,
TS-CAN, TS-CAN+), so all of them are scored by exactly the same code.

Levels
  window   each 180-frame window (about 6 s) on its own. Many data points, but at 6 s the FFT grid is
           coarse (about 7 bpm between bins at 30 fps, nfft 256), so errors here are larger.
  run      consecutive windows of one subject inside one continuous recording segment, joined end to
           end. A run never crosses a timing gap or a skipped (invalid) window.
  subject  one HR per subject = duration-weighted mean of its run HRs. This is the main number, the
           counterpart of the toolbox's one-HR-per-video. (32 of the 42 UBFC recordings contain timing
           gaps, so a single FFT over the whole video would join signal across gaps.)

Reference HR
  label_fft  the label pulse put through exactly the same post-processing (toolbox convention; main)
  beats      mean beat-to-beat HR from the ground-truth BVP peaks (hr_bvp_beats_bpm; independent check)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import hr_metrics
from .postprocess import fft_hr, snr_db, to_pulse


def find_runs(meta: pd.DataFrame) -> np.ndarray:
    """Run id for each window (meta rows must hold subject, segment_id, start, end)."""
    order = meta.sort_values(["subject", "start"]).index
    run = np.empty(len(meta), dtype=int)
    rid, prev = -1, None
    for i in order:
        r = meta.loc[i]
        if prev is None or r.subject != prev.subject or r.segment_id != prev.segment_id or r.start != prev.end:
            rid += 1
        run[meta.index.get_loc(i)] = rid
        prev = r
    return run


def _hr_and_snr(pred, label, fs, pred_is_diff, label_is_diff, ev):
    band = tuple(ev.get("band_hz", (0.6, 3.3)))
    kw = dict(lam=ev.get("detrend_lambda", 100), band=band, order=ev.get("butter_order", 1))
    pp = to_pulse(pred, fs, pred_is_diff, **kw)
    pl = to_pulse(label, fs, label_is_diff, **kw)
    hr_ref = fft_hr(pl, fs, band)
    return fft_hr(pp, fs, band), hr_ref, snr_db(pp, hr_ref, fs, band)


def evaluate(pred: np.ndarray, labels: np.ndarray, masks: np.ndarray, meta: pd.DataFrame,
             pred_is_diff: bool, label_is_diff: bool = True, ev: dict | None = None) -> dict:
    """pred, labels, masks: (n_windows, 180). meta: one row per window (UBFCWindows.meta columns).

    Returns {"windows": DataFrame, "runs": DataFrame, "subjects": DataFrame, "metrics": {...}}.
    """
    ev = ev or {}
    meta = meta.reset_index(drop=True).copy()
    labels = np.where(masks, labels, 0.0)      # masked samples (undefined differences) count as 0
    meta["run"] = find_runs(meta)
    meta["dur"] = meta.t_end - meta.t_start

    # window level
    w_rows = []
    for i, r in meta.iterrows():
        hp, hl, s = _hr_and_snr(pred[i], labels[i], r.fs_est, pred_is_diff, label_is_diff, ev)
        w_rows.append(dict(window_id=r.window_id, subject=r.subject, run=r.run, hr_pred=hp,
                           hr_label_fft=hl, hr_beats=r.hr_bvp_beats_bpm, snr=s, dur=r.dur))
    wdf = pd.DataFrame(w_rows)

    # run level: join windows end to end
    r_rows = []
    for rid, g in meta.groupby("run"):
        g = g.sort_values("start")
        idx = g.index.to_numpy()
        fs = float(np.average(g.fs_est, weights=g.end - g.start))
        hp, hl, s = _hr_and_snr(pred[idx].reshape(-1), labels[idx].reshape(-1), fs,
                                pred_is_diff, label_is_diff, ev)
        r_rows.append(dict(run=rid, subject=g.subject.iloc[0], n_windows=len(g), dur=g.dur.sum(),
                           hr_pred=hp, hr_label_fft=hl,
                           hr_beats=float(np.average(g.hr_bvp_beats_bpm, weights=g.dur)), snr=s))
    rdf = pd.DataFrame(r_rows)

    # subject level: duration-weighted mean over runs
    s_rows = []
    for sid, g in rdf.groupby("subject"):
        wts = g.dur
        s_rows.append(dict(subject=sid, n_runs=len(g), n_windows=int(g.n_windows.sum()), dur=wts.sum(),
                           hr_pred=np.average(g.hr_pred, weights=wts),
                           hr_label_fft=np.average(g.hr_label_fft, weights=wts),
                           hr_beats=np.average(g.hr_beats, weights=wts),
                           snr=np.average(g.snr, weights=wts)))
    sdf = pd.DataFrame(s_rows)
    sdf = sdf.assign(_n=sdf.subject.str.replace("subject", "").astype(int)).sort_values("_n").drop(columns="_n")

    metrics = {}
    for level, df in (("subject", sdf), ("run", rdf), ("window", wdf)):
        metrics[level] = {"vs_label_fft": hr_metrics(df.hr_pred, df.hr_label_fft, df.snr),
                          "vs_beats": hr_metrics(df.hr_pred, df.hr_beats)}
    return {"windows": wdf, "runs": rdf, "subjects": sdf.reset_index(drop=True), "metrics": metrics}
