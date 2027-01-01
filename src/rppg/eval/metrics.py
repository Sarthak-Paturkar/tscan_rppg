"""HR error metrics, as in rPPG-Toolbox evaluation/metrics.py.

  MAE      mean |HR_pred - HR_ref|                  bpm
  RMSE     sqrt(mean (HR_pred - HR_ref)^2)           bpm
  MAPE     mean |HR_pred - HR_ref| / HR_ref * 100    %
  Pearson  correlation of HR_pred with HR_ref        (how well the model follows HR differences)
  SNR      mean SNR of the predicted pulse           dB
Each comes with its standard error (toolbox convention), so differences between models can be judged.
"""
from __future__ import annotations

import numpy as np


def hr_metrics(hr_pred, hr_ref, snr=None) -> dict:
    p, r = np.asarray(hr_pred, float), np.asarray(hr_ref, float)
    n = len(p)
    e = p - r
    out = {"n": n,
           "MAE": float(np.mean(np.abs(e))),
           "MAE_se": float(np.std(np.abs(e)) / np.sqrt(n)),
           "RMSE": float(np.sqrt(np.mean(e ** 2))),
           "RMSE_se": float(np.sqrt(np.std(e ** 2) / np.sqrt(n))),
           "MAPE": float(np.mean(np.abs(e / r)) * 100),
           "MAPE_se": float(np.std(np.abs(e / r)) / np.sqrt(n) * 100),
           "bias": float(np.mean(e))}
    if n > 2 and np.std(p) > 0 and np.std(r) > 0:
        rho = float(np.corrcoef(p, r)[0, 1])
        out["Pearson"] = rho
        out["Pearson_se"] = float(np.sqrt((1 - rho ** 2) / (n - 2)))
    else:
        out["Pearson"] = out["Pearson_se"] = float("nan")
    if snr is not None:
        s = np.asarray(snr, float)
        out["SNR"] = float(np.mean(s))
        out["SNR_se"] = float(np.std(s) / np.sqrt(n))
    return out


def format_metrics(m: dict) -> str:
    s = (f"MAE {m['MAE']:.2f}±{m['MAE_se']:.2f}  RMSE {m['RMSE']:.2f}  MAPE {m['MAPE']:.2f}%  "
         f"Pearson {m['Pearson']:.3f}")
    if "SNR" in m:
        s += f"  SNR {m['SNR']:.2f} dB"
    return s + f"  (n={m['n']})"
