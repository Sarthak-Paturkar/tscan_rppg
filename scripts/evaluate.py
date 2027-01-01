"""Step A6: score the trained models on their TEST subjects, once, after training is finished.

    python scripts/evaluate.py --tag main                      # all 5 cv5 rounds, best checkpoints
    python scripts/evaluate.py --tag main --rounds 0           # one round only

For each round k it finds the newest run folder <results>/runs/*_<model>_<protocol>_r<k>_<tag>, loads the
checkpoint chosen during training (best.pth = lowest validation loss; nothing here can change that
choice), predicts the round's test subjects and scores them with the same code as POS/CHROM.

In cv5 every subject is in exactly one test fold, so pooling the 5 rounds gives one prediction per
subject for all 42 subjects. Reported:
  * pooled over all test subjects (main result) and per round (spread between folds)
  * subject / run / window levels, against label-FFT HR (main) and beat-to-beat HR
  * POS and CHROM on the same subjects (reference_results/pos_chrom, computed on the laptop), with a
    paired Wilcoxon test on per-subject absolute errors

Output: <results>/eval/<stamp>_<model>_<protocol>_<tag>/ with report.md, metrics.json, subjects.csv,
windows.csv, test_predictions.npz and scatter_subject_hr.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rppg.data import UBFCWindows, get_split, load_reference_loader  # noqa: E402
from rppg.eval import evaluate, format_metrics, hr_metrics  # noqa: E402
from rppg.models import build_model  # noqa: E402
from rppg.train import predict  # noqa: E402
from rppg.utils.config import REPO_ROOT, load_config, resolve_data_root, resolve_results_root  # noqa: E402
from rppg.utils.device import describe_device, get_device  # noqa: E402

BASELINES = {"POS (face box)": "POS_box", "CHROM (face box)": "CHROM_box",
             "POS (face centre)": "POS_center50", "CHROM (face centre)": "CHROM_center50"}


def find_run(results: Path, model: str, protocol: str, rnd: int, tag: str) -> Path:
    pattern = f"*_{model}_{protocol}_r{rnd}" + (f"_{tag}" if tag else "")
    runs = sorted(p for p in (results / "runs").glob(pattern) if (p / "best.pth").exists())
    if not runs:
        raise FileNotFoundError(f"no finished run matching {results / 'runs' / pattern} (with best.pth)")
    return runs[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="tscan_ubfc_cv5.json")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--rounds", default=None, help="comma separated (default: all rounds in the config)")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"],
                    help="best = chosen by validation loss (main protocol)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = load_config(args.config)
    d, ev = cfg["data"], cfg["eval"]
    root = resolve_data_root(cfg, args.data_root)
    results = resolve_results_root(cfg, args.out)
    device = get_device(args.device)
    rounds = [int(r) for r in args.rounds.split(",")] if args.rounds else d["rounds"]
    reader = load_reference_loader(root)

    preds, labels, masks, metas, per_round, runs_used = [], [], [], [], {}, {}
    for r in rounds:
        run = find_run(results, cfg["model"]["name"], d["protocol"], r, args.tag)
        ck = torch.load(run / f"{args.checkpoint}.pth", map_location=device, weights_only=False)
        run_cfg = ck["config"]
        model = build_model(run_cfg).to(device)
        model.load_state_dict(ck["model"])
        test_subj = get_split(root, d["protocol"], r)["test"]
        train_subj = set(json.loads((run / "split.json").read_text())["train"])
        if train_subj & set(test_subj):
            raise RuntimeError(f"round {r}: test subjects were in this run's training set")
        ds = UBFCWindows(root, test_subj, d["window_kind"], d["img_size"], True, reader, verbose=False)
        p, y, m, loss = predict(model, ds, device, cfg["train"]["batch_size"], cfg["model"]["frame_depth"])
        res = evaluate(p, y, m, ds.meta, pred_is_diff=True, ev=ev)
        per_round[f"round{r}"] = {"run": run.name, "epoch_used": int(ck["epoch"]) + 1,
                                  "val_loss": float(ck["val_loss"]), "test_loss": loss,
                                  "test_subjects": test_subj, "metrics": res["metrics"]}
        runs_used[r] = run.name
        print(f"round {r}: {run.name}, epoch {ck['epoch'] + 1}, {len(test_subj)} test subjects  "
              f"subject {format_metrics(res['metrics']['subject']['vs_label_fft'])}")
        preds.append(p); labels.append(y); masks.append(m); metas.append(ds.meta.assign(round=r))

    meta = pd.concat(metas, ignore_index=True)
    P, Y, M = np.concatenate(preds), np.concatenate(labels), np.concatenate(masks)
    pooled = evaluate(P, Y, M, meta, pred_is_diff=True, ev=ev)
    subj = pooled["subjects"].merge(meta.groupby("subject")["round"].first().reset_index(), on="subject")
    subj["abs_err"] = (subj.hr_pred - subj.hr_label_fft).abs()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = results / "eval" / f"{stamp}_{cfg['model']['name']}_{d['protocol']}_{args.tag}_{args.checkpoint}"
    out.mkdir(parents=True, exist_ok=True)
    subj.to_csv(out / "subjects.csv", index=False)
    pooled["windows"].to_csv(out / "windows.csv", index=False)
    np.savez_compressed(out / "test_predictions.npz", pred=P, label=Y, mask=M,
                        window_id=meta.window_id.to_numpy(), round=meta["round"].to_numpy())

    # baselines on the same subjects
    from scipy.stats import wilcoxon
    base_rows = {}
    for label, key in BASELINES.items():
        f = REPO_ROOT / "reference_results" / "pos_chrom" / f"{key}_subjects.csv"
        if not f.exists():
            continue
        b = pd.read_csv(f).set_index("subject").loc[subj.subject]
        mb = hr_metrics(b.hr_pred, b.hr_label_fft, b.snr)
        e_b = (b.hr_pred - b.hr_label_fft).abs().to_numpy()
        try:
            pval = float(wilcoxon(subj.abs_err.to_numpy(), e_b).pvalue)
        except ValueError:
            pval = float("nan")
        base_rows[label] = {"metrics": mb, "wilcoxon_p_vs_model": pval}

    name = cfg["model"]["name"].upper().replace("TSCAN", "TS-CAN")
    m_all = pooled["metrics"]
    lines = [f"# {name} on UBFC-rPPG, {d['protocol']} test results ({args.checkpoint} checkpoint)", "",
             f"{len(subj)} test subjects, each tested once by the model that never saw it. "
             f"Created {datetime.now():%Y-%m-%d %H:%M}. Runs: " + ", ".join(f"r{k}: {v}" for k, v in runs_used.items()),
             "", "## Subject level (main), reference = label-FFT HR", "",
             "| Method | MAE (bpm) | RMSE (bpm) | MAPE (%) | Pearson | SNR (dB) | Wilcoxon p vs model |",
             "| --- | --- | --- | --- | --- | --- | --- |"]

    def row(n, mm, p=""):
        return (f"| {n} | {mm['MAE']:.2f} ± {mm['MAE_se']:.2f} | {mm['RMSE']:.2f} | {mm['MAPE']:.2f} | "
                f"{mm['Pearson']:.3f} | {mm.get('SNR', float('nan')):.2f} | {p} |")
    lines.append(row(f"**{name}**", m_all["subject"]["vs_label_fft"]))
    for n, v in base_rows.items():
        lines.append(row(n, v["metrics"], f"{v['wilcoxon_p_vs_model']:.3g}"))
    lines += ["", "## Other levels and references", "", "| Level | Reference | Metrics |", "| --- | --- | --- |"]
    for lvl in ("subject", "run", "window"):
        for ref in ("vs_label_fft", "vs_beats"):
            lines.append(f"| {lvl} | {ref[3:]} | {format_metrics(m_all[lvl][ref])} |")
    lines += ["", "## Per round (subject level, label-FFT)", "",
              "| Round | Test subjects | Epoch used | Val loss | MAE | RMSE | Pearson |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, v in per_round.items():
        mm = v["metrics"]["subject"]["vs_label_fft"]
        lines.append(f"| {k} | {len(v['test_subjects'])} | {v['epoch_used']} | {v['val_loss']:.4f} | "
                     f"{mm['MAE']:.2f} | {mm['RMSE']:.2f} | {mm['Pearson']:.3f} |")
    maes = [v["metrics"]["subject"]["vs_label_fft"]["MAE"] for v in per_round.values()]
    lines += ["", f"Mean of per-round MAE: {np.mean(maes):.2f} ± {np.std(maes):.2f} (std over rounds)", "",
              "## Largest subject errors", "", "| Subject | Round | HR predicted | HR reference | Error |", "| --- | --- | --- | --- | --- |"]
    for r_ in subj.sort_values("abs_err", ascending=False).head(8).itertuples():
        lines.append(f"| {r_.subject} | {r_.round} | {r_.hr_pred:.1f} | {r_.hr_label_fft:.1f} | {r_.abs_err:.1f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"pooled": m_all, "per_round": per_round, "baselines": base_rows,
                                                  "checkpoint": args.checkpoint, "tag": args.tag,
                                                  "environment": describe_device(device)},
                                                 indent=2, default=float), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 5))
        ax.scatter(subj.hr_label_fft, subj.hr_pred, s=20)
        ax.plot([45, 145], [45, 145], lw=1, color="grey")
        ax.set(xlim=(45, 145), ylim=(45, 145), xlabel="reference HR (bpm)", ylabel="predicted HR (bpm)",
               title=f"{name}, {d['protocol']} test, one point per subject")
        fig.tight_layout()
        fig.savefig(out / "scatter_subject_hr.png", dpi=150)
    except ImportError:
        pass
    print("\n" + "\n".join(lines[:12 + len(base_rows)]))
    print(f"\nsaved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
