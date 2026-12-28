"""Train TS-CAN on one round (or all rounds) of a protocol. Uses only train + validation subjects.

    python scripts/train.py --round 0 --epochs 1 --tag timing     # A4: timed 1-epoch run
    python scripts/train.py --round 0                              # one fold, 30 epochs (config)
    python scripts/train.py --round all                            # all 5 folds, one after another

Options
  --config        experiment file in configs/ (default tscan_ubfc_cv5.json)
  --epochs        override the config's number of epochs
  --tag           short word added to the run folder name
  --device        auto (default) / cpu / cuda:0
  --smoke         tiny run for checking the code: 8 train windows, 4 val windows

Each round gets its own folder: <results>/<YYYYmmdd_HHMMSS>_<model>_<protocol>_r<k>[_tag]/ with the log,
checkpoints and validation predictions. The test subjects are not loaded; testing is a separate step.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rppg.train import train_round  # noqa: E402
from rppg.utils.config import load_config, resolve_data_root, resolve_results_root  # noqa: E402
from rppg.utils.device import get_device  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="tscan_ubfc_cv5.json")
    ap.add_argument("--round", default="0", help="round number, or 'all'")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = resolve_data_root(cfg, args.data_root)
    device = get_device(args.device)
    rounds = cfg["data"]["rounds"] if args.round == "all" else [int(args.round)]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = resolve_results_root(cfg, args.out)
    tag = args.tag or ("smoke" if args.smoke else "")
    for r in rounds:
        name = f"{stamp}_{cfg['model']['name']}_{cfg['data']['protocol']}_r{r}" + (f"_{tag}" if tag else "")
        run_dir = results / "runs" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(run_dir / "train.log", "a", encoding="utf-8")

        def log(msg, _f=log_file):
            print(msg, flush=True)
            _f.write(msg + "\n")
            _f.flush()

        log(f"started {datetime.now():%Y-%m-%d %H:%M:%S}  config {cfg['_config_path']}  data {root}")
        try:
            train_round(cfg, root, r, run_dir, device, epochs=args.epochs,
                        max_train_windows=8 if args.smoke else None,
                        max_val_windows=4 if args.smoke else None, log=log)
        finally:
            log(f"finished {datetime.now():%Y-%m-%d %H:%M:%S}")
            log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
