# rppg_tscan: TS-CAN, then TS-CAN+, on UBFC-rPPG

Heart-rate (HR) estimation from face video with TS-CAN (Liu et al., NeurIPS 2020), following the
rPPG-Toolbox implementation, and later TS-CAN+ (Li et al., IEEE TCE 2025) built on the same code.
Roadmap and plan: https://claude.ai/artifact/DmszTk4GxHWeJEp9gWyGit

The same code runs on the laptop (CPU, quick tests) and on the college GPU server (training). It picks
the GPU automatically when there is one.

## Status

| Step | What | State |
| --- | --- | --- |
| A0 | Folder, config, environment check | done |
| A1 | Data layer + data check | done (laptop: ALL PASS) |
| A2 | HR post-processing + POS/CHROM sanity check | done (tests 7/7; label check MAE 1.9 bpm) |
| A3 | TS-CAN model + unit tests | done (11/11, identical output to toolbox code) |
| A4 | Training script, tiny overfit test, timing | done (server: overfit PASS, 16.4 s/epoch, 1.25 GB) |
| A5 | 5-fold CV training | running on the server (tag main) |
| A6 | Test evaluation + report | script ready (scripts/evaluate.py) |
| A7 | 30/12 split | |

## Folder layout

```
configs/                 one JSON file per experiment (all hyperparameters, data path, split, seed)
  tscan_ubfc_cv5.json    main: subject-wise 5-fold cross-validation
  tscan_ubfc_30_12.json  extra: literature split (inherits everything else from the cv5 file)
src/rppg/
  data/splits.py         reads the dataset's split files; refuses overlapping train/val/test
  data/ubfc_dataset.py   PyTorch Dataset: one item = one 180-frame window
  utils/config.py        JSON config with "base" inheritance; finds the data folder on Windows or Linux
  utils/device.py        GPU if available, else CPU; records hardware with each run
  utils/seed.py          fixes all random seeds
  models/tscan.py        TS-CAN (toolbox port, same parameter names); attention() is what TS-CAN+ overrides
  models/__init__.py     build_model(cfg): config model.name -> class
  losses.py              masked MSE
  train/trainer.py       training loop: AdamW + OneCycleLR, masked MSE, best epoch by validation loss
  eval/postprocess.py    cumsum, detrend, band-pass, FFT HR, SNR (rPPG-Toolbox formulas)
  eval/metrics.py        MAE, RMSE, MAPE, Pearson, SNR with standard errors
  eval/evaluate.py       one scorer for every method: window, run and subject level
  baselines/pos_chrom.py POS and CHROM (training-free), ported from the toolbox
scripts/
  check_env.py           A0: versions, device, small speed test
  make_checksums.py      fingerprints of the dataset files (run once, on the laptop)
  check_data.py          A1: files, arrays, every window, splits, PyTorch batch
  overfit_tiny.py        A4: memorise 2 windows (proves the wiring)
  train.py               train one round or all rounds (train + val subjects only)
  evaluate.py            A6: score each round's best model on its test subjects, once; report vs POS/CHROM
  sanity_pos_chrom.py    A2: POS/CHROM on all 42 subjects (laptop only: needs quality_flags, face_rois)
tests/test_eval.py       HR code on synthetic signals: python tests/test_eval.py
tests/test_model.py      model shapes, TSM, masks, parameter count: python tests/test_model.py
                         (set RPPG_TOOLBOX_TSCAN=<toolbox TS_CAN.py> to also compare with the toolbox code)
reference_results/pos_chrom/   POS/CHROM per-subject results from A2 (laptop), used in the A6 report
data_checksums.csv       SHA-256 of the 174 dataset files the code reads (2.54 GB)
results/  (or ~/sakec_tscan_jack/results on the server)   checks/, sanity/, runs/<run>/; not kept in git
```

## Where the data is found

The scripts look for the prepared dataset in this order:
1. `--data-root <folder>` on the command line
2. the `RPPG_DATA_ROOT` environment variable
3. the `data_roots` list in the config: `~/sakec_tscan_jack/data/UBFC_TS_CAN_Ready` (server), then
   `D:/datasets/UBFC_TS_CAN_Ready` (laptop)

Outputs go to `~/sakec_tscan_jack/results` when that folder's parent exists (server), else `results/` here.

## Running the checks

Laptop (PowerShell, in this folder):

```powershell
python scripts/check_env.py
python scripts/check_data.py
```

Server: see "Server: first run" below.

## Server: first run

1. **Copy the code.** In MobaXterm, open the SSH session to the server. In the left side panel (SFTP
   tab), go to `/home/user1/sakec_tscan_jack/code/`. Drag the whole `rppg_tscan` folder from Windows
   Explorer (`C:\Users\sarth\rppg_tscan`) into that panel. The `results` folder does not need copying.
2. **Go to the folder and activate the environment:**
   ```bash
   cd ~/sakec_tscan_jack/code/rppg_tscan
   conda activate rppg-tsm
   ```
3. **Environment check** (about 10 seconds):
   ```bash
   python scripts/check_env.py
   ```
   Expect `device cuda:0`, `gpu_name NVIDIA A2`, and `RESULT: PASS` at the end.
4. **Data check** (about 1 minute):
   ```bash
   python scripts/check_data.py
   ```
   Expect `[PASS]` on all five sections and `RESULT: ALL PASS`. Section 1 recomputes the fingerprint of
   each of the 174 copied files and compares it with `data_checksums.csv` made from the originals on the
   laptop, so a PASS there means the copy is byte-for-byte identical.
5. Copy the last ~40 lines of the output into the chat (or the JSON file named on the `saved:` line,
   under `~/sakec_tscan_jack/results/checks/`).

If something fails, the lines starting with `!` say which file or window and why.

## Server: updating the code (every new step)

The code on the server is a copy. After each step, replace it with the new version:

1. Keep the old copy as a backup (one command, nothing is deleted):
   ```bash
   mv ~/sakec_tscan_jack/code/rppg_tscan ~/sakec_tscan_jack/code/rppg_tscan_old_$(date +%m%d_%H%M)
   ```
2. In MobaXterm's SFTP panel, open `/home/user1/sakec_tscan_jack/code/` (the panel's path box must end
   in `/code/`), and drag `C:\Users\sarth\rppg_tscan` into it.
3. Check: `ls ~/sakec_tscan_jack/code/rppg_tscan` lists `configs  scripts  src  tests  README.md ...`.

Results never live in the code folder on the server (they go to `~/sakec_tscan_jack/results`), so
replacing the code loses nothing.

## Server: step A4 (overfit test + timed 1-epoch run)

These are short (minutes), so run them directly in the SSH window:

```bash
nvidia-smi                                  # 1. how much GPU memory others are using (we need about 2 GB)
conda activate rppg-tsm                     # 2. the environment with PyTorch + CUDA
cd ~/sakec_tscan_jack/code/rppg_tscan
python tests/test_model.py                  # 3. model tests: expect 10/11 passed, 1 skipped
python scripts/overfit_tiny.py              # 4. memorise 2 windows: expect RESULT: PASS (about a minute)
python scripts/train.py --round 0 --epochs 1 --tag timing   # 5. one real epoch of fold 0, timed
```

Step 5 ends with `done: best epoch 1 ..., N s/epoch, peak GPU X GB`. Files:
`~/sakec_tscan_jack/results/checks/overfit_tiny_*.json` and
`~/sakec_tscan_jack/results/runs/<date>_tscan_cv5_r0_timing/` (train.log, log.csv, summary.json).

## Server: long runs that survive a disconnect (nohup)

tmux is not installed on the server. `nohup ... &` starts a job in the background; it keeps running when
MobaXterm disconnects, and its output goes to a log file.

```bash
conda activate rppg-tsm
cd ~/sakec_tscan_jack/code/rppg_tscan
nohup python scripts/train.py --round all > ~/sakec_tscan_jack/results/train_cv5.log 2>&1 &
echo $! > ~/sakec_tscan_jack/results/train_cv5.pid      # remember the job's process number
```

* Watch progress: `tail -f ~/sakec_tscan_jack/results/train_cv5.log` (Ctrl+C stops watching, not the job).
* Is it still running? `ps -p $(cat ~/sakec_tscan_jack/results/train_cv5.pid)` (a line with `python` = yes).
* Stop it (only if needed): `kill $(cat ~/sakec_tscan_jack/results/train_cv5.pid)`. The account is shared,
  so never kill processes by name, only by this saved number.
* Optional: `conda install -c conda-forge tmux` inside `rppg-tsm` installs tmux without admin rights.

## Server: step A6 (test scores), after A5 has finished

1. Update the code on the server (see "updating the code" above): it adds `scripts/evaluate.py` and
   `reference_results/`. Do this only after training has finished.
2. Run:
   ```bash
   conda activate rppg-tsm
   cd ~/sakec_tscan_jack/code/rppg_tscan
   python scripts/evaluate.py --tag main
   ```
   It finds the 5 `..._r<k>_main` run folders, loads each `best.pth`, scores each fold's test subjects once,
   and prints the results table. Takes about a minute.
3. Send the printed table, or the file `report.md` from the folder on the `saved:` line
   (`~/sakec_tscan_jack/results/eval/<date>_tscan_cv5_main_best/`).

## Rules this code follows

* Test subjects are used only for the final evaluation, never for training or choosing epochs/settings.
* Splits come from the dataset's own split files; the code never redraws them.
* Every run saves its config, seed, library versions and hardware next to its results.
* Nothing in the dataset folder is ever written.
