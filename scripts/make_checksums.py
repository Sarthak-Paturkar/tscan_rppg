"""Write SHA-256 fingerprints of every dataset file the training code reads.

Run once on the machine that holds the original dataset (the laptop, D:). The list is saved in the code
folder as data_checksums.csv and travels with the code. On the server, scripts/check_data.py recomputes the
fingerprints of the copied files and compares: any byte damaged in the copy gives a different fingerprint.

    python scripts/make_checksums.py --data-root D:/datasets/UBFC_TS_CAN_Ready

Only reads the dataset; writes only data_checksums.csv in the code folder.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def files_used(root: Path, size: int = 36) -> list[Path]:
    """Every file the training/evaluation code reads (relative paths)."""
    rel = [Path("temporal_windows/windows.csv"), Path("metadata/subjects.csv"),
           Path("code/ubfc_tscan_loader.py")]
    rel += sorted(p.relative_to(root) for p in (root / "temporal_windows" / "splits").glob("*.*"))
    for kind in ("motion", "appearance"):
        rel += sorted(p.relative_to(root) for p in (root / kind / str(size)).glob("subject*.npy"))
    rel += sorted(p.relative_to(root) for p in (root / "processed_signals").glob("subject*/signals.npz"))
    return rel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default=str(REPO / "data_checksums.csv"))
    args = ap.parse_args()
    root = Path(args.data_root)
    rel = files_used(root)
    rows = []
    for i, r in enumerate(rel, 1):
        p = root / r
        rows.append({"path": r.as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)})
        print(f"\r{i}/{len(rel)} {r.as_posix():60s}", end="", flush=True)
    print()
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files, {sum(r['bytes'] for r in rows) / 1e9:.2f} GB -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
