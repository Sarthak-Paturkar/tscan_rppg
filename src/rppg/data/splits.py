"""Subject splits, read from the dataset's own split files (never re-drawn here).

Protocols
  "cv5"   : temporal_windows/splits/folds_5.csv, subject-wise 5-fold CV. Round k: fold k = test,
            about half of fold k+1 = validation, the rest = train. Every subject is tested exactly once.
  "30_12" : temporal_windows/splits/split_30_12.csv, first 30 subjects train (last 6 of them = val),
            last 12 test.

Rule kept everywhere in this project: test subjects are only used for the final evaluation, never for
training or for choosing the epoch / hyperparameters. get_split() refuses splits that overlap.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROLES = ("train", "val", "test")


def _split_table(data_root: Path, protocol: str) -> pd.DataFrame:
    d = Path(data_root) / "temporal_windows" / "splits"
    if protocol == "cv5":
        return pd.read_csv(d / "folds_5.csv")
    if protocol == "30_12":
        t = pd.read_csv(d / "split_30_12.csv")
        t["round"] = 0
        return t
    raise ValueError(f"unknown protocol {protocol!r} (use 'cv5' or '30_12')")


def get_split(data_root, protocol: str = "cv5", round: int = 0) -> dict[str, list[str]]:
    """Return {"train": [...], "val": [...], "test": [...]} subject ids such as "subject5"."""
    t = _split_table(data_root, protocol)
    t = t[t["round"] == int(round)]
    if t.empty:
        raise ValueError(f"protocol {protocol!r} has no round {round}")
    out = {r: sorted(t[t.role == r].subject.tolist(), key=lambda s: int(s.replace("subject", "")))
           for r in ROLES}
    unknown = set(t.role) - set(ROLES)
    if unknown:
        raise ValueError(f"unexpected roles in split file: {unknown}")
    for a in ROLES:
        for b in ROLES:
            if a < b and set(out[a]) & set(out[b]):
                raise ValueError(f"{protocol} round {round}: {a} and {b} share subjects "
                                 f"{sorted(set(out[a]) & set(out[b]))}")
    return out


def check_protocol(data_root, protocol: str, all_subjects: list[str]) -> list[str]:
    """Check a whole protocol. Returns a list of problems (empty list = OK)."""
    problems = []
    t = _split_table(data_root, protocol)
    rounds = sorted(t["round"].unique())
    tested = []
    for r in rounds:
        try:
            s = get_split(data_root, protocol, r)
        except ValueError as e:
            problems.append(str(e))
            continue
        used = set(s["train"]) | set(s["val"]) | set(s["test"])
        if used != set(all_subjects):
            problems.append(f"{protocol} round {r}: subjects missing {sorted(set(all_subjects) - used)}, "
                            f"unknown {sorted(used - set(all_subjects))}")
        if not s["val"]:
            problems.append(f"{protocol} round {r}: no validation subjects")
        tested += s["test"]
    if protocol == "cv5" and sorted(tested) != sorted(all_subjects):
        dup = sorted({x for x in tested if tested.count(x) > 1})
        problems.append(f"cv5: every subject must be tested exactly once (duplicates {dup}, "
                        f"never tested {sorted(set(all_subjects) - set(tested))})")
    return problems
