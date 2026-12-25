"""Measure the traits of every call: one row per call.

The locked part prints counts only, needs a frozen (committed) detector, and is
measured once.
"""
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from ancestral.preprocessing.audio import load  # noqa: E402
from ancestral.v3.calls import find, prepare, whistles  # noqa: E402
from v3_contours import clips  # noqa: E402

DETECTOR = ["src/ancestral/v3/contours.py", "src/ancestral/v3/calls.py", "scripts/v3_measure.py", "scripts/v3_contours.py"]


def one(job):
    rid, path, raw = job
    if raw is None:
        return []
    x, sr = load(Path(path))
    rows = find(x, sr, raw)
    rows += [{"kind": "noise", **c} for c in whistles(raw, noise=True)[0][:12]]
    y, sr2 = prepare(x, sr)
    return [{"record_id": rid, "rate": sr, "clip_s": len(y) / sr2, **r} for r in rows]


if __name__ == "__main__":
    part = sys.argv[1]
    out = R / (f"data/v3/calls_{part}.parquet" if part != "locked" else "data/locked/calls.parquet")
    if part == "locked":
        if out.exists():
            sys.exit("The locked tapes are already measured.")
        if subprocess.run(["git", "status", "--porcelain", *DETECTOR], cwd=R, capture_output=True, text=True).stdout.strip():
            sys.exit("Commit the detector first.")
    c = clips(part)
    with open(R / f"data/v3/raw_{part}.pkl", "rb") as f:
        raw = {r[0]: r[1] for r in pickle.load(f)}
    with ProcessPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(one, [(a, b, raw.get(a)) for a, b in zip(c.record_id, c.path)], chunksize=8) for r in rs]
    d = pd.DataFrame(rows).merge(c[["record_id", "species", "session"]], on="record_id")
    d.to_parquet(out)
    if part == "locked":
        print(d.groupby(["species", "kind"]).agg(calls=("start", "size"), tapes=("session", "nunique")).to_string())
    else:
        print(part, len(c), "clips", d.groupby("kind").size().to_dict())
