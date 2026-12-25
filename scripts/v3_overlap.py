"""Rules 1 to 3 of the protocol: is any locked tape already in the unlocked data?"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from ancestral.preprocessing.audio import load, resample  # noqa: E402
from v3_contours import clips  # noqa: E402


def envelope(path):
    """Loudness every 10 ms, which survives a change of sample rate or level."""
    x, sr = load(Path(path))
    x = resample(x, sr, 8000) if sr > 8000 else x
    n = int(0.01 * min(sr, 8000))
    e = np.log(np.square(x[: len(x) // n * n].reshape(-1, n)).mean(1) + 1e-12)
    return (e - e.mean()) / (e.std() + 1e-9)


def best_match(a, b):
    n = min(len(a), len(b))
    if n < 30:
        return 0.0
    a, b = (a, b) if len(a) >= len(b) else (b, a)
    c = np.correlate(a, b, "valid") / len(b)
    return float(c.max())


if __name__ == "__main__":
    lock = clips("locked")
    old = pd.concat([clips("unlocked"), clips("extra")], ignore_index=True)
    print("shared tape numbers:", sorted(set(lock.session) & set(old.session)))
    k = ["species", "date", "location"]
    d = lock.dropna(subset=["date"]).merge(old[k].dropna().drop_duplicates(), on=k)
    print("same species, day and place:", sorted(set(d.session)))
    a, b = pd.read_csv(R / "results/v3/locked_manifest.csv"), pd.read_parquet(R / "data/metadata/extra.parquet")
    print("identical files:", len(set(a.sha256) & set(b.sha256)), "inside the locked set:", int(a.sha256.duplicated().sum()))
    with ThreadPoolExecutor(8) as ex:
        E, O = list(ex.map(envelope, lock.path)), list(ex.map(envelope, old.path))
    # A copy has nearly the same length, so only such pairs are compared in full.
    n = np.array([len(o) for o in O])
    hits = []
    for i, e in enumerate(E):
        for j in np.flatnonzero(np.abs(n - len(e)) <= max(5, 0.1 * len(e))):
            m = best_match(e, O[j])
            if m > 0.95:
                hits.append((lock.record_id.iloc[i], lock.session.iloc[i], old.record_id.iloc[j], round(m, 3), len(e)))
    h = pd.DataFrame(hits, columns=["locked", "tape", "old", "match", "frames"])
    h.to_csv(R / "results/v3/overlap.csv", index=False, lineterminator="\n")
    print("matching audio:", len(h), h.tape.value_counts().to_dict())
