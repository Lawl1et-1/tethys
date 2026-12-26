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


def matches(A, B, L=200, piece=2000):
    """As below, with B cut in overlapping pieces so that long clips fit in memory."""
    cut = [(j, b[s : s + piece + L]) for j, b in enumerate(B) for s in range(0, max(1, len(b) - L), piece)]
    out = {}
    for q in range(0, len(cut), 800):
        part = cut[q : q + 800]
        for i, k, r in _matches(A, [b for _, b in part], L):
            j = part[k][0]
            out[i, j] = max(r, out.get((i, j), 0))
    return [(i, j, r) for (i, j), r in out.items()]


def _matches(A, B, L):
    """Pairs (i, j, r) where the middle of A[i] (2 s, or all of it) sits somewhere inside B[j]."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = max(map(len, B)) + L
    X = torch.zeros(len(B), n, device=dev, dtype=torch.float32)
    for j, b in enumerate(B):
        X[j, : len(b)] = torch.from_numpy(b.astype(np.float32))
    size, F = torch.tensor([len(b) for b in B], device=dev), torch.fft.rfft(X, 2 * n)
    c1, c2 = (torch.nn.functional.pad(q.double().cumsum(1), (1, 0)).float() for q in (X, X**2))
    out = []
    for i, a in enumerate(A):
        k = min(L, len(a))
        if k < 60:
            continue
        t = a[(len(a) - k) // 2 :][:k].astype(np.float32)
        if t.std() < 0.2:
            continue  # a flat stretch matches any other flat stretch
        t = torch.from_numpy((t - t.mean()) / t.std()).to(dev)
        r = torch.fft.irfft(F * torch.fft.rfft(t, 2 * n).conj(), 2 * n)[:, : n - k + 1] / k
        m, v = (c1[:, k:] - c1[:, :-k]) / k, (c2[:, k:] - c2[:, :-k]) / k
        sd = (v - m**2).clamp_min(1e-6).sqrt()
        good = torch.arange(n - k + 1, device=dev)[None] <= (size - k)[:, None]
        r = torch.where(good & (sd > 0.1), r / sd, 0.0).amax(1)
        out += [(i, int(j), round(float(r[j]), 3)) for j in torch.nonzero(r > 0.95)[:, 0]]
    return out


if __name__ == "__main__":
    lock = clips("locked")
    old = pd.concat([clips("unlocked"), clips("extra")], ignore_index=True)
    print("shared tape numbers:", sorted(set(lock.session) & set(old.session)))
    k = ["species", "date", "location"]
    d = lock.dropna(subset=["date"]).merge(old[k].dropna().drop_duplicates(), on=k)
    print("same species, day and place:", sorted(set(d.session)))
    a, b = pd.read_csv(R / "results/v3/locked_manifest.csv"), pd.read_parquet(R / "data/metadata/extra.parquet")
    print("identical files:", len(set(a.sha256) & set(b.sha256)), "inside the locked set:", int(a.sha256.duplicated().sum()))
    with ThreadPoolExecutor(8) as ex:  # noqa: E741
        E, O = list(ex.map(envelope, lock.path)), list(ex.map(envelope, old.path))
    hits = [(i, j, r) for i, j, r in matches(E, O)] + [(i, j, r) for j, i, r in matches(O, E)]  # either may be the excerpt
    rows = {(lock.record_id.iloc[i], lock.session.iloc[i], old.record_id.iloc[j]): r for i, j, r in hits}
    h = pd.DataFrame([(*k, r) for k, r in rows.items()], columns=["locked", "tape", "old", "match"])
    h.to_csv(R / "results/v3/overlap.csv", index=False, lineterminator="\n")
    print("matching audio:", len(h), h.tape.value_counts().to_dict())
    print(h.sort_values("match").tail(8).to_string())
