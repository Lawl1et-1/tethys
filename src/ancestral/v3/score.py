"""Errors per species and paired comparisons between models."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

CANDIDATES = ["old", "b", "b_trees", "b_trees_size", "average", "full"]  # from simple to complex


def per_species(e: pd.DataFrame) -> pd.DataFrame:
    """species x model: mean over traits (both call types together)."""
    e = e[e.err.notna()]
    return e.pivot_table(index="species", columns="model", values="err", aggfunc="mean")


def paired(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    """a - b over species. Negative means a is better."""
    d = np.asarray(a) - np.asarray(b)
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    if se == 0:
        return {"diff": float(m), "se": 0.0, "t95": [float(m)] * 2, "boot95": [float(m)] * 2, "sign_flip_p": 1.0, "n": n}
    k = stats.t.ppf(0.975, n - 1) * se
    boot = np.random.default_rng(seed).choice(d, (10000, n)).mean(1)
    if n <= 16:
        S = np.array(list(product([1, -1], repeat=n)))
    else:
        S = np.random.default_rng(seed).choice([1, -1], (20000, n))
    p = float((np.abs(S @ d) >= abs(d.sum()) - 1e-12).mean())
    return {"diff": float(m), "se": float(se), "t95": [float(m - k), float(m + k)], "boot95": np.percentile(boot, [2.5, 97.5]).tolist(), "sign_flip_p": p, "n": n}


def choose(M: pd.DataFrame) -> tuple[str, str]:
    """(lowest error, simplest within one standard error of it)."""
    best = M[CANDIDATES].mean().idxmin()
    for c in CANDIDATES:
        r = paired(M[c], M[best])
        if c == best or r["diff"] <= r["se"]:
            return best, c
    return best, best


def coverage(e: pd.DataFrame, model: str, tape_sd: dict) -> dict:
    """The truth is itself a mean over a few tapes, so its noise is added to every model's interval."""
    q = e[(e.model == model) & e.err.notna()]
    noise = np.array([tape_sd[k]["tape_sd"][t] for k, t in zip(q.kind, q.trait)]) ** 2 / q.tapes
    q = q.assign(sd=np.sqrt(q.sd**2 + noise))
    z = np.abs(q.pred - q.truth) / q.sd
    return {str(p): {"covered": float((z <= stats.norm.ppf(0.5 + p / 200)).mean()), "width_sd": float((2 * stats.norm.ppf(0.5 + p / 200) * q.sd / q.scale).mean())} for p in (50, 80, 95)}
