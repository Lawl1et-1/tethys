"""Estimate trait values at any node of the tree from living species.

All statistical methods are Gaussian processes on the tree and share one
solver; they differ only in how covariance decays with evolutionary distance.

  brownian  covariance = shared history (traits drift without limit)
  pagel     brownian plus a species-specific part, balance chosen by REML
  ou        covariance = exp(-alpha * distance) (drift pulled to an optimum)

  weighted  average of relatives weighted by 1 / distance
  nearest   the closest living relative(s), copied
  global    mean of all species, ignoring the tree
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ancestral.phylogeny.tree import Phylogeny

STATISTICAL = ("brownian", "pagel", "ou")
METHODS = {
    "brownian": "Brownian motion",
    "pagel": "Brownian motion with Pagel's lambda",
    "ou": "Ornstein-Uhlenbeck",
    "weighted": "Distance-weighted average",
    "nearest": "Nearest living relative",
    "global": "Average of all species",
}
_LAMBDAS = np.linspace(0, 1, 11)
_HALF_LIVES = np.array([1, 2, 4, 8, 16, 32, 64, 128.0])  # Myr


@dataclass
class Estimate:
    mean: np.ndarray  # one value per trait
    sd: np.ndarray | None  # predictive standard deviation, None if undefined
    df: np.ndarray | None  # degrees of freedom of the t interval
    parameter: np.ndarray | None  # fitted lambda or OU half-life
    weights: np.ndarray  # contribution of each species (rows of Y), trait-averaged


def _kernel(tree, tips, target, method, p):
    """Covariances: among species, species-target, target-target, tip nugget."""
    height = tree.nodes[tree.root].age
    if method == "ou":
        a = np.log(2) / p
        return (np.exp(-a * tree.distance_matrix(tips, tips)),
                np.exp(-a * tree.distance_matrix(tips, [target]))[:, 0], 1.0, 0.0)  # fmt: skip
    lam = 1.0 if method == "brownian" else p
    C = tree.shared_matrix(tips, tips) / height
    c = tree.shared_matrix(tips, [target])[:, 0] / height
    var = tree.shared(target, target) / height
    K = lam * C + (1 - lam) * np.diag(np.diag(C)) + 1e-8 * np.eye(len(tips))
    return K, lam * c, lam * var, (1 - lam)


def _solve(K, Y):
    """GLS mean, REML variance and log-likelihood for every column of Y."""
    n = len(K)
    L = np.linalg.cholesky(K)
    Ki = np.linalg.inv(K)
    one = Ki.sum(1)
    total = one.sum()
    mu = one @ Y / total
    R = Y - mu
    s2 = np.maximum(np.einsum("ij,ik,kj->j", R, Ki, R) / (n - 1), 1e-12)
    ll = -0.5 * ((n - 1) * np.log(s2) + 2 * np.log(np.diag(L)).sum() + np.log(total))
    return Ki, one, total, mu, s2, ll


def reconstruct(tree: Phylogeny, species: list[str], Y: np.ndarray, target: str, method: str,
                observed_tip: bool = False, pooled: bool = False) -> Estimate:  # fmt: skip
    """Estimate traits Y (species x traits, NaN allowed) at node `target`.

    observed_tip  describe an actual species at the target, living or extinct,
                  which adds the species-specific variance to the uncertainty.
                  Without it a trait with no tree signal (lambda = 0) would look
                  precisely known everywhere, since only the mean is estimated
    pooled        choose one covariance parameter for all traits together
                  (right for embeddings, whose axes are arbitrary)
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    Y = np.asarray(Y, float)
    tips = [tree.tip_of[s] for s in species]
    if target in tips:
        raise ValueError("target species must not be part of the evidence")
    T = Y.shape[1]
    mean, sd, df, par = (np.full(T, np.nan) for _ in range(4))
    W = np.zeros(len(species))
    masks = ~np.isnan(Y)
    patterns: dict[bytes, list[int]] = {}
    for j in range(T):
        patterns.setdefault(masks[:, j].tobytes(), []).append(j)

    for cols in patterns.values():
        rows = np.flatnonzero(masks[:, cols[0]])
        if len(rows) < (4 if method in STATISTICAL else 1):
            continue  # too little evidence: stays NaN rather than guessed
        y, tp = Y[np.ix_(rows, cols)], [tips[r] for r in rows]
        if method in ("global", "nearest", "weighted"):
            d = tree.distance_matrix(tp, [target])[:, 0]
            w = {"global": np.ones(len(d)), "nearest": (d <= d.min() + 1e-6).astype(float),
                 "weighted": 1 / np.maximum(d, 1e-3)}[method]  # fmt: skip
            w /= w.sum()
            mean[cols] = w @ y
            W[rows] += w * len(cols)
            continue
        grid = {"brownian": [1.0], "pagel": _LAMBDAS, "ou": _HALF_LIVES}[method]
        fits = [_solve(_kernel(tree, tp, target, method, p)[0], y) for p in grid]
        if pooled:
            # One variance for all axes, so rotating the embedding changes nothing.
            ll = [-0.5 * ((len(rows) - 1) * np.log(f[4].mean()) + np.linalg.slogdet(f[0])[1] * -1 + np.log(f[2])) for f in fits]
            best = np.full(len(cols), int(np.argmax(ll)))
        else:
            best = np.stack([f[-1] for f in fits]).argmax(0)
        for g in np.unique(best):
            m = best == g
            c_idx = np.asarray(cols)[m]
            _, c, var, nugget = _kernel(tree, tp, target, method, grid[g])
            Ki, one, total, mu, s2, _ = fits[g]
            w = Ki @ c + one * (1 - one @ c) / total  # best linear unbiased weights
            v = var - c @ Ki @ c + (1 - one @ c) ** 2 / total + (nugget if observed_tip else 0)
            mean[c_idx] = w @ y[:, m]
            sd[c_idx] = np.sqrt(np.maximum(v, 0) * s2[m])
            df[c_idx] = len(rows) - 1
            par[c_idx] = grid[g]
            W[rows] += w * m.sum()
    stat = method in STATISTICAL
    return Estimate(mean, sd if stat else None, df if stat else None, par if stat else None, W / max(np.isfinite(mean).sum(), 1))


def interval(e: Estimate, level: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    from scipy.stats import t

    h = t.ppf(0.5 + level / 2, np.nan_to_num(e.df, nan=1)) * e.sd
    return e.mean - h, e.mean + h
