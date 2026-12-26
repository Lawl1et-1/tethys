"""Candidate 5: one Bayesian model for all traits of a call type.

  unit value  = mean + size effect + tree effect + own effect        (the species)
              + source shift + equipment slope + unit noise          (nuisance)
  tree effect ~ N(0, tree x trait covariance), own effect ~ N(0, trait covariance)

The ratio of the two covariances is the balance between tree and group mean,
learned per trait. Covariances have half-t scales and correlations pulled hard
toward zero (Huang and Wand 2013, nu = 20: prior SD of a correlation 0.22).
Gibbs sampling: every step is an exact conditional draw, except that the dated
tree is drawn uniformly at each step. That averages over all 150 trees and
ignores what the calls themselves say about the tree.
Traits are standardised with training data only.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr, ndtri
from scipy.stats import wishart

from ancestral.v3.models import MODERN, PUBLISHED, Units, World

NU, SCALE = 20.0, 0.7
SD_SIZE, SD_PUBLISHED, SD_MODERN, SD_RATE = 0.15, 0.5, 0.3, 0.15  # priors, in SDs of the trait


def _draw_cov(rng, S, n, a):
    T = len(a)
    Pr = wishart.rvs(df=NU + T - 1 + n, scale=np.linalg.inv(2 * NU * np.diag(1 / a) + S), random_state=rng)
    Pr = np.atleast_2d(Pr)
    a = (NU * np.diag(Pr) + 1 / SCALE**2) / rng.gamma((NU + T) / 2, size=T)
    return Pr, a


def fit(u: Units, w: World, i: int | None, draws=1500, burn=500, seed=0, keep=False):
    """Posterior of hidden species i: (traits x 2) mean and SD, or all draws when keep is set."""
    rng = np.random.default_rng(seed)
    assert i is None or not (u.sp == i).any(), "the hidden species is in the training data"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c0, s0 = np.nanmean(u.Y, 0), np.nanstd(u.Y, 0, ddof=1)
    Y, B, V = (u.Y - c0) / s0, (u.bound - c0) / s0, np.where(np.isfinite(u.V), u.V, 0) / s0**2 + 1e-3
    N, T = Y.shape
    sp, inv = np.unique(u.sp, return_inverse=True)
    S = len(sp)
    sz, zs = w.size[sp].mean(), w.size[sp].std()
    z = np.where(np.isfinite(u.rate), u.rate, np.nanmean(u.rate) if np.isfinite(u.rate).any() else 0.0)
    z = (z - z.mean()) / (z.std() + 1e-9)
    F = np.column_stack([np.ones(N), (w.size[u.sp] - sz) / zs, u.src == PUBLISHED, u.src == MODERN, z]).astype(float)
    k = F.shape[1]
    H = np.zeros((N, S))
    H[np.arange(N), inv] = 1
    Z = np.hstack([F, H, H])
    prior = np.diag([1 / 25, 1 / SD_SIZE**2, 1 / SD_PUBLISHED**2, 1 / SD_MODERN**2, 1 / SD_RATE**2])
    pub = u.src == PUBLISHED
    G = [Z[m].T @ Z[m] for m in (~pub, pub)]
    C = w.trees / np.diagonal(w.trees, axis1=1, axis2=2).mean(1)[:, None, None]
    Ci = np.linalg.inv(C[:, sp[:, None], sp] + 1e-6 * np.eye(S))
    if i is not None:
        A = np.einsum("tj,tjk->tk", C[:, i, sp], Ci)
        left = np.maximum(C[:, i, i] - (A * C[:, i, sp]).sum(1), 1e-6)
    seen, low = np.isfinite(Y), ~np.isfinite(Y) & np.isfinite(B)
    X = np.where(seen, Y, np.where(low, B + 0.3, 0.0))
    PT, PE, PR = 2 * np.eye(T), 2 * np.eye(T), [2 * np.eye(T), 2 * np.eye(T)]
    at, ae, ar = np.ones(T), np.ones(T), [np.ones(T), np.ones(T)]
    n = Z.shape[1]
    out, extra = [], []
    for it in range(burn + draws):
        t = rng.integers(len(C))
        # All species and nuisance effects together, given the unit values.
        Q = sum(np.kron(g, p) for g, p in zip(G, PR))
        Q[: k * T, : k * T] += np.kron(prior, np.eye(T))
        a, b = k * T, (k + S) * T
        Q[a:b, a:b] += np.kron(Ci[t], PT)
        Q[b:, b:] += np.kron(np.eye(S), PE)
        rhs = sum(Z[m].T @ X[m] @ p for m, p in zip((~pub, pub), PR)).ravel()
        L = cholesky(Q, lower=True, check_finite=False)
        W = solve_triangular(L.T, solve_triangular(L, rhs, lower=True, check_finite=False) + rng.standard_normal(n * T), check_finite=False).reshape(n, T)
        fixed, tr, own = W[:k], W[k : k + S], W[k + S :]
        PT, at = _draw_cov(rng, tr.T @ Ci[t] @ tr, S, at)
        PE, ae = _draw_cov(rng, own.T @ own, S, ae)
        M = Z @ W
        for q, m in enumerate((~pub, pub)):
            E = X[m] - M[m]
            PR[q], ar[q] = _draw_cov(rng, E.T @ E, m.sum(), ar[q])
        # Unit values given everything else; missing entries follow from the other traits.
        y = Y.copy()
        for r, j in zip(*np.nonzero(low)):
            # The true value is integrated out first; drawing the two in turn would hardly move.
            p = PR[int(pub[r])]
            m = M[r, j] - (p[j] @ (X[r] - M[r]) - p[j, j] * (X[r, j] - M[r, j])) / p[j, j]
            sd = np.sqrt(1 / p[j, j] + V[r, j])
            y[r, j] = m - sd * ndtri(max(rng.uniform() * ndtr((m - B[r, j]) / sd), 1e-300))
            c = p[j, j] + 1 / V[r, j]
            X[r, j] = (p[j, j] * m + y[r, j] / V[r, j]) / c + rng.standard_normal() / np.sqrt(c)
        obs = seen | low
        for q, m in enumerate((~pub, pub)):
            if m.any():
                d = np.where(obs[m], 1 / V[m], 0.0)
                P = PR[q] + np.einsum("ni,ij->nij", d, np.eye(T))
                r = M[m] @ PR[q] + d * np.where(obs[m], y[m], 0.0)
                Lc = np.linalg.cholesky(P)
                mu = np.linalg.solve(P, r[..., None])[..., 0]
                X[m] = mu + np.linalg.solve(np.swapaxes(Lc, 1, 2), rng.standard_normal((*mu.shape, 1)))[..., 0]
        if it < burn:
            continue
        if i is not None:
            half = lambda p, v: np.linalg.solve(np.linalg.cholesky(p).T, rng.standard_normal(T)) * np.sqrt(v)  # noqa: E731
            out.append(fixed[0] + fixed[1] * (w.size[i] - sz) / zs + A[t] @ tr + half(PT, left[t]) + half(PE, 1.0))
        if keep:
            a, b = np.diag(np.linalg.inv(PT)), np.diag(np.linalg.inv(PE))
            extra.append({"balance": a / (a + b), "total": np.sqrt(a + b), "size": fixed[1] * s0, "species": (fixed[0] + np.outer((w.size[sp] - sz) / zs, fixed[1]) + tr + own) * s0 + c0})
    D = np.array(out) * s0 + c0 if out else None
    if keep:
        return D, {q: np.array([e[q] for e in extra]) for q in extra[0]}, sp
    return np.column_stack([D.mean(0), D.std(0, ddof=1)])
