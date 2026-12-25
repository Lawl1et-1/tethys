"""Predict hidden species, with every setting chosen without them.

All models are generalised least squares, so leaving species S out needs no
refit. With P = K^-1 - K^-1 X (X' K^-1 X)^-1 X' K^-1, the prediction error for S
when S is hidden is P_SS^-1 (P y)_S, and its REML terms follow the same way.
"""
from __future__ import annotations

import numpy as np

from ancestral.v2.bench import Group

LAMBDAS = np.linspace(0, 1, 11)
NOISE = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
SHRINK = np.linspace(0, 1, 5)


class Fit:
    """One feature, one design. K: settings x species x species."""

    def __init__(self, K: np.ndarray, X: np.ndarray, y: np.ndarray):
        Ki = np.linalg.inv(K)
        A = np.einsum("mij,jp->mip", Ki, X)
        XAX = np.einsum("ip,miq->mpq", X, A)
        self.P = Ki - np.einsum("mip,mpq,mjq->mij", A, np.linalg.inv(XAX), A)
        self.y, self.n, self.p = y, len(y), X.shape[1]
        self.Py = np.einsum("mij,j->mi", self.P, y)
        self.q = self.Py @ y
        self.logdet = np.linalg.slogdet(K)[1] + np.linalg.slogdet(XAX)[1]

    def _reml(self, q, logdet, n):
        s2 = np.maximum(q / (n - self.p), 1e-12)
        return -0.5 * ((n - self.p) * np.log(s2) + logdet), s2

    def one(self):
        """Hide each species i: (prediction, sd) at the REML setting of the rest."""
        d = np.einsum("mii->mi", self.P)
        r = self.Py / d
        ll, s2 = self._reml(self.q[:, None] - self.Py**2 / d, self.logdet[:, None] + np.log(d), self.n - 1)
        b = ll.argmax(0)
        i = np.arange(self.n)
        return self.y - r[b, i], np.sqrt(s2[b, i] / d[b, i])

    def two(self):
        """Hide i and j: matrix [i, j] of predictions of j, settings chosen without both."""
        d = np.einsum("mii->mi", self.P)
        a, c = d[:, :, None], d[:, None, :]
        det = a * c - self.P**2
        det = np.where(np.eye(self.n, dtype=bool), 1.0, np.maximum(det, 1e-300))
        u, v = self.Py[:, :, None], self.Py[:, None, :]
        ri, rj = (c * u - self.P * v) / det, (a * v - self.P * u) / det
        ll, _ = self._reml(self.q[:, None, None] - (u * ri + v * rj), self.logdet[:, None, None] + np.log(det), self.n - 2)
        b = ll.argmax(0)
        out = self.y - np.take_along_axis(rj, b[None], 0)[0]
        np.fill_diagonal(out, np.nan)
        return out


def kernels(C, tapes, noise=(0.0,)):
    C = C / np.diag(C).mean()
    D = np.eye(len(C))
    return np.array([lam * C + (1 - lam) * D + k * np.diag(1 / tapes) + 1e-6 * D for lam in LAMBDAS for k in noise])


def _ones(n):
    return np.ones((n, 1))


def _fill(ix, n, v):
    out = np.full((n, *v.shape[1:]) if v.ndim == 1 else (n, n), np.nan)
    if v.ndim == 1:
        out[ix] = v
    else:
        out[np.ix_(ix, ix)] = v
    return out


def gls(g: Group, j: int, Y, trees=None, noise=(0.0,), size=False, inner=False):
    """Tree model for feature j. Returns (prediction, sd, inner predictions)."""
    ix = np.flatnonzero(np.isfinite(Y[:, j]))
    X = np.column_stack([_ones(len(ix)), g.size[ix]]) if size else _ones(len(ix))
    P, S, T = [], [], []
    for C in [g.main] if trees is None else trees:
        f = Fit(kernels(C[np.ix_(ix, ix)], g.tapes[ix, j], noise), X, Y[ix, j])
        p, s = f.one()
        P.append(p); S.append(s)  # noqa: E702
        if inner:
            T.append(f.two())
    P, S, n = np.array(P), np.array(S), len(Y)
    sd = np.sqrt((S**2).mean(0) + P.var(0))
    return _fill(ix, n, P.mean(0)), _fill(ix, n, sd), _fill(ix, n, np.mean(T, 0)) if inner else None


def plain(g: Group, j: int, Y, size=False, inner=False):
    """Group mean, or a straight line on body length: no tree."""
    ix = np.flatnonzero(np.isfinite(Y[:, j]))
    X = np.column_stack([_ones(len(ix)), g.size[ix]]) if size else _ones(len(ix))
    f = Fit(np.eye(len(ix))[None], X, Y[ix, j])
    p, s = f.one()
    return _fill(ix, len(Y), p), _fill(ix, len(Y), s), _fill(ix, len(Y), f.two()) if inner else None


def nearest(g: Group, j: int, Y):
    out = np.full(len(Y), np.nan)
    d = np.diag(g.main)[:, None] + np.diag(g.main)[None] - 2 * g.main
    for i in np.flatnonzero(np.isfinite(Y[:, j])):
        o = [k for k in range(len(Y)) if k != i and np.isfinite(Y[k, j])]
        m = d[i, o].min()
        out[i] = np.mean([Y[k, j] for k in o if d[i, k] <= m + 1e-6])
    return out


def equipment(g: Group, j: int, Y):
    """Ignore biology: average species recorded at similar sample rates."""
    out = np.full(len(Y), np.nan)
    for i in np.flatnonzero(np.isfinite(Y[:, j])):
        o = np.array([k for k in range(len(Y)) if k != i and np.isfinite(Y[k, j])])
        w = 1 / (np.abs(g.rate[o] - g.rate[i]) + 0.25)
        out[i] = w @ Y[o, j] / w.sum()
    return out


def tape_model(g: Group, j: int):
    """Tree + species + tape + body length + sample rate, predicted at the average rate."""
    out = np.full(len(g.species), np.nan)
    ok = np.isfinite(g.tape_y[:, j])
    y, sp, z = g.tape_y[ok, j], g.tape_sp[ok], g.tape_rate[ok]
    C = g.main / np.diag(g.main).mean()
    for i in np.unique(sp):
        tr = sp != i
        u, inv = np.unique(sp[tr], return_inverse=True)
        zb = np.mean([z[tr][inv == k].mean() for k in range(len(u))])
        X = np.column_stack([np.ones(tr.sum()), g.size[sp[tr]] - g.size[u].mean(), z[tr] - zb])
        if np.ptp(X[:, 2]) < 1e-6:
            X = X[:, :2]
        x0 = np.array([1, g.size[i] - g.size[u].mean(), 0.0])[: X.shape[1]]
        best = (-np.inf, np.nan)
        for lam in LAMBDAS:
            G = lam * C + (1 - lam) * np.eye(len(C))
            for noise in NOISE[1:]:
                K = G[np.ix_(sp[tr], sp[tr])] + noise * np.eye(tr.sum())
                Ki = np.linalg.inv(K)
                XK = X.T @ Ki
                V = np.linalg.pinv(XK @ X)
                b = V @ XK @ y[tr]
                r = y[tr] - X @ b
                n, p = X.shape
                ll = -0.5 * ((n - p) * np.log(max(r @ Ki @ r / (n - p), 1e-12)) + np.linalg.slogdet(K)[1] + np.linalg.slogdet(XK @ X)[1])
                if ll > best[0]:
                    best = (ll, x0 @ b + lam * C[i, sp[tr]] @ Ki @ r)
        out[i] = best[1]
    return out


def shrink(mean, tree, inner_mean, inner_tree, truth):
    """Pull the tree estimate toward the mean; strength chosen on the other species."""
    out = np.full(len(truth), np.nan)
    for i in np.flatnonzero(np.isfinite(tree)):
        e = [np.nanmean(np.abs((1 - s) * inner_tree[i] + s * inner_mean[i] - truth)) for s in SHRINK]
        s = SHRINK[int(np.argmin(e))]
        out[i] = (1 - s) * tree[i] + s * mean[i]
    return out


SIMPLEX = np.array([(a, b, 10 - a - b) for a in range(11) for b in range(11 - a)]) / 10


def blend(parts, inners, truth, scale):
    """parts: 3 x species x features. Weights for species i minimise the inner error of the rest."""
    n = truth.shape[0]
    pred, sd, W = np.full(truth.shape, np.nan), np.full(truth.shape, np.nan), np.zeros((n, 3))
    for i in range(n):
        E = np.einsum("wk,kjf->wjf", SIMPLEX, inners[:, i]) - truth  # weights x species x features
        E[:, i] = np.nan
        with np.errstate(all="ignore"):
            err = np.nanmean(np.nanmean(np.abs(E) / scale, axis=2), axis=1)
        w = int(np.argmin(err))
        W[i], pred[i] = SIMPLEX[w], SIMPLEX[w] @ parts[:, i]
        sd[i] = np.sqrt(np.nanmean(E[w] ** 2, axis=0))
    return pred, sd, W
