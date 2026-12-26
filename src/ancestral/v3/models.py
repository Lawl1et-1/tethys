"""The six candidates of docs/PROTOCOL_V3.md. Each predicts one species it has never seen.

Units are tapes, modern recording days or published studies. Every function gets
training units only, so nothing about the hidden species can leak in.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

LAMBDAS = np.linspace(0, 1, 11)
NOISE = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
WATKINS, MODERN, PUBLISHED = 0, 1, 2


@dataclass
class Units:
    """Rows are units, columns are traits, values on the log2 scale."""

    Y: np.ndarray  # nan where missing
    bound: np.ndarray  # lower bound where the value ran out of the file's band, else nan
    V: np.ndarray  # squared standard error of each value from the calls inside the unit
    sp: np.ndarray  # species index into the tree and size arrays
    src: np.ndarray
    rate: np.ndarray  # log2 sample rate, nan for papers

    def take(self, m) -> "Units":
        return Units(*(getattr(self, k)[m] for k in ("Y", "bound", "V", "sp", "src", "rate")))


@dataclass
class World:
    main: np.ndarray  # shared time on the version 1 tree, species x species
    trees: np.ndarray  # the same for the dated trees
    size: np.ndarray  # log2 body length


def shifted(u: Units) -> Units:
    """Move published values onto the scale of the measured ones."""
    Y = u.Y.copy()
    pub = u.src == PUBLISHED
    for j in range(Y.shape[1]):
        d = []
        for s in np.unique(u.sp[pub]):
            a, b = Y[(u.sp == s) & ~pub, j], Y[(u.sp == s) & pub, j]
            if np.isfinite(a).any() and np.isfinite(b).any():
                d.append(np.nanmean(a) - np.nanmean(b))
        if len(d) >= 3:
            Y[pub, j] += np.mean(d)
    return replace(u, Y=Y)


def species_means(u: Units, j: int):
    """(species, mean over units, number of units) for one trait."""
    ok = np.isfinite(u.Y[:, j])
    s = np.unique(u.sp[ok])
    return s, np.array([u.Y[ok & (u.sp == k), j].mean() for k in s]), np.array([(ok & (u.sp == k)).sum() for k in s], float)


def gls(y, n, C, c, X, x0, noise=(0.0,), own=None):
    """own: depth of the predicted point on each tree, for an ancestor. A living species sits at full depth.

    C: trees x species x species, c: trees x species. REML setting per tree, then the mean over trees."""
    m = np.diagonal(C, axis1=1, axis2=2).mean(1)
    C, c = C / m[:, None, None], c / m[:, None]
    o = np.ones(len(C)) if own is None else own / m
    D = np.eye(len(y))
    lam, k = (a.ravel() for a in np.meshgrid(LAMBDAS, noise, indexing="ij"))
    K = lam[:, None, None] * C[:, None] + ((1 - lam)[:, None, None] * D + k[:, None, None] * np.diag(1 / n) + 1e-6 * D)
    Ki = np.linalg.inv(K)
    A = Ki @ X
    V = np.linalg.inv(np.einsum("ip,tmiq->tmpq", X, A))
    b = np.einsum("tmpq,tmiq,i->tmp", V, A, y)
    r = y - np.einsum("ip,tmp->tmi", X, b)
    Kr = np.einsum("tmij,tmj->tmi", Ki, r)
    df = len(y) - X.shape[1]
    s2 = np.maximum((r * Kr).sum(-1) / df, 1e-12)
    ll = -0.5 * (df * np.log(s2) + np.linalg.slogdet(K)[1] - np.linalg.slogdet(V)[1])
    q = lam[None, :, None] * c[:, None]  # covariance with the hidden species
    mean = b @ x0 + (q * Kr).sum(-1)
    Kq = np.einsum("tmij,tmj->tmi", Ki, q)
    h = x0 - np.einsum("tmi,ip->tmp", Kq, X)
    var = s2 * np.maximum(1 - lam * (1 - o[:, None]) - (q * Kq).sum(-1) + np.einsum("tmp,tmpq,tmq->tm", h, V, h), 1e-9)
    t, best = np.arange(len(C)), ll.argmax(1)
    p, v = mean[t, best], var[t, best]
    return p.mean(), np.sqrt(v.mean() + p.var())


def simple(u: Units, w: World, i: int, trees: bool, noise: bool, size: bool, rate: float | None = None, ancestor: bool = False):
    """Candidates 1 to 4 for hidden species i. rate adds equipment as a covariate."""
    assert not (u.sp == i).any(), "the hidden species is in the training data"
    u = shifted(u)
    out = np.full((u.Y.shape[1], 2), np.nan)
    C = w.trees if trees else w.main[None]
    for j in range(len(out)):
        s, y, n = species_means(u, j)
        if len(s) < 5:
            continue
        X, x0 = [np.ones(len(s))], [1.0]
        if size:
            X.append(w.size[s] - w.size[s].mean()); x0.append(w.size[i] - w.size[s].mean())  # noqa: E702
        if rate is not None:
            z = np.array([np.nanmean(np.r_[u.rate[u.sp == k], np.nan]) if np.isfinite(u.rate[u.sp == k]).any() else np.nan for k in s])
            z = np.where(np.isfinite(z), z, np.nanmean(z))
            X.append(z - z.mean()); x0.append(rate - z.mean())  # noqa: E702
        out[j] = gls(y, n, C[:, s[:, None], s], C[:, i, s], np.column_stack(X), np.array(x0), NOISE if noise else (0.0,), C[:, i, i] if ancestor else None)
    return out


def group_mean(u: Units, w: World, i: int):
    u = shifted(u)
    out = np.full((u.Y.shape[1], 2), np.nan)
    for j in range(len(out)):
        s, y, _ = species_means(u, j)
        if len(s) >= 5:
            out[j] = y.mean(), y.std(ddof=1) * np.sqrt(1 + 1 / len(y))
    return out


def equipment(u: Units, w: World, i: int, rate: float):
    """No biology: species recorded at a similar sample rate count more."""
    u = shifted(u)
    out = np.full((u.Y.shape[1], 2), np.nan)
    for j in range(len(out)):
        s, y, _ = species_means(u, j)
        z = np.array([np.nanmean(u.rate[u.sp == k]) if np.isfinite(u.rate[u.sp == k]).any() else np.nan for k in s])
        ok = np.isfinite(z)
        if ok.sum() >= 5:
            k = 1 / (np.abs(z[ok] - rate) + 0.25)
            out[j] = k @ y[ok] / k.sum(), y[ok].std(ddof=1)
    return out
