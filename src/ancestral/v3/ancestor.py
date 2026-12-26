"""Estimates for extinct ancestors with the models of version 3."""
from __future__ import annotations

import numpy as np

from ancestral.v3.bayes import fit
from ancestral.v3.models import Units, World, group_mean, simple

SIMPLE = {"old": (False, False, False), "b": (False, True, False), "b_trees": (True, True, False), "b_trees_size": (True, True, True)}
LABELS = {
    "old": "Pagel's lambda, version 1 tree (old method)", "b": "Old method plus tape noise", "b_trees": "Tape noise, averaged over 150 trees",
    "b_trees_size": "Tape noise, 150 trees and body length", "full": "Hierarchical Bayesian model", "average": "Average of three tree models", "mean": "Group mean, no tree",
}  # fmt: skip


def with_ancestor(w: World, names: list[str], descendants: list[str]) -> tuple[World, int]:
    """The world plus one more point: the common ancestor of the given living species."""
    d = [names.index(s) for s in descendants if s in names]
    assert len(d) >= 2, "an ancestor needs two living descendants"

    def grow(C):
        pairs = C[np.ix_(d, d)]
        depth = pairs[~np.eye(len(d), dtype=bool)].min()
        row = np.minimum(C[d[0]], depth)
        return np.block([[C, row[:, None]], [row[None], np.array([[depth]])]])

    size = np.r_[w.size, w.size[d].mean()]  # its own body length is unknown
    return World(grow(w.main), np.stack([grow(C) for C in w.trees]), size), len(names)


def estimate(model: str, u: Units, w: World, i: int, seed: int = 7) -> np.ndarray:
    """traits x (mean, sd) at point i, which holds no data."""
    if model == "mean":
        return group_mean(u, w, i)
    if model in SIMPLE:
        return simple(u, w, i, *SIMPLE[model], ancestor=True)
    if model == "full":
        seen = np.isfinite(u.Y).any(1) | np.isfinite(u.bound).any(1)
        return fit(u.take(seen), w, i, seed=seed)
    p = np.array([estimate(m, u, w, i, seed) for m in ("b_trees", "b_trees_size", "full")])
    return np.column_stack([p[..., 0].mean(0), np.sqrt((p[..., 1] ** 2).mean(0) + p[..., 0].var(0))])
