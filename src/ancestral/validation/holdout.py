"""Hidden-species experiments: predict a living species from its relatives.

Leakage rule: when a species is hidden, every tape on which it was recorded is
removed from the evidence of all other species too, so a shared recording
session can never help.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ancestral.acoustic_features.features import SCALARS
from ancestral.dataset import Evidence, Traits
from ancestral.phylogeny.tree import Phylogeny
from ancestral.reconstruction.methods import METHODS, STATISTICAL, interval, reconstruct

ALL_METHODS = [*METHODS, "equipment"]


def _equipment(t: Traits, Y: np.ndarray, rate: float) -> np.ndarray:
    """Control: ignore biology, average species recorded at similar sample rates."""
    d = np.abs(np.log2(t.sample_rate / rate))
    w = 1 / (d + 0.25)
    ok = np.isfinite(Y)
    den = (w[:, None] * ok).sum(0)
    return np.where(den > 0, (w[:, None] * np.nan_to_num(Y)).sum(0) / np.maximum(den, 1e-9), np.nan)


def predict_hidden(ev: Evidence, tree: Phylogeny, hidden: str, method: str, model: str | None, call: str = "all",
                   also_hide: set[str] = frozenset(), only: set[str] | None = None) -> dict:  # fmt: skip
    """Reconstruct one hidden species. Returns prediction, truth and evidence."""
    truth = ev.traits(model, call)
    if hidden not in truth.species:
        raise KeyError(f"no usable recordings of {hidden} for call type {call!r}")
    i = truth.species.index(hidden)
    tapes = set(ev.rec.session[ev.rec.species.isin({hidden, *also_hide})])
    rows = ev.rows(call, tapes)
    names = ev.rec.species.iloc[rows]
    keep = ~names.isin({hidden, *also_hide})
    if only is not None:
        keep &= names.isin(only)
    t = ev.traits(model, call, rows[keep.to_numpy()])
    tip = tree.tip_of[hidden]
    est, parts = {}, [("scalars", False), ("profile", False)] + ([("embedding", True)] if model else [])
    for part, pooled in parts:
        Y = getattr(t, part)
        if method == "equipment":
            est[part] = _equipment(t, Y, truth.sample_rate[i])
        else:
            est[part] = reconstruct(tree, t.species, Y, tip, method, observed_tip=True, pooled=pooled)
    return {"estimate": est, "truth": {p: getattr(truth, p)[i] for p, _ in parts}, "evidence": t, "all": truth}


def _mean(x):
    return x if isinstance(x, np.ndarray) else x.mean


def score(res: dict, hidden: str) -> dict:
    """Error of one prediction. Scalar errors are in between-species SDs."""
    ev, tr, est = res["evidence"], res["truth"], res["estimate"]
    spread = np.nanstd(ev.scalars, axis=0, ddof=1)
    err = (_mean(est["scalars"]) - tr["scalars"]) / spread
    dp = _mean(est["profile"]) - tr["profile"]
    out = {
        "mae": float(np.nanmean(np.abs(err))),
        "rmse": float(np.sqrt(np.nanmean(err**2))),
        "profile_rmse_db": float(np.sqrt(np.nanmean(dp**2))),
        "n_evidence": len(ev.species),
    }
    out |= {f"err_{k}": float(e) for k, e in zip(SCALARS, err)}
    s = est["scalars"]
    if not isinstance(s, np.ndarray) and s.sd is not None:
        for level in (0.5, 0.8, 0.95):
            lo, hi = interval(s, level)
            out[f"cover_{int(level * 100)}"] = float(np.mean((tr["scalars"] >= lo) & (tr["scalars"] <= hi)))
    if "embedding" in tr:
        centre = ev.embedding.mean(0)  # evidence only: the hidden species does not shift it
        p, q = _mean(est["embedding"]) - centre, tr["embedding"] - centre
        A = res["all"].embedding - centre
        out["embedding_distance"] = float(np.linalg.norm(_mean(est["embedding"]) - tr["embedding"]))
        if np.linalg.norm(p) > 1e-6:  # undefined for the global mean, which is the centre
            sims = A @ p / (np.linalg.norm(A, axis=1) * np.linalg.norm(p))
            out["cosine"] = float(p @ q / (np.linalg.norm(p) * np.linalg.norm(q)))
            k = res["all"].species.index(hidden)
            out["rank"] = int((sims > sims[k]).sum() + 1)
            out["n_candidates"] = len(sims)
    return out


def leave_one_out(ev, tree, model, call="all", methods=ALL_METHODS, only=None) -> pd.DataFrame:
    rows = []
    for sp in ev.traits(model, call).species:
        if only is not None and sp not in only:
            continue
        for m in methods:
            r = predict_hidden(ev, tree, sp, m, model, call, only=only)
            rows.append({"species": sp, "method": m, "model": model, "call": call, **score(r, sp)})
    return pd.DataFrame(rows)


def clade_holdout(ev, tree, model, clades: dict[str, list[str]], methods=ALL_METHODS) -> pd.DataFrame:
    """Hide a whole group at once: no close relative is left to copy."""
    rows = []
    for name, members in clades.items():
        for sp in members:
            for m in methods:
                r = predict_hidden(ev, tree, sp, m, model, also_hide=set(members))
                rows.append({"clade": name, "species": sp, "method": m, "model": model, **score(r, sp)})
    return pd.DataFrame(rows)


def self_consistency(ev, model, call="all", repeats=20, seed=0) -> pd.DataFrame:
    """Ceiling: predict a species from half of its own tapes."""
    rng = np.random.default_rng(seed)
    base = ev.traits(model, call)
    rows = []
    for i, sp in enumerate(base.species):
        idx = ev.rows(call)
        idx = idx[(ev.rec.species.iloc[idx] == sp).to_numpy()]
        tapes = ev.rec.session.iloc[idx].unique()
        if len(tapes) < 2:
            continue
        for _ in range(repeats):
            half = set(rng.permutation(tapes)[: len(tapes) // 2])
            a = ev.rec.session.iloc[idx].isin(half).to_numpy()
            ta, tb = (ev.traits(model, call, idx[m], min_recordings=1) for m in (a, ~a))
            others = np.delete(np.arange(len(base.species)), i)
            spread = np.nanstd(base.scalars[others], axis=0, ddof=1)
            c = base.embedding[others].mean(0)
            p, q = ta.embedding[0] - c, tb.embedding[0] - c
            rows.append({"species": sp, "mae": float(np.nanmean(np.abs((ta.scalars[0] - tb.scalars[0]) / spread))),
                         "cosine": float(p @ q / np.linalg.norm(p) / np.linalg.norm(q))})  # fmt: skip
    return pd.DataFrame(rows).groupby("species", as_index=False).mean()


def permutation_test(ev, tree, model, method="pagel", n=200, seed=0, only=None) -> dict:
    """Does the real tree predict better than trees with shuffled species?

    Uses species means without per-species tape removal, identically for the
    real and shuffled trees, so the comparison itself is fair.
    """
    t = ev.traits(model)
    keep = [i for i, s in enumerate(t.species) if only is None or s in only]
    sp, S, E = [t.species[i] for i in keep], t.scalars[keep], t.embedding[keep]
    # Species means span at most n_species directions. Rotating onto them is exact
    # (all methods are linear and rotation-invariant) and far faster.
    E = E @ np.linalg.svd(E, full_matrices=False)[2].T
    rng = np.random.default_rng(seed)

    def run(order):
        mae, cos = [], []
        for i in range(len(sp)):
            o = np.delete(np.arange(len(sp)), i)
            names = [sp[order[j]] for j in o]
            tip = tree.tip_of[sp[order[i]]]
            s = reconstruct(tree, names, S[o], tip, method, True).mean
            e = reconstruct(tree, names, E[o], tip, method, True, pooled=True).mean
            mae.append(np.nanmean(np.abs(s - S[i]) / np.nanstd(S[o], axis=0, ddof=1)))
            c = E[o].mean(0)
            p, q = e - c, E[i] - c
            cos.append(p @ q / max(np.linalg.norm(p) * np.linalg.norm(q), 1e-12) if np.linalg.norm(p) > 1e-6 else 0.0)
        return np.mean(mae), np.mean(cos)

    real = run(np.arange(len(sp)))
    null = np.array([run(rng.permutation(len(sp))) for _ in range(n)])
    return {
        "method": method, "n_permutations": n, "n_species": len(sp),
        "mae": real[0], "mae_null_mean": null[:, 0].mean(), "mae_p": (1 + (null[:, 0] <= real[0]).sum()) / (n + 1),
        "cosine": real[1], "cosine_null_mean": null[:, 1].mean(), "cosine_p": (1 + (null[:, 1] >= real[1]).sum()) / (n + 1),
    }  # fmt: skip
