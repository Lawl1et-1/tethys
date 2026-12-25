"""The frozen benchmark: truth, scale and evidence for every call type and feature."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ancestral.v2.calls import FEATURES

ROOT = Path(__file__).resolve().parents[3]
KINDS = ("whistle", "pulsed", "baleen_call")
F = list(FEATURES)
LOG = np.array([FEATURES[k] for k in F])


@dataclass
class Group:
    kind: str
    species: list[str]
    truth: np.ndarray  # species x features: mean over tapes of tape medians
    old: np.ndarray  # species x features: mean over tapes of tape means (version 1)
    tapes: np.ndarray  # species x features: tapes behind each value
    rate: np.ndarray  # log2 sample rate, median of the species' recordings
    size: np.ndarray  # log2 body length
    shared: np.ndarray  # trees x species x species, time from the crown to the common ancestor
    main: np.ndarray  # the same for the version 1 tree
    tape_y: np.ndarray  # tape x features
    tape_sp: np.ndarray  # index of the species of each tape
    tape_rate: np.ndarray


def to_model(d: pd.DataFrame) -> np.ndarray:
    X = d[F].to_numpy(float)
    return np.where(LOG, np.log2(np.maximum(X, 1e-3)), X)


def body_length() -> dict[str, float]:
    t = pd.read_csv(ROOT / "data/reference/body_length_m.csv")
    return dict(zip(t.species, t.length_m))


def load(table: str = "measured", min_recordings: int = 5, min_values: int = 3, species: dict | None = None,
         folder: str = "v2") -> dict[str, Group]:  # fmt: skip
    from ancestral.phylogeny.tree import Phylogeny

    d = pd.read_parquet(ROOT / "data" / folder / f"{table}.parquet")
    z = np.load(ROOT / "data/phylogeny/lloyd_slater_sample.npz")
    names, size = list(z["species"]), body_length()
    tree = Phylogeny.from_json(ROOT / "data/phylogeny/cetacea.json")
    out = {}
    for kind in KINDS:
        g = d[d.kind == kind].reset_index(drop=True)
        g = g[g.groupby("session").species.transform("nunique") == 1].reset_index(drop=True)
        n = g.groupby("species").size()
        sp = sorted(species[kind]) if species else sorted(n[n >= min_recordings].index)
        X = to_model(g)
        truth, old, tapes, rate, ty, ts, tr = [], [], [], [], [], [], []
        for i, s in enumerate(sp):
            ix = np.flatnonzero(g.species == s)
            enough = np.isfinite(X[ix]).sum(0) >= min_values
            med, avg = [], []
            for _, t in g.iloc[ix].groupby("session"):
                v = pd.DataFrame(X[t.index])
                med.append(v.median().to_numpy()); avg.append(v.mean().to_numpy())  # noqa: E702
                ts.append(i); tr.append(np.log2(t.rate.median()))  # noqa: E702
            med, avg = (np.where(enough, np.array(a), np.nan) for a in (med, avg))
            ty.append(med)
            truth.append(pd.DataFrame(med).mean().to_numpy()); old.append(pd.DataFrame(avg).mean().to_numpy())  # noqa: E702
            tapes.append(np.isfinite(med).sum(0)); rate.append(np.log2(g.rate.iloc[ix].median()))  # noqa: E702
        pos = [names.index(s) for s in sp]
        tips = [tree.tip_of[s] for s in sp]
        out[kind] = Group(kind, sp, np.array(truth), np.array(old), np.array(tapes, float), np.array(rate),
                          np.log2([size[s] for s in sp]), z["shared"][:, pos][:, :, pos], tree.shared_matrix(tips, tips),
                          np.concatenate(ty), np.array(ts), np.array(tr))  # fmt: skip
    return out


def freeze(groups: dict[str, Group], path: Path) -> dict:
    b = {"species": {k: g.species for k, g in groups.items()}, "features": F,
         "scale": {k: [None if np.isfinite(g.truth[:, j]).sum() < 5 else float(np.nanstd(g.truth[:, j], ddof=1)) for j in range(len(F))]
                   for k, g in groups.items()},
         "truth": {k: np.where(np.isfinite(g.truth), g.truth.round(5), None).tolist() for k, g in groups.items()}}  # fmt: skip
    b["sha256"] = hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
    path.write_text(json.dumps(b, indent=1))
    return b


def scales(b: dict) -> dict[str, np.ndarray]:
    return {k: np.array([np.nan if v is None else v for v in s]) for k, s in b["scale"].items()}
