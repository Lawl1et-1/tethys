"""Nested leave-one-species-out on unlocked data for the six candidates and the baselines.

usage: v3_select.py scale      repeatability rule and frozen error scale (no model involved)
       v3_select.py run        all models, all data arms -> results/v3/selection_errors.csv
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from ancestral.v3 import data as D  # noqa: E402
from ancestral.v3.bayes import fit  # noqa: E402
from ancestral.v3.models import equipment, group_mean, simple  # noqa: E402

THRESHOLD, MIN_CALLS = 0.20, 5
ARMS = {"tapes": ("watkins",), "tapes+modern": ("watkins", "modern"), "all": ("watkins", "modern", "published")}
SETUP = R / "results/v3/setup.json"


def shared_tapes() -> dict[str, set]:
    """species -> tapes and recording days that also hold another species, over everything ever listed."""
    from v3_contours import clips
    from v3_download import RENAME

    m = R / "data/metadata"
    T = [pd.read_parquet(m / f"{t}.parquet")[["session", "species"]] for t in ("catalog", "selection", "extra", "locked")]
    c = pd.concat([*T, clips("modern")[["session", "species"]]]).dropna()
    g = c.assign(species=c.species.replace(RENAME)).groupby("session").species.unique()
    out: dict[str, set] = {}
    for tape, sp in g[g.map(len) > 1].items():
        for s in sp:
            out.setdefault(s, set()).add(tape)
    return out


def truth(w: pd.DataFrame, traits):
    """Mean over tapes per species, only where enough calls and values exist."""
    rows = {}
    for s, g in w.groupby("species"):
        if g.n.sum() >= MIN_CALLS:
            rows[s] = [g[t].mean() for t in traits]
    return pd.DataFrame.from_dict(rows, orient="index", columns=traits)


def setup():
    out = {}
    for kind in D.TRAITS:
        w = D.tapes(kind)
        icc = {t: round(D.repeatability(w[t].to_numpy(float), w.species.to_numpy()), 2) for t in D.TRAITS[kind]}
        keep = [t for t in icc if icc[t] >= THRESHOLD]
        T = truth(w, keep)
        tau = {t: float(np.sqrt(np.nanmean([g[t].var(ddof=1) for _, g in w.groupby("species") if g[t].notna().sum() >= 2]))) for t in keep}
        out[kind] = {"repeatability": icc, "traits": keep, "species": list(T.index), "scale": {t: float(T[t].std(ddof=1)) for t in keep}, "tape_sd": tau}
    SETUP.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {q: v[q] for q in ("repeatability", "traits")} | {"n": len(v["species"])} for k, v in out.items()}, indent=1))


def predict(u, w, i, rate, seed=0, full=True):
    """Every candidate and baseline for hidden species i: name -> traits x (mean, sd)."""
    out = {
        "mean": group_mean(u, w, i), "equipment": equipment(u, w, i, rate),
        "old": simple(u, w, i, False, False, False), "b": simple(u, w, i, False, True, False),
        "b_trees": simple(u, w, i, True, True, False), "b_trees_size": simple(u, w, i, True, True, True),
        "tree_equipment": simple(u, w, i, True, True, False, rate),
    }  # fmt: skip
    if full:
        t = u.Y.shape[1]
        use = [j for j in range(t) if np.isfinite(u.Y[:, j]).sum() >= 5]
        out["full"] = np.full((t, 2), np.nan)
        from ancestral.v3.models import Units

        v = Units(u.Y[:, use], u.bound[:, use], u.V[:, use], u.sp, u.src, u.rate)
        any_ = np.isfinite(v.Y).any(1) | np.isfinite(v.bound).any(1)
        out["full"][use] = fit(v.take(any_), w, i, seed=seed)
        p = np.array([out[k] for k in ("b_trees", "b_trees_size", "full")])
        out["average"] = np.column_stack([p[..., 0].mean(0), np.sqrt((p[..., 1] ** 2).mean(0) + p[..., 0].var(0))])
    return out


def job(a):
    kind, arm, sp, seed = a
    s = json.loads(SETUP.read_text())[kind]
    names, w = D.world()
    tables = D.unlocked(kind)
    hide = shared_tapes().get(sp, set())
    rows = [(t[(t.species != sp) & ~t.unit.isin(hide)], D.SOURCES[k]) for k, t in tables.items() if k in ARMS[arm]]
    u = D.pack(rows, names, s["traits"])
    own = tables["watkins"][tables["watkins"].species == sp]
    P = predict(u, w, names.index(sp), float(own.rate.median()), seed)
    T = truth(own, s["traits"]).loc[sp]
    n = own[s["traits"]].notna().sum()
    return [dict(kind=kind, arm=arm, species=sp, trait=t, tapes=int(n[t]), truth=T[t], model=m, pred=p[j, 0], sd=p[j, 1], err=abs(p[j, 0] - T[t]) / s["scale"][t], scale=s["scale"][t])
            for m, p in P.items() for j, t in enumerate(s["traits"])]  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "scale":
        setup()
    else:
        t0, S = time.time(), json.loads(SETUP.read_text())
        jobs = [(k, arm, sp, 7) for arm in ("all", "tapes", "tapes+modern") for k in S for sp in S[k]["species"]]
        with ProcessPoolExecutor(6) as ex:
            rows = [r for q in ex.map(job, jobs) for r in q]
        pd.DataFrame(rows).to_csv(R / "results/v3/selection_errors.csv", index=False, lineterminator="\n")
        print(len(jobs), "jobs", round(time.time() - t0), "s")
