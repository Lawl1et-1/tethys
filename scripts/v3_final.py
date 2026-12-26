"""The final test on the locked tapes. It can run only once.

usage: v3_final.py            the real test
       v3_final.py rehearse   the same code on unlocked calls with shuffled species names
"""
import hashlib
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
from ancestral.v3.score import coverage, paired, per_species  # noqa: E402
from v3_select import SETUP, predict, shared_tapes, truth  # noqa: E402

OUT, STARTED = R / "results/v3/final.json", R / "results/v3/final_started.txt"
OCEANIC = {"Delphinus", "Feresa", "Globicephala", "Grampus", "Lagenodelphis", "Lagenorhynchus", "Lissodelphis", "Orcaella", "Orcinus", "Peponocephala", "Pseudorca", "Sotalia", "Sousa", "Stenella", "Steno", "Tursiops", "Cephalorhynchus"}  # fmt: skip
PERM, REHEARSE = 5000, "rehearse" in sys.argv
if REHEARSE:
    OUT, STARTED, PERM = Path("D:/cache/tmp/av/rehearse.json"), Path("D:/cache/tmp/av/rehearse_started.txt"), 60


def training(kind, sp, noise=False):
    """Units that say nothing about species sp."""
    hide = shared_tapes().get(sp, set())
    return [(t[(t.species != sp) & ~t.unit.isin(hide)], D.SOURCES[k]) for k, t in D.unlocked(kind, noise).items()]


def job(a):
    kind, sp, noise, T, rate, n = a
    s = json.loads(SETUP.read_text())[kind]
    names, w = D.world()
    u = D.pack(training(kind, sp, noise), names, s["traits"])
    P = predict(u, w, names.index(sp), rate, 7, full=True)
    return [dict(kind=kind, species=sp, trait=t, tapes=n[t], truth=T[t], model=m, pred=p[j, 0], sd=p[j, 1], err=abs(p[j, 0] - T[t]) / s["scale"][t], scale=s["scale"][t])
            for m, p in P.items() for j, t in enumerate(s["traits"])]  # fmt: skip


def permuted(a):
    """MAE of the tree model after shuffling which tree tip each species sits on, within groups."""
    seeds, jobs, model = a
    from ancestral.v3.models import World, simple

    names, w = D.world()
    group = np.array([n.split()[0] in OCEANIC for n in names])
    setup = json.loads(SETUP.read_text())
    U = {(k, sp): D.pack(training(k, sp), names, setup[k]["traits"]) for k, sp, *_ in jobs}
    out = []
    for q in seeds:
        rng = np.random.default_rng(q)
        o = np.arange(len(names))
        if q:  # seed 0 is the real tree
            for g in (True, False):
                o[group == g] = rng.permutation(o[group == g])
        v = World(w.main[np.ix_(o, o)], w.trees[:, o][:, :, o], w.size)
        E: dict = {}
        for k, sp, _, T, *_ in jobs:
            p = simple(U[k, sp], v, names.index(sp), model != "old" and model != "b", model != "old", model == "b_trees_size")
            for j, t in enumerate(setup[k]["traits"]):
                if np.isfinite(T[t]):
                    E.setdefault(sp, []).append(abs(p[j, 0] - T[t]) / setup[k]["scale"][t])
        out.append((q, float(np.mean([np.mean(x) for x in E.values()]))))
    return out


def locked_jobs(noise=False):
    jobs = []
    setup = json.loads(SETUP.read_text())
    if REHEARSE:
        c = D.calls("unlocked")
        tapes = c.drop_duplicates("session")[["session", "species"]]
        name = dict(zip(tapes.session, np.random.default_rng(3).permutation(tapes.species)))
        c = c.assign(species=c.session.map(name))
        c = c[c.species.isin(["Orcinus orca", "Stenella attenuata", "Tursiops truncatus"])]
    else:
        c = D.calls("locked")
    for kind, s in setup.items():
        L = D.units(c, kind, noise)
        T = truth(L, s["traits"])
        for sp in T.index:
            own = L[L.species == sp]
            jobs.append((kind, sp, noise, T.loc[sp].to_dict(), float(own.rate.median()), own[s["traits"]].notna().sum().to_dict()))
    return jobs


if __name__ == "__main__":
    if not REHEARSE and (OUT.exists() or STARTED.exists()):
        sys.exit("The final test has already been run.")
    want = (R / "results/v3/locked_features.sha256").read_text().strip()
    assert hashlib.sha256((R / "data/locked/calls.parquet").read_bytes()).hexdigest() == want, "locked features changed"
    win = ([*sys.argv, "full"][2]) if REHEARSE else json.loads(D.WINNER.read_text())["winner"]
    jobs = locked_jobs()
    STARTED.write_text(time.strftime("%Y-%m-%d %H:%M"))
    with ProcessPoolExecutor(6) as ex:
        E = pd.DataFrame([r for q in ex.map(job, jobs) for r in q])
        E.to_csv(OUT.with_name("final_errors.csv"), index=False, lineterminator="\n")
        N = pd.DataFrame([r for q in ex.map(job, locked_jobs(noise=True)) for r in q])
        stand = win if win not in ("full", "average") else "b_trees"
        perm = dict(r for q in ex.map(permuted, [(range(a, min(a + 420, PERM + 1)), jobs, stand) for a in range(0, PERM + 1, 420)]) for r in q)
    M = per_species(E)
    setup = json.loads(SETUP.read_text())
    e = E[(E.model == "old") & E.err.notna()]
    ceil = np.array([np.sqrt(2 / np.pi) * setup[k]["tape_sd"][t] / np.sqrt(n) / setup[k]["scale"][t] for k, t, n in zip(e.kind, e.trait, e.tapes)])
    ceiling = float(pd.Series(ceil).groupby(e.species.to_numpy()).mean().mean())
    null = np.array([v for k, v in perm.items() if k])
    NM = per_species(N)
    r = paired(M[win], M.old)
    out = {
        "winner": win, "species": list(M.index), "mae": M.mean().to_dict(), "winner_minus_old": r, "gain_percent": float(100 * (1 - M[win].mean() / M.old.mean())),
        "goal_met": bool(M[win].mean() <= 0.9 * M.old.mean() and r["t95"][1] < 0), "used_in_app": win if win != "old" and r["t95"][1] < 0 else "old",
        "ceiling": ceiling, "share_of_reachable_gain": {m: float((M["mean"].mean() - M[m].mean()) / (M["mean"].mean() - ceiling)) for m in ("old", win)},
        "winner_minus_mean": paired(M[win], M["mean"]), "old_minus_mean": paired(M.old, M["mean"]), "tree_minus_equipment": paired(M.b_trees, M.equipment), "both_minus_equipment": paired(M.tree_equipment, M.equipment),
        "by_kind": {k: per_species(g).mean().to_dict() | {"species": int(g.species.nunique())} for k, g in E.groupby("kind")},
        "permutation": {"model": stand, "real": perm[0], "shuffled_mean": float(null.mean()), "p": float((1 + (null <= perm[0]).sum()) / (1 + len(null))), "n": len(null)},
        "noise_only": {m: float(NM[m].mean()) for m in ("mean", "old", win)} | {"winner_minus_mean": paired(NM[win], NM["mean"]), "species": len(NM)},
        "coverage": {m: coverage(E, m, setup) for m in sorted({"old", win})}, "by_species": M.round(3).to_dict(orient="index"),
    }  # fmt: skip
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_species", "coverage")}, indent=1)[:3500])
