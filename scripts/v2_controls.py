"""Permutations within groups and the noise ceiling. usage: v2_controls.py perm|ceiling [folder] [table]"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_benchmark import OUT, SEED, B, M  # noqa: E402

warnings.simplefilter("ignore")
N = 5000


def setup(folder, table):
    f = json.loads((OUT / ("benchmark.json" if folder == "v2" else f"benchmark_{folder}.json")).read_text())
    G = B.load(table, species=f["species"], folder=folder)
    if table == "measured":
        S = B.scales(f)
    else:
        S = {k: np.where((np.isfinite(g.truth).sum(0) >= 5) & (np.nanstd(g.truth, axis=0) > 1e-9), np.nanstd(g.truth, axis=0, ddof=1), np.nan) for k, g in G.items()}
    base = {}
    for k, g in G.items():
        n, m = g.truth.shape
        P, I = np.full((3, n, m), np.nan), np.full((3, n, n, m), np.nan)
        for j in np.flatnonzero(np.isfinite(S[k])):
            P[1, :, j], _, I[1, :, :, j] = M.plain(g, j, g.truth, inner=True)
            P[2, :, j], _, I[2, :, :, j] = M.plain(g, j, g.truth, size=True, inner=True)
        base[k] = (P, I)
    return G, S, base


def statistic(G, S, base, key: dict[str, float] | None):
    """MAE of the old method and of the blend, all species and toothed only.

    The blend uses the average of the 150 trees here, for real and shuffled labels alike.
    """
    err = {}
    for k, g in G.items():
        n = len(g.species)
        o = np.arange(n) if key is None else np.argsort(np.argsort([key[s] for s in g.species]))
        main, C = g.main[np.ix_(o, o)], g.shared.mean(0)[np.ix_(o, o)]
        g2 = B.Group(**{**g.__dict__, "main": main})
        P, I = (a.copy() for a in base[k])
        old = np.full(g.truth.shape, np.nan)
        for j in np.flatnonzero(np.isfinite(S[k])):
            old[:, j] = M.gls(g2, j, g.old)[0]
            P[0, :, j], _, I[0, :, :, j] = M.gls(g2, j, g.truth, trees=[C], noise=M.NOISE, inner=True)
        new = M.blend(P, I, g.truth, S[k])[0]
        for i, s in enumerate(g.species):
            err.setdefault((s, k == "baleen_call"), []).append(np.stack([np.abs(old[i] - g.truth[i]), np.abs(new[i] - g.truth[i])]) / S[k])
    sp = {q: np.nanmean(np.concatenate(v, axis=1), axis=1) for q, v in err.items()}
    a = np.array(list(sp.values()))
    t = np.array([not b for _, b in sp])
    return np.r_[a.mean(0), a[t].mean(0)]


def chunk(a):
    folder, table, seed, n = a
    ctx = setup(folder, table)
    names = sorted({s for g in ctx[0].values() for s in g.species})
    rng = np.random.default_rng([SEED, seed])
    return [statistic(*ctx, dict(zip(names, rng.random(len(names))))) for _ in range(n)]


def permutations(folder, table):
    real = statistic(*setup(folder, table), None)
    with ProcessPoolExecutor(5) as ex:
        null = np.array([r for c in ex.map(chunk, [(folder, table, s, N // 20) for s in range(20)]) for r in c])
    names = ["old_all", "final_all", "old_toothed", "final_toothed"]
    return {k: {"mae": float(real[i]), "shuffled": float(null[:, i].mean()), "p": float((1 + (null[:, i] <= real[i]).sum()) / (len(null) + 1))}
            for i, k in enumerate(names)} | {"n": len(null)}  # fmt: skip


def ceiling(folder, table, repeats=500):
    """Error left by tape sampling alone, from random halves of each species' tapes."""
    G, S, _ = setup(folder, table)
    rng, per = np.random.default_rng(SEED), {}
    for k, g in G.items():
        for i, s in enumerate(g.species):
            y = g.tape_y[g.tape_sp == i]
            if len(y) < 2:
                continue
            d = []
            for _ in range(repeats):
                o = rng.permutation(len(y))
                h = len(y) // 2
                d.append(np.abs(np.nanmean(y[o[:h]], 0) - np.nanmean(y[o[h:]], 0)) / S[k])
            per.setdefault((s, k == "baleen_call"), []).append(np.nanmean(d, 0))
    v = {q: float(np.nanmean(np.concatenate(x))) for q, x in per.items()}
    f = lambda keep: float(np.mean([x for q, x in v.items() if keep(q[1])]))  # noqa: E731
    return {"half_vs_half_all": f(lambda b: True), "half_vs_half_toothed": f(lambda b: not b), "species": len(v),
            "note": "two halves differ by twice the error of the full average, so a perfect model would still score about half of this"}  # fmt: skip


if __name__ == "__main__":
    what, folder, table = (sys.argv[1:] + ["v2", "measured"][len(sys.argv) - 2 :])[:3]
    r = permutations(folder, table) if what == "perm" else ceiling(folder, table)
    name = f"{'permutations' if what == 'perm' else 'ceiling'}{'' if folder == 'v2' else '_' + folder}{'' if table == 'measured' else '_' + table}"
    (OUT / f"{name}.json").write_text(json.dumps(r | {"seed": SEED}, indent=1))
    print(name, {k: ({a: round(b, 4) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in r.items() if k != "note"})
