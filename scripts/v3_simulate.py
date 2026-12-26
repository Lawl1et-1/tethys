"""Does the full model recover known values? Simulated data shaped like the real ones."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from ancestral.v3.bayes import fit  # noqa: E402
from ancestral.v3.models import MODERN, PUBLISHED, Units, World, group_mean, simple  # noqa: E402


def world(S=28):
    z = np.load(R / "data/phylogeny/lloyd_slater_sample.npz")
    toothed = [i for i, s in enumerate(z["species"]) if s.split()[0] not in ("Balaena", "Balaenoptera", "Eschrichtius", "Eubalaena", "Megaptera")]
    C = z["shared"][:, toothed][:, :, toothed]
    C = C - C.min((1, 2), keepdims=True)
    return World(C.mean(0), C, np.random.default_rng(0).normal(1.3, 0.5, len(toothed)))


def one(seed):
    rng, w, T = np.random.default_rng(seed), world(), 5
    S = len(w.size)
    C = w.trees[rng.integers(len(w.trees))]
    C = C / np.diag(C).mean()
    lam = rng.uniform(0, 1, T)
    r = 0.4 * np.ones((T, T)) + 0.6 * np.eye(T)
    L = np.linalg.cholesky(r)
    part = lambda K, v: np.linalg.cholesky(K + 1e-9 * np.eye(S)) @ rng.standard_normal((S, T)) @ L.T * np.sqrt(v)  # noqa: E731
    slope = rng.normal(0, 0.15, T)
    true = part(C, lam) + part(np.eye(S), 1 - lam) + np.outer((w.size - w.size.mean()) / w.size.std(), slope)
    n = rng.integers(1, 7, S)
    sp = np.repeat(np.arange(S), n)
    src = rng.choice([0, PUBLISHED, MODERN], len(sp), p=[0.6, 0.3, 0.1])
    z = rng.standard_normal(len(sp)) * (src != PUBLISHED)  # equipment, unknown for papers
    tape = rng.standard_normal((len(sp), T)) @ L.T * 0.8
    Y = true[sp] + tape + np.outer(src == PUBLISHED, rng.normal(0, 0.4, T)) + np.outer(src == MODERN, rng.normal(0, 0.3, T))
    V = rng.choice([0.005, 0.02, 0.1], Y.shape)
    Y += np.outer(z, rng.normal(0, 0.15, T)) + rng.standard_normal(Y.shape) * np.sqrt(V)
    # Narrow recorders: for one tape in five, high values of two traits are only known to exceed a limit.
    top = np.where(rng.random(len(sp)) < 0.2, rng.uniform(-3, 0.5, len(sp)), np.inf)[:, None] * np.ones(T)
    top[:, 2:] = np.inf
    bound = np.where(Y > top, top, np.nan)
    Y[Y > top] = np.nan
    Y[rng.random(Y.shape) < 0.1] = np.nan
    u = Units(Y, bound, V, sp, src, np.where(src == PUBLISHED, np.nan, 16 + z))
    hide = rng.choice(S, 4, replace=False)
    rows = []
    for i in hide:
        t = u.take(sp != i)
        full = fit(t, w, i, 600, 200, seed)
        rows.append([np.c_[true[i], m] for m in (full, simple(t, w, i, False, False, False), simple(t, w, i, True, True, False), group_mean(t, w, i))])
    _, post, _ = fit(u, w, None, 600, 200, seed, keep=True)
    cut = np.zeros((S, T), bool)
    np.logical_or.at(cut, sp, np.isfinite(bound))
    return np.array(rows), lam, post["balance"].mean(0), np.percentile(post["balance"], [10, 90], 0), true, np.percentile(post["species"], [10, 90], 0), cut


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        out = list(ex.map(one, range(int(sys.argv[1]) if len(sys.argv) > 1 else 30)))
    A = np.concatenate([o[0] for o in out])  # hidden species, model, trait, (true, mean, sd)
    err = np.abs(A[..., 0] - A[..., 1])
    lam, est = np.array([o[1] for o in out]), np.array([o[2] for o in out])
    band, truth, q = np.array([o[3] for o in out]), [o[4] for o in out], [o[5] for o in out]
    res = {
        "replicates": len(out), "hidden_mae": dict(zip(("full", "old", "b_trees", "mean"), err.mean((0, 2)).round(4).tolist())),
        "full_coverage_50_80_95": [round(float((err[:, 0] <= z * A[:, 0, :, 2]).mean()), 3) for z in (0.6745, 1.2816, 1.96)],
        "old_coverage_50_80_95": [round(float((err[:, 1] <= z * A[:, 1, :, 2]).mean()), 3) for z in (0.6745, 1.2816, 1.96)],
        "balance_correlation": round(float(np.corrcoef(lam.ravel(), est.ravel())[0, 1]), 3),
        "balance_80_coverage": round(float(((lam >= band[:, 0]) & (lam <= band[:, 1])).mean()), 3),
        "species_80_coverage": round(float(np.mean([((t >= b[0]) & (t <= b[1])).mean() for t, b in zip(truth, q)])), 3),
        "species_with_limits_80_coverage": round(float(np.concatenate([((t >= b[0]) & (t <= b[1]))[o[6]] for t, b, o in zip(truth, q, out)]).mean()), 3),
        "species_with_limits": int(sum(o[6].sum() for o in out)),
    }  # fmt: skip
    (R / "results/v3/simulation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
