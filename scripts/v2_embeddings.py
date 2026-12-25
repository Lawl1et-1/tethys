"""Hidden-species test on audio embeddings, within toothed and within baleen whales.

For each hidden species, centring, PCA and Pagel's lambda are refitted on the others.
Score: cosine between the predicted and the real position, both relative to the group mean of the others.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_benchmark import OUT, ROOT, SEED, M  # noqa: E402
from v2_process import BALEEN  # noqa: E402

from ancestral.phylogeny.tree import Phylogeny  # noqa: E402

N, DIMS = 5000, 10
SEEN = {"beats": "AudioSet only", "clap": "no Watkins source listed by its authors", "ast": "ImageNet and AudioSet", "beats_bio": "trained on Watkins: not valid here"}


def score(E, C):
    n, out = len(E), []
    for i in range(n):
        o = np.delete(np.arange(n), i)
        c = E[o].mean(0)
        V = np.linalg.svd(E[o] - c, full_matrices=False)[2][:DIMS]
        Y, y = (E[o] - c) @ V.T, (E[i] - c) @ V.T
        best = (-np.inf, None)
        for lam in M.LAMBDAS:
            K = lam * C[np.ix_(o, o)] + (1 - lam + 1e-6) * np.eye(n - 1)
            Ki = np.linalg.inv(K)
            u = Ki.sum(1)
            mu = u @ Y / u.sum()
            R = Y - mu
            s2 = np.einsum("ij,ik,kj->", R, Ki, R) / (n - 2) / Y.shape[1]
            ll = -0.5 * ((n - 2) * np.log(s2) + np.linalg.slogdet(K)[1] + np.log(u.sum()))
            if ll > best[0]:
                best = (ll, mu + lam * C[i, o] @ Ki @ R)
        p = best[1]
        out.append(p @ y / max(np.linalg.norm(p) * np.linalg.norm(E[i] - c), 1e-12) if np.linalg.norm(p) > 1e-6 else 0.0)
    return float(np.mean(out))


def run(key):
    rec = pd.read_parquet(ROOT / "data/v2/recordings.parquet")
    z = np.load(ROOT / "data/embeddings" / f"{key}.npz")
    pos = {r: i for i, r in enumerate(z["record_id"])}
    rec = rec[rec.excluded.isna()]
    tree, res = Phylogeny.from_json(ROOT / "data/phylogeny/cetacea.json"), {"model": key, "training_data": SEEN[key], "dimensions": DIMS, "seed": SEED}
    for scope, inside in (("toothed", False), ("baleen", True)):
        d = rec[rec.species.isin(BALEEN) == inside]
        d = d[d.groupby("session").species.transform("nunique") == 1]
        sp = sorted(d.species.unique())
        E = np.array([np.mean([z["embedding"][[pos[r] for r in t.record_id]].mean(0) for _, t in d[d.species == s].groupby("session")], 0) for s in sp], float)
        tips = [tree.tip_of[s] for s in sp]
        C = tree.shared_matrix(tips, tips)
        C /= np.diag(C).mean()
        E = E @ np.linalg.svd(E, full_matrices=False)[2].T  # exact: species span at most this many directions
        rng, real = np.random.default_rng(SEED), score(E, C)
        n = N
        null = [score(E, C[np.ix_(o, o)]) for o in (rng.permutation(len(sp)) for _ in range(n))]
        res[scope] = {"species": len(sp), "cosine": round(real, 3), "shuffled": round(float(np.mean(null)), 3), "p": round((1 + sum(v >= real for v in null)) / (n + 1), 4), "permutations": n}
    return res


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    keys = [k for k in SEEN if (ROOT / "data/embeddings" / f"{k}.npz").exists()]
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(run, keys))
    (OUT / "embeddings.json").write_text(json.dumps(R, indent=1))
    for r in R:
        print(r["model"], "|", r["training_data"], "|", r["toothed"], r["baleen"])
