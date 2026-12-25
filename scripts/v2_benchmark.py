"""Run every model on the frozen benchmark. Results go to results/v2/ with settings and commit."""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ancestral.v2 import bench as B  # noqa: E402
from ancestral.v2 import models as M  # noqa: E402

OUT = ROOT / "results/v2"
SEED, BOOT = 11, 10000
MODELS = {"old": "Old method (version 1)", "mean": "Group mean", "nearest": "Nearest relative", "size": "Body length only", "equipment": "Equipment only",
          "a": "a. Robust tape averages", "b": "b. Tape noise", "c": "c. Body length covariate", "d": "d. Shrinkage to group mean",
          "e": "e. Tape-level model", "f": "f. 150 dated trees", "g": "g. Blend (final)"}  # fmt: skip


def predict(g: B.Group, scale: np.ndarray) -> tuple[dict, dict, np.ndarray]:
    n, m = g.truth.shape
    pred = {k: np.full((n, m), np.nan) for k in MODELS}
    sd = {k: np.full((n, m), np.nan) for k in ("old", "g")}
    parts, inners = np.full((3, n, m), np.nan), np.full((3, n, n, m), np.nan)
    for j in np.flatnonzero(np.isfinite(scale)):
        pred["old"][:, j], sd["old"][:, j], old_in = M.gls(g, j, g.old, inner=True)
        mean_old, _, mean_in = M.plain(g, j, g.old, inner=True)
        pred["mean"][:, j], _, parts_in = M.plain(g, j, g.truth, inner=True)
        pred["size"][:, j], _, size_in = M.plain(g, j, g.truth, size=True, inner=True)
        pred["nearest"][:, j], pred["equipment"][:, j] = M.nearest(g, j, g.truth), M.equipment(g, j, g.truth)
        pred["a"][:, j] = M.gls(g, j, g.truth)[0]
        pred["b"][:, j] = M.gls(g, j, g.old, noise=M.NOISE)[0]
        pred["c"][:, j] = M.gls(g, j, g.old, size=True)[0]
        pred["d"][:, j] = M.shrink(mean_old, pred["old"][:, j], mean_in, old_in, g.truth[:, j])
        pred["e"][:, j] = M.tape_model(g, j)
        pred["f"][:, j] = M.gls(g, j, g.old, trees=g.shared)[0]
        parts[0, :, j], _, inners[0, :, :, j] = M.gls(g, j, g.truth, trees=g.shared, noise=M.NOISE, inner=True)
        parts[1, :, j], inners[1, :, :, j] = pred["mean"][:, j], parts_in
        parts[2, :, j], inners[2, :, :, j] = pred["size"][:, j], size_in
    pred["g"], sd["g"], W = M.blend(parts, inners, g.truth, scale)
    return pred, sd, W


def species_errors(groups, scale, preds) -> pd.DataFrame:
    """One row per species: error averaged over all features of all its call types."""
    rows = []
    for k, g in groups.items():
        for m, p in preds[k].items():
            e = np.abs(p - g.truth) / scale[k]
            rows += [{"species": s, "kind": k, "feature": B.F[j], "model": m, "error": e[i, j]}
                     for i, s in enumerate(g.species) for j in range(e.shape[1]) if np.isfinite(e[i, j])]  # fmt: skip
    return pd.DataFrame(rows)


def paired(E: pd.DataFrame, a: str, b: str, rng) -> tuple[float, float, float]:
    x = (E[a] - E[b]).to_numpy()
    m = x[rng.integers(0, len(x), (BOOT, len(x)))].mean(1)
    return float(x.mean()), *map(float, np.percentile(m, [2.5, 97.5]))


def meta() -> dict:
    c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    return {"time": datetime.now().isoformat(timespec="seconds"), "commit": c, "uncommitted_code": dirty, "seed": SEED,
            "lambdas": M.LAMBDAS.round(2).tolist(), "noise": M.NOISE.tolist(), "shrink": M.SHRINK.tolist(), "bootstrap": BOOT}  # fmt: skip


def main(table="measured", name="ablation", folder="v2"):
    frozen = json.loads((OUT / "benchmark.json").read_text())
    groups = B.load(table, species=None if table == "measured" else frozen["species"], folder=folder)
    if folder != "v2":  # a second benchmark, frozen on its own and never mixed with the first
        frozen = B.freeze(groups, OUT / f"benchmark_{folder}.json")
    scale = B.scales(frozen)
    if table == "measured":
        assert {k: g.species for k, g in groups.items()} == frozen["species"], "benchmark changed"
        for k, g in groups.items():
            t = np.array([[np.nan if v is None else v for v in r] for r in frozen["truth"][k]], float)
            assert np.allclose(t, g.truth, atol=1e-4, equal_nan=True), "benchmark changed"
    else:  # the noise table has its own spread
        scale = {k: np.where(np.isfinite(g.truth).sum(0) >= 5, np.nanstd(g.truth, axis=0, ddof=1), np.nan) for k, g in groups.items()}
        scale = {k: np.where(v > 1e-9, v, np.nan) for k, v in scale.items()}
    preds, sds, weights = {}, {}, {}
    for k, g in groups.items():
        preds[k], sds[k], weights[k] = predict(g, scale[k])
    long = species_errors(groups, scale, preds)
    long.to_csv(OUT / f"{name}_errors.csv", index=False)
    E = long.groupby(["species", "model"]).error.mean().unstack()
    toothed = [s for s in E.index if s not in groups["baleen_call"].species]
    rng, rows = np.random.default_rng(SEED), []
    for scope, ix in (("all", E.index), ("toothed", toothed), ("baleen", groups["baleen_call"].species)):
        for m in MODELS:
            row = {"scope": scope, "model": m, "label": MODELS[m], "n": len(ix), "mae": E.loc[ix, m].mean()}
            for ref in ("old", "mean", "equipment"):
                if m != ref:
                    row[f"vs_{ref}"], row[f"vs_{ref}_lo"], row[f"vs_{ref}_hi"] = paired(E.loc[ix], m, ref, rng)
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"{name}.csv", index=False)
    cover = {}
    from scipy.stats import t as student

    for m in ("old", "g"):
        for lv in (0.5, 0.8, 0.95):
            hit = []
            for k, g in groups.items():
                df = np.isfinite(g.truth).sum(0) - 2
                z = np.abs(preds[k][m] - g.truth) / sds[k][m] <= student.ppf(0.5 + lv / 2, np.maximum(df, 1))
                hit += list(z[np.isfinite(preds[k][m]) & np.isfinite(g.truth)])
            cover[f"{m}_{int(lv * 100)}"] = float(np.mean(hit))
    info = meta() | {"table": table, "benchmark": frozen["sha256"][:16], "coverage": cover,
                     "blend_weights_tree_mean_size": {k: w.mean(0).round(2).tolist() for k, w in weights.items()}}  # fmt: skip
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=1))
    with (OUT / "log.jsonl").open("a") as f:
        f.write(json.dumps(info | {"name": name, "mae": {r["model"]: round(r["mae"], 4) for r in rows if r["scope"] == "all"}}) + "\n")
    return T, info


if __name__ == "__main__":
    T, info = main(*sys.argv[1:])
    print(T.pivot(index="model", columns="scope", values="mae").loc[list(MODELS)].round(3).to_string())
    print(info["coverage"], info["blend_weights_tree_mean_size"])
