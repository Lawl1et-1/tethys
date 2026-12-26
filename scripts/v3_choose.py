"""Apply the written rule to the nested errors and name one winner."""
import json
from pathlib import Path
import sys

import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from ancestral.v3.score import CANDIDATES, choose, coverage, paired, per_species  # noqa: E402

S = json.loads((R / "results/v3/setup.json").read_text())
E = pd.read_csv(R / "results/v3/selection_errors.csv")

M = per_species(E[E["arm"] == "all"]).dropna(subset=CANDIDATES)
best, win = choose(M)
out = {
    "winner": win, "lowest_error": best, "species": len(M),
    "mae": M.mean().round(4).to_dict(),
    "against_old": {c: paired(M[c], M.old) for c in M if c != "old"},
    "against_best": {c: paired(M[c], M[best]) for c in CANDIDATES if c != best},
    "by_kind": {k: per_species(g).mean().round(4).to_dict() for k, g in E[E["arm"] == "all"].groupby("kind")},
    "ablation": {a: {c: round(float(per_species(g).loc[M.index, c].mean()), 4) for c in ["mean", "old", win]} for a, g in E.groupby("arm")},
    "coverage": {c: coverage(E[E["arm"] == "all"], c, S) for c in sorted({"old", win})},
}  # fmt: skip
(R / "results/v3/selection.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("winner", "lowest_error", "species", "mae", "ablation")}))
print({c: (round(r["diff"], 3), [round(x, 3) for x in r["t95"]]) for c, r in out["against_old"].items()})
