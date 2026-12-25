"""Write experiments/SUMMARY.md from the stored experiment files."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ancestral.config import EXPERIMENTS  # noqa: E402

SCOPES = {"all/all": "All whales and dolphins", "toothed/all": "Toothed whales", "toothed/matched": "Toothed whales, shared band below 9 kHz", "toothed/tonal": "Toothed whales, tonal calls"}


def table(df: pd.DataFrame) -> str:
    head = ["", *df.columns]
    rows = [[str(i), *("n/a" if pd.isna(v) else f"{v:.2f}" for v in r)] for i, r in zip(df.index, df.to_numpy(float))]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def main() -> None:
    out = ["# Stored results", "Written by `scripts/summarise.py`. Feature error is in units of the spread between species: lower is better."]
    for f in sorted(EXPERIMENTS.glob("loo_*.csv")):
        model, d = f.stem[4:], pd.read_csv(f)
        d["group"] = d.scope + "/" + d.call
        out.append(f"## Embedding model: {model}")
        for title, col in (("Feature error", "mae"), ("Embedding similarity", "cosine"), ("80% interval coverage", "cover_80")):
            t = d.pivot_table(index="method", columns="group", values=col)
            out += [f"### {title}", table(t[[c for c in SCOPES if c in t]].rename(columns=SCOPES))]
        for kind, title in (("clade", "Whole group hidden"), ("ceiling", "Species predicted from half of its own tapes")):
            p = EXPERIMENTS / f"{kind}_{model}.csv"
            if p.exists():
                c = pd.read_csv(p)
                t = c.groupby("method")[["mae", "cosine"]].mean() if "method" in c else c[["mae", "cosine"]].mean().to_frame("mean").T
                out += [f"### {title}", table(t.rename(columns={"mae": "Feature error", "cosine": "Embedding similarity"}))]
        p = EXPERIMENTS / f"permutation_{model}.json"
        if p.exists():
            out.append("### Shuffled tree")
            for k, r in json.loads(p.read_text()).items():
                out.append(f"- {k} ({r['n_species']} species, {r['n_permutations']} shuffles): feature error {r['mae']:.3f} against {r['mae_null_mean']:.3f} (p = {r['mae_p']:.3f}); "
                           f"embedding similarity {r['cosine']:.3f} against {r['cosine_null_mean']:.3f} (p = {r['cosine_p']:.3f})")  # fmt: skip
    (EXPERIMENTS / "SUMMARY.md").write_text("\n\n".join(out) + "\n", encoding="utf8")
    print("wrote", EXPERIMENTS / "SUMMARY.md")


if __name__ == "__main__":
    main()
