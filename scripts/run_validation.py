"""Run one hidden-species experiment group and store its raw outputs.

usage: run_validation.py loo|clade|ceiling|permutation [model]
Groups are independent, so they can run side by side.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from ancestral.config import EXPERIMENTS, ROOT, load_config  # noqa: E402
from ancestral.dataset import Evidence  # noqa: E402
from ancestral.phylogeny.tree import Phylogeny  # noqa: E402
from ancestral.validation import holdout as H  # noqa: E402

CLADES = {
    "Pilot whales": ["Globicephala macrorhynchus", "Globicephala melas"],
    "Beluga + narwhal": ["Delphinapterus leucas", "Monodon monoceros"],
    "Right whales + bowhead": ["Balaena mysticetus", "Eubalaena australis", "Eubalaena glacialis"],
    "Stenella dolphins": ["Stenella attenuata", "Stenella coeruleoalba", "Stenella frontalis", "Stenella longirostris"],
    "White-sided + white-beaked": ["Lagenorhynchus acutus", "Lagenorhynchus albirostris"],
}


def main(kind: str, model: str) -> None:
    cfg, t0 = load_config(), time.time()
    tree, ev = Phylogeny.from_json(ROOT / cfg["reconstruction"]["tree"]), Evidence()
    toothed = set(tree.descendants(next(i for i, n in tree.nodes.items() if (n.name or "").startswith("Odontoceti"))))
    present = set(ev.traits(model).species)
    EXPERIMENTS.mkdir(exist_ok=True)
    out = EXPERIMENTS / f"{kind}_{model}"
    if kind == "loo":
        parts = []
        for scope, only in (("all", None), ("toothed", toothed)):
            for call in ("all", "tonal"):
                if scope == "all" and call == "tonal":
                    continue
                parts.append(H.leave_one_out(ev, tree, model, call, only=only).assign(scope=scope))
        # Equipment control: same test, features limited to the shared band.
        parts.append(H.leave_one_out(Evidence(matched=True), tree, model, "all", only=toothed).assign(scope="toothed", call="matched"))
        df = pd.concat(parts)
        df.to_csv(f"{out}.csv", index=False, float_format="%.5g")
        cols = ["mae", "profile_rmse_db", "cosine", "rank", "cover_80"]
        print(df.groupby(["scope", "call", "method"])[cols].mean().round(3).to_string())
    elif kind == "clade":
        clades = {k: [s for s in v if s in present] for k, v in CLADES.items()}
        df = H.clade_holdout(ev, tree, model, {k: v for k, v in clades.items() if v})
        df.to_csv(f"{out}.csv", index=False, float_format="%.5g")
        print(df.groupby("method")[["mae", "profile_rmse_db", "cosine"]].mean().round(3).to_string())
    elif kind == "ceiling":
        df = H.self_consistency(ev, model)
        df.to_csv(f"{out}.csv", index=False, float_format="%.5g")
        print(df.describe().round(3).to_string())
    elif kind == "permutation":
        n = cfg["validation"]["permutations"]
        res = {s: H.permutation_test(ev, tree, model, n=n, seed=cfg["validation"]["seed"], only=o) for s, o in (("all", None), ("toothed", toothed))}
        Path(f"{out}.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float))
    print(f"{kind} {model}: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "clap")
