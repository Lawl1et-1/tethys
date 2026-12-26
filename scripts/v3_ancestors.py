"""Refit on all data and write every ancestor estimate the app shows.

usage: v3_ancestors.py    needs results/v3/final.json, so the locked tapes have served as a test first
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from ancestral.phylogeny.tree import Phylogeny  # noqa: E402
from ancestral.v3 import data as D  # noqa: E402
from ancestral.v3.ancestor import LABELS, estimate, with_ancestor  # noqa: E402
from ancestral.v3.models import shifted, species_means  # noqa: E402
from v3_final import OCEANIC  # noqa: E402

OUT = R / "results/v3/ancestors.json"


def everything(kind):
    c = pd.concat([D.calls(p) for p in ("unlocked", "extra", "locked")], ignore_index=True)
    return [(D.units(c, kind), D.WATKINS), (D.units(D.calls("modern"), kind), D.MODERN), (D.published(kind), D.PUBLISHED)]


def job(a):
    kind, node, desc, model = a
    names, w = D.world()
    traits = json.loads((R / "results/v3/setup.json").read_text())[kind]["traits"]
    u = D.pack(everything(kind), names, traits)
    v, i = with_ancestor(w, names, desc)
    return kind, node, model, estimate(model, u, v, i).tolist()


if __name__ == "__main__":
    final = json.loads((R / "results/v3/final.json").read_text())
    setup = json.loads((R / "results/v3/setup.json").read_text())
    models = list(dict.fromkeys([final["winner"], "old", "mean"]))
    tree = Phylogeny.from_json(R / "data/phylogeny/cetacea.json")
    root = next(i for i, n in tree.nodes.items() if (n.name or "").startswith("Delphinidae"))
    nodes = [i for i, n in tree.nodes.items() if not n.is_tip and root in tree.path_to_root(i)]
    out = {"models": {m: LABELS[m] for m in models}, "winner": final["winner"], "calls": {}}
    names, _ = D.world()
    jobs = []
    for kind, s in setup.items():
        u = shifted(D.pack(everything(kind), names, s["traits"]))
        living = {}
        for j, t in enumerate(s["traits"]):
            for k, y, n in zip(*species_means(u, j)):
                living.setdefault(names[k], {"units": int((u.sp == k).sum()), "sources": sorted({int(q) for q in u.src[u.sp == k]})})[t] = float(y)
        dolphins = [q for q in living if q.split()[0] in OCEANIC]
        c = pd.concat([D.calls(p) for p in ("unlocked", "extra", "locked", "modern")])
        c = c[(c.kind == kind) & c.species.isin(dolphins)]
        # Traits the model does not estimate are taken from living oceanic dolphins.
        rest = {t: float(D.to_log(c.groupby("species")[t].mean(), t).mean()) for t in ("duration_s", "inflections") if t in c and c[t].notna().any() and not (kind == "pulsed" and t == "inflections")}
        spread = {t: float(np.std([living[q][t] for q in living if t in living[q]], ddof=1)) for t in s["traits"]}
        out["calls"][kind] = {"traits": s["traits"], "living": living, "not_estimated": rest, "spread": spread, "nodes": {}}
        for i in nodes:
            desc = [q for q in tree.descendants(i) if q in names]
            have = [ch for ch in tree.nodes[i].children if any(q in living for q in tree.descendants(ch))]
            if len(desc) >= 2 and len(have) >= 2:  # evidence on both sides of the split
                jobs += [(kind, i, desc, m) for m in models]
    with ProcessPoolExecutor(6) as ex:
        for kind, node, model, e in ex.map(job, jobs):
            out["calls"][kind]["nodes"].setdefault(node, {})[model] = e
    OUT.write_text(json.dumps(out))
    print(len(jobs), "estimates,", {k: len(v["nodes"]) for k, v in out["calls"].items()}, "ancestors")
