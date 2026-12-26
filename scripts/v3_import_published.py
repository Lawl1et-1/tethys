"""Bring the checked table of published values into the project. usage: v3_import_published.py <checked.csv>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from ancestral.v3.data import TRAITS, world  # noqa: E402

NAMES = {"Lagenorhynchus acutus": "Lagenorhynchus acutus", "Leucopleurus acutus": "Lagenorhynchus acutus", "Sagmatias obscurus": "Lagenorhynchus obscurus",
         "Sagmatias obliquidens": "Lagenorhynchus obliquidens", "Delphinus bairdii": "Delphinus capensis", "Physeter macrocephalus": "Physeter catodon"}  # fmt: skip
SAME_ANIMALS = {"Oswald2003": "Oswald2003to2007", "Oswald2004": "Oswald2003to2007", "Oswald2007": "Oswald2003to2007", "Peng2026": "Fu2025"}  # shared samples: one study, not three
KEEP = ["species", "kind", "trait", "mean", "sd", "n", "bandwidth_hz", "study", "year", "locality", "doi_or_url", "where_in_source", "via", "captive"]

if __name__ == "__main__":
    d = pd.read_csv(sys.argv[1])
    if "status" in d:
        print(d.status.value_counts().to_dict())
        d = d[d.status.isin(["ok", "fixed"])]
    d = d.assign(species=d.species.replace(NAMES), study=d.study.replace(SAME_ANIMALS))
    for c in ("mean", "sd", "n", "bandwidth_hz"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    known = set(world()[0])
    print("not in the dated trees, left out:", sorted(set(d.species) - known))
    small = ~(d.n >= 10)
    print("no sample size or fewer than 10:", int(small.sum()), "rows,", sorted(set(d.study[small])))
    d = d[d.species.isin(known) & ~small & d["mean"].notna() & np.array([t in TRAITS[k] for k, t in zip(d.kind, d.trait)])]
    bad = d[(d["mean"] <= 0) & (d.trait != "inflections")]
    assert bad.empty, bad
    d[KEEP].sort_values(["kind", "species", "study", "trait"]).to_csv(R / "data/reference/published_calls.csv", index=False, lineterminator="\n")
    print(len(d), "rows,", d.study.nunique(), "studies,", d.groupby("kind").species.nunique().to_dict(), "species")
