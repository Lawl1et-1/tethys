"""Shared-history matrices for every living toothed whale. usage: v3_trees.py <Cetacea_Safe_posterior.trees>"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from ancestral.phylogeny.tree import Phylogeny  # noqa: E402
from v2_trees import shared  # noqa: E402

BALEEN = ("Balaen", "Capere", "Eschr", "Eubal", "Megap")
OTHER_NAME = {"Cephalorhynchus commersonii": "Cephalorhynchus_commersoni", "Kogia simus": "Kogia_sima", "Lagenorhynchus acutus": "Leucopleurus_acutus",
              "Lagenorhynchus australis": "Sagmatias_australis", "Lagenorhynchus cruciger": "Sagmatias_cruciger", "Lagenorhynchus obliquidens": "Sagmatias_obliquidens",
              "Lagenorhynchus obscurus": "Sagmatias_obscurus", "Physeter catodon": "Physeter_macrocephalus", "Pontoporia blainvillei": "Pontoporia_blainvillii"}  # fmt: skip
ABSENT = ("Delphinus tropicalis", "Platanista minor")

if __name__ == "__main__":
    tree = Phylogeny.from_json(R / "data/phylogeny/cetacea.json")
    names = [s for s in sorted(tree.tip_of) if not s.startswith(BALEEN) and s not in ABSENT]
    wanted = {OTHER_NAME.get(s, s.replace(" ", "_")): i for i, s in enumerate(names)}
    lines = [x for x in Path(sys.argv[1]).read_text(encoding="utf8").split("\n") if x.strip()]
    pick = np.linspace(0, len(lines) - 1, 150).round().astype(int)
    C, age = zip(*(shared(lines[i], wanted) for i in pick))
    np.savez_compressed(R / "data/phylogeny/lloyd_slater_toothed.npz", shared=np.array(C, np.float32), species=np.array(names), index=pick)
    print(len(names), "species,", len(C), "trees, crown age", np.median(age).round(1))
