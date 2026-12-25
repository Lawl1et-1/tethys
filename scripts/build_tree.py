"""Build data/phylogeny/cetacea.json from the Steeman et al. (2009) whale tree.

usage: python scripts/build_tree.py path/to/whaletree.tre
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ancestral.phylogeny.tree import parse_newick  # noqa: E402

# Established crown clades, located as the common ancestor of two member species.
CLADES = {
    "Crown Cetacea": ("Balaena mysticetus", "Tursiops truncatus"),
    "Mysticeti (baleen whales)": ("Balaena mysticetus", "Megaptera novaeangliae"),
    "Balaenidae (right whales)": ("Balaena mysticetus", "Eubalaena australis"),
    "Odontoceti (toothed whales)": ("Physeter catodon", "Tursiops truncatus"),
    "Inioidea + Delphinoidea": ("Inia geoffrensis", "Tursiops truncatus"),
    "Delphinoidea": ("Delphinapterus leucas", "Tursiops truncatus"),
    "Monodontidae (beluga, narwhal)": ("Delphinapterus leucas", "Monodon monoceros"),
    "Delphinidae (oceanic dolphins)": ("Orcinus orca", "Tursiops truncatus"),
}


def main(source: str) -> None:
    tree = parse_newick(Path(source).read_text("utf8"))
    for name, (a, b) in CLADES.items():
        tree.nodes[tree.mrca(tree.tip_of[a], tree.tip_of[b])].name = name
    out = ROOT / "data/phylogeny/cetacea.json"
    tree.to_json(
        out,
        source="Steeman et al. 2009, Systematic Biology 58(6): 573-585",
        distributed_by="BAMM, examples/diversification/whales/whaletree.tre",
        url="https://github.com/macroevolution/bamm",
        note="Time-calibrated molecular tree of 87 living cetaceans. This file carries no node-age intervals.",
        units="millions of years before present",
    )
    print(len(tree.species), "species;", out)
    for n in tree.nodes.values():
        if n.name:
            print(f"{n.name:34s} {n.age:5.1f} Ma, {len(tree.descendants(n.id))} species")


if __name__ == "__main__":
    main(sys.argv[1])
