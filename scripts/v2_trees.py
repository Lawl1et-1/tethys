"""Shared-history matrices for a sample of dated trees. usage: v2_trees.py <Cetacea_Safe_posterior.trees> [n]

Source: Lloyd & Slater 2021 (Zenodo 4456088, CC0), tip-dated total-group trees.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALIAS = {"Physeter catodon": ["Physeter_macrocephalus", "Physeter_catodon"], "Lagenorhynchus acutus": ["Lagenorhynchus_acutus", "Leucopleurus_acutus"]}


def shared(newick: str, wanted: dict[str, int]) -> tuple[np.ndarray, float]:
    """Time from the crown of the wanted species to each pair's common ancestor."""
    n, stack, depth_of = len(set(wanted.values())), [], []
    parent, length, tips, cur = [-1], [0.0], {}, 0
    for tok in re.findall(r"[(),;]|[^(),;]+", newick):
        if tok == "(":
            parent.append(cur); length.append(0.0); stack.append(cur); cur = len(parent) - 1  # noqa: E702
        elif tok == ",":
            parent.append(stack[-1]); length.append(0.0); cur = len(parent) - 1  # noqa: E702
        elif tok == ")":
            cur = stack.pop()
        elif tok != ";":
            name, _, bl = re.sub(r"\[.*?\]", "", tok).partition(":")
            length[cur] = float(bl or 0)
            if name.strip("' ") in wanted:
                tips[wanted[name.strip("' ")]] = cur
    depth = np.zeros(len(parent))
    for i in range(1, len(parent)):
        depth[i] = depth[parent[i]] + length[i]
    paths = {}
    for k, t in tips.items():
        p = [t]
        while parent[p[-1]] >= 0:
            p.append(parent[p[-1]])
        paths[k] = p
    if len(tips) < n:
        raise KeyError(f"missing tips: {sorted(set(wanted.values()) - set(tips))}")
    C = np.zeros((n, n))
    for i in range(n):
        seen = set(paths[i])
        for j in range(n):
            C[i, j] = depth[next(x for x in paths[j] if x in seen)]
    crown = C.min()
    return C - crown, float(np.diag(C).max() - crown)


if __name__ == "__main__":
    species = sorted(json.loads((ROOT / "data/reference/southall2019.json").read_text())["species"])
    wanted = {a: i for i, s in enumerate(species) for a in ALIAS.get(s, [s.replace(" ", "_")])}
    lines = [x for x in Path(sys.argv[1]).read_text(encoding="utf8").split("\n") if x.strip()]
    pick = np.linspace(0, len(lines) - 1, int(sys.argv[2]) if len(sys.argv) > 2 else 150).round().astype(int)
    out = [shared(lines[i], wanted) for i in pick]
    C = np.array([c for c, _ in out])
    np.savez_compressed(ROOT / "data/phylogeny/lloyd_slater_sample.npz", shared=C, species=np.array(species), index=pick)
    ages = np.array([a for _, a in out])
    tipspread = max(np.ptp(np.diag(c)) for c in C)
    print("trees", len(C), "crown age Ma median", np.median(ages).round(1), "range", ages.min().round(1), ages.max().round(1), "tip spread", round(float(tipspread), 3))
