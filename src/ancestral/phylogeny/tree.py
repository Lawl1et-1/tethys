"""Time-calibrated phylogeny: loading, pruning, distances, covariance.

Trees are stored as a flat JSON list of nodes. Ages are in millions of years
before present (Ma), so a branch length is parent.age - child.age.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Node:
    id: str
    age: float
    parent: str | None = None
    children: list[str] = field(default_factory=list)
    species: str | None = None  # scientific name, tips only
    name: str | None = None  # clade name when one is established

    @property
    def is_tip(self) -> bool:
        return not self.children


class Phylogeny:
    def __init__(self, nodes: list[Node]):
        self.nodes = {n.id: n for n in nodes}
        roots = [n.id for n in nodes if n.parent is None]
        if len(roots) != 1:
            raise ValueError(f"expected exactly one root, found {len(roots)}")
        self.root = roots[0]
        self._mrca: dict[tuple[str, str], str] = {}
        self.tip_of = {n.species: n.id for n in nodes if n.is_tip}
        for n in nodes:
            if n.parent is not None and self.nodes[n.parent].age < n.age - 1e-6:
                raise ValueError(f"node {n.id} is older than its parent")

    # -- basic queries ------------------------------------------------------
    @property
    def species(self) -> list[str]:
        return sorted(self.tip_of)

    @property
    def internal(self) -> list[str]:
        return [i for i, n in self.nodes.items() if not n.is_tip]

    def path_to_root(self, node: str) -> list[str]:
        out = [node]
        while (p := self.nodes[out[-1]].parent) is not None:
            out.append(p)
        return out

    def mrca(self, a: str, b: str) -> str:
        if (a, b) not in self._mrca:
            seen = set(self.path_to_root(a))
            m = next(x for x in self.path_to_root(b) if x in seen)
            self._mrca[a, b] = self._mrca[b, a] = m
        return self._mrca[a, b]

    def descendants(self, node: str) -> list[str]:
        """Species below a node."""
        out, stack = [], [node]
        while stack:
            n = self.nodes[stack.pop()]
            if n.is_tip:
                out.append(n.species)
            stack.extend(n.children)
        return sorted(out)

    def distance(self, a: str, b: str) -> float:
        """Patristic distance (Myr of separate evolution)."""
        m = self.nodes[self.mrca(a, b)].age
        return 2 * m - self.nodes[a].age - self.nodes[b].age

    def shared(self, a: str, b: str) -> float:
        """Time from the root to the common ancestor of a and b."""
        return self.nodes[self.root].age - self.nodes[self.mrca(a, b)].age

    def shared_matrix(self, rows: list[str], cols: list[str]) -> np.ndarray:
        return np.array([[self.shared(a, b) for b in cols] for a in rows], float)

    def distance_matrix(self, rows: list[str], cols: list[str]) -> np.ndarray:
        return np.array([[self.distance(a, b) for b in cols] for a in rows], float)

    # -- transformation -----------------------------------------------------
    def prune(self, species: list[str]) -> "Phylogeny":
        """Keep the given tips; collapse nodes left with a single child."""
        missing = set(species) - set(self.tip_of)
        if missing:
            raise KeyError(f"species not in tree: {sorted(missing)}")
        keep = {self.tip_of[s] for s in species}
        out: list[Node] = []

        def walk(i: str) -> Node | None:
            n = self.nodes[i]
            if n.is_tip:
                return Node(**{**n.__dict__, "children": []}) if i in keep else None
            kids = [k for k in (walk(c) for c in n.children) if k]
            if len(kids) <= 1:
                return kids[0] if kids else None
            new = Node(**{**n.__dict__, "children": [k.id for k in kids]})
            for k in kids:
                k.parent = new.id
                out.append(k)
            return new

        root = walk(self.root)
        root.parent = None
        out.append(root)
        return Phylogeny(out)

    # -- storage ------------------------------------------------------------
    def to_json(self, path: Path, **meta) -> None:
        nodes = [n.__dict__ for n in sorted(self.nodes.values(), key=lambda n: -n.age)]
        Path(path).write_text(json.dumps({"meta": meta, "nodes": nodes}, indent=1), "utf8")

    @classmethod
    def from_json(cls, path: Path) -> "Phylogeny":
        return cls([Node(**n) for n in json.loads(Path(path).read_text("utf8"))["nodes"]])


_TOKEN = re.compile(r"(?P<sym>[(),;])|:(?P<len>[-+0-9.eE]+)|(?P<lab>[^\s(),:;]+)")


def parse_newick(text: str, tolerance: float = 1e-3) -> Phylogeny:
    """Parse an ultrametric newick tree; tip labels are Genus_species.

    Raises when branch lengths are negative or tips are not contemporaneous,
    because every method downstream assumes living species at age zero.
    """
    nodes: list[Node] = []
    stack: list[Node] = []
    lengths: dict[str, float] = {}
    last: Node | None = None
    for m in _TOKEN.finditer(text[text.index("(") :]):
        if m["sym"] == ";":
            break
        if m["sym"] == ",":
            last = None
        elif m["sym"] == ")":
            last = stack.pop()
        elif m["len"]:
            lengths[last.id] = float(m["len"])
        elif m["sym"] == "(" or (m["lab"] and last is None):
            tip = m["sym"] != "("
            species = " ".join(m["lab"].split("_")[:2]) if tip else None
            n = Node(id="t_" + species.replace(" ", "_") if tip else f"n{len(nodes)}", age=0.0, species=species)
            if stack:
                n.parent = stack[-1].id
                stack[-1].children.append(n.id)
            nodes.append(n)
            if tip:
                last = n
            else:
                stack.append(n)
    if any(v < 0 for v in lengths.values()):
        raise ValueError("negative branch length")
    depth: dict[str, float] = {}
    for n in nodes:  # parents always precede their children
        depth[n.id] = depth[n.parent] + lengths[n.id] if n.parent else 0.0
    tips = [depth[n.id] for n in nodes if n.is_tip]
    if max(tips) - min(tips) > tolerance:
        raise ValueError(f"tree is not ultrametric (spread {max(tips) - min(tips):.3g})")
    for n in nodes:
        n.age = 0.0 if n.is_tip else max(tips) - depth[n.id]
    return Phylogeny(nodes)
