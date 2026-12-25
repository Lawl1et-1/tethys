import pytest

from ancestral.phylogeny.tree import Phylogeny, parse_newick


def test_distances(small_tree):
    t = small_tree.tip_of
    assert small_tree.distance(t["A a"], t["B b"]) == pytest.approx(2)
    assert small_tree.distance(t["A a"], t["D d"]) == pytest.approx(20)
    assert small_tree.shared(t["A a"], t["B b"]) == pytest.approx(9)


def test_prune_collapses_and_preserves_distance(small_tree):
    p = small_tree.prune(["A a", "D d"])
    assert len(p.nodes) == 3
    assert p.distance(p.tip_of["A a"], p.tip_of["D d"]) == pytest.approx(20)


def test_json_roundtrip(small_tree, tmp_path):
    small_tree.to_json(tmp_path / "t.json", source="test")
    assert Phylogeny.from_json(tmp_path / "t.json").species == small_tree.species


def test_rejects_non_ultrametric():
    with pytest.raises(ValueError, match="ultrametric"):
        parse_newick("(A_a:1,B_b:2);")


def test_whale_tree_is_biologically_sane(whale_tree):
    t = whale_tree
    assert len(t.species) == 87
    m = t.nodes[t.mrca(t.tip_of["Balaena mysticetus"], t.tip_of["Megaptera novaeangliae"])]
    assert m.name.startswith("Mysticeti") and "Lissodelphis borealis" not in t.descendants(m.id)
    assert 30 < t.nodes[t.root].age < 42
