import numpy as np
import pytest

from ancestral.reconstruction.methods import METHODS, interval, reconstruct

SP = ["A a", "B b", "C c", "D d", "E e"]
Y = np.array([[1.0, 5], [1.2, 5], [2.0, 5], [8.0, 5], [9.0, 5]])


@pytest.mark.parametrize("method", METHODS)
def test_weights_sum_to_one_and_constants_survive(small_tree, method):
    e = reconstruct(small_tree, SP, Y, small_tree.root, method)
    assert e.weights.sum() == pytest.approx(1)
    assert e.mean[1] == pytest.approx(5)


def test_two_tip_brownian_matches_theory():
    """With branches b1, b2 the ancestor is the inverse-length weighted mean."""
    from ancestral.phylogeny.tree import parse_newick

    t = parse_newick("(((A_a:1,B_b:1):1,C_c:2):8,(D_d:5,E_e:5):5);")
    e = reconstruct(t, SP, Y, t.root, "brownian")
    # Collapse each side analytically (Felsenstein's pruning).
    ab, v_ab = 1.1, 0.5 + 1
    abc = (ab / v_ab + 2.0 / 2) / (1 / v_ab + 1 / 2)
    v_abc = 1 / (1 / v_ab + 1 / 2) + 8
    de, v_de = 8.5, 2.5 + 5
    assert e.mean[0] == pytest.approx((abc / v_abc + de / v_de) / (1 / v_abc + 1 / v_de), rel=1e-5)


def test_ancestor_near_its_descendants(small_tree):
    m = small_tree.mrca(small_tree.tip_of["A a"], small_tree.tip_of["B b"])
    e = reconstruct(small_tree, SP, Y, m, "brownian")
    assert 1 < e.mean[0] < 2.5


def test_uncertainty_grows_with_depth(small_tree):
    m = small_tree.mrca(small_tree.tip_of["A a"], small_tree.tip_of["B b"])
    assert reconstruct(small_tree, SP, Y, m, "brownian").sd[0] < reconstruct(small_tree, SP, Y, small_tree.root, "brownian").sd[0]


def test_target_cannot_be_its_own_evidence(small_tree):
    with pytest.raises(ValueError, match="evidence"):
        reconstruct(small_tree, SP, Y, small_tree.tip_of["A a"], "brownian")


def test_missing_values_are_skipped_or_stay_missing(small_tree):
    Z = Y.copy()
    Z[0, 0] = np.nan
    Z[:3, 1] = np.nan
    e = reconstruct(small_tree, SP, Z, small_tree.root, "brownian")
    assert np.isfinite(e.mean[0]) and np.isnan(e.mean[1])


def test_intervals_cover_brownian_simulations(whale_tree):
    """Simulated drift on the real tree: 80% intervals should cover ~80%."""
    rng = np.random.default_rng(1)
    sp = whale_tree.species[::3]
    tips = [whale_tree.tip_of[s] for s in sp]
    C = whale_tree.shared_matrix(tips, tips)
    X = np.linalg.cholesky(C + 1e-9 * np.eye(len(C))) @ rng.standard_normal((len(C), 400))
    hit = []
    for i in range(0, len(sp), 4):
        k = np.delete(np.arange(len(sp)), i)
        lo, hi = interval(reconstruct(whale_tree, [sp[j] for j in k], X[k], tips[i], "brownian", True), 0.8)
        hit.append((X[i] >= lo) & (X[i] <= hi))
    assert abs(np.mean(hit) - 0.8) < 0.03


def test_no_tree_signal_means_no_false_precision(whale_tree):
    """Pure species-level noise must not give a confident ancestor."""
    rng = np.random.default_rng(3)
    sp = whale_tree.species[::3]
    X = rng.standard_normal((len(sp), 60))
    m = whale_tree.mrca(whale_tree.tip_of["Orcinus orca"], whale_tree.tip_of["Tursiops truncatus"])
    e = reconstruct(whale_tree, sp, X, m, "pagel", observed_tip=True)
    assert np.median(e.sd) > 0.85


@pytest.mark.parametrize("method", ["pagel", "ou"])
def test_pooled_estimate_ignores_rotation(whale_tree, method):
    rng = np.random.default_rng(4)
    sp = whale_tree.species[::4]
    X = rng.standard_normal((len(sp), 40))
    V = np.linalg.svd(X, full_matrices=False)[2]
    a = reconstruct(whale_tree, sp, X, whale_tree.root, method, pooled=True).mean
    b = reconstruct(whale_tree, sp, X @ V.T, whale_tree.root, method, pooled=True).mean
    assert np.allclose(a, b @ V, atol=1e-8)
