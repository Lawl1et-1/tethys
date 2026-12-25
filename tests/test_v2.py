"""Version 2: hum removal, call detection, and the leave-out algebra."""
import numpy as np
import pytest

from ancestral.v2 import models as M
from ancestral.v2.calls import find_calls
from ancestral.v2.clean import hum_lines, remove_hum

RNG = np.random.default_rng(0)


def _brute(C, X, y, hide, target, nz, tapes):
    """Refit without the hidden species, from first principles."""
    keep = [i for i in range(len(y)) if i not in hide]
    best = (-np.inf, 0)
    for K in M.kernels(C, tapes, nz):
        A, k, Z = K[np.ix_(keep, keep)], K[target, keep], X[keep]
        Ai = np.linalg.inv(A)
        V = np.linalg.inv(Z.T @ Ai @ Z)
        b = V @ Z.T @ Ai @ y[keep]
        r = y[keep] - Z @ b
        n, p = Z.shape
        ll = -0.5 * ((n - p) * np.log(r @ Ai @ r / (n - p)) + np.linalg.slogdet(A)[1] + np.linalg.slogdet(Z.T @ Ai @ Z)[1])
        if ll > best[0]:
            best = (ll, X[target] @ b + k @ Ai @ r)
    return best[1]


@pytest.mark.parametrize("nz", [(0.0,), (0.0, 1.0)])
def test_shortcut_equals_refit(nz):
    n = 9
    L = np.tril(RNG.random((n, n)))
    C = L @ L.T
    C = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    X, y, t = np.column_stack([np.ones(n), RNG.normal(size=n)]), RNG.normal(size=n), RNG.integers(1, 6, n).astype(float)
    f = M.Fit(M.kernels(C, t, nz), X, y)
    one, two = f.one()[0], f.two()
    for i in range(n):
        assert one[i] == pytest.approx(_brute(C, X, y, [i], i, nz, t), abs=1e-6)
        j = (i + 3) % n
        assert two[i, j] == pytest.approx(_brute(C, X, y, [i, j], j, nz, t), abs=1e-6)


def test_blend_ignores_the_hidden_species():
    truth = RNG.normal(size=(8, 2))
    parts, inner = RNG.normal(size=(3, 8, 2)), RNG.normal(size=(3, 8, 8, 2))
    w0 = M.blend(parts, inner, truth, np.ones(2))[2]
    changed = truth.copy()
    changed[3] += 100
    assert np.array_equal(w0[3], M.blend(parts, inner, changed, np.ones(2))[2][3])


def test_hum_goes_and_a_low_call_stays():
    sr = 2000
    t = np.arange(sr * 8) / sr
    call = np.where((t > 3) & (t < 4), np.sin(2 * np.pi * (70 * t - 5 * (t - 3) ** 2)), 0)  # a downsweep crossing 60 Hz
    noise = 0.02 * RNG.normal(size=len(t))
    hum = sum(0.3 / k * np.sin(2 * np.pi * 60 * k * t) for k in (1, 2, 3))
    y, lines = remove_hum((call + noise + hum).astype(np.float32), sr)
    assert len(lines) == 3 and np.allclose(sorted(lines), [60, 120, 180], atol=1.1)
    quiet, loud = (t > 5) & (t < 7), (t > 3.1) & (t < 3.9)
    assert np.std(y[quiet]) < 0.1 * np.std(hum[quiet])
    assert np.std(y[loud]) == pytest.approx(np.std(call[loud]), rel=0.15)
    assert hum_lines((call + noise).astype(np.float32), sr) == []


def _kinds(x, sr):
    return {c.kind for c in find_calls(x.astype(np.float32), sr, "toothed")[0]}


def test_call_types():
    sr = 48000
    t = np.arange(sr) / sr
    noise = 0.01 * RNG.normal(size=sr)
    fade = np.clip(np.minimum(t - 0.2, 0.7 - t) / 0.03, 0, 1)  # a sudden start would be a real click
    whistle = fade * np.where((t > 0.2) & (t < 0.7), np.sin(2 * np.pi * (8000 * t + 3000 * (t - 0.2) ** 2)), 0)
    burst = np.where((t > 0.3) & (t < 0.6), RNG.normal(size=sr), 0)
    clicks = np.zeros(sr)
    clicks[4800::9600] = 5
    assert _kinds(noise, sr) == set()
    assert _kinds(whistle + noise, sr) == {"whistle"}
    assert "pulsed" in _kinds(burst + noise, sr) and "whistle" not in _kinds(burst + noise, sr)
    assert _kinds(clicks + noise, sr) == {"click"}
    w = next(c for c in find_calls((whistle + noise).astype(np.float32), sr, "toothed")[0])
    assert w.features["low_hz"] == pytest.approx(8100, rel=0.06) and w.features["high_hz"] == pytest.approx(10850, rel=0.06)
