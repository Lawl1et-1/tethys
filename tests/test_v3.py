import sys
from pathlib import Path

import numpy as np
import pytest

from ancestral.v3.calls import find, pulse_rate

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(1)


def tone(sr, f, amp=0.5):
    n = len(f)
    fade = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
    return amp * np.sin(2 * np.pi * np.cumsum(f) / sr) * fade


@pytest.mark.parametrize("sr", [40000, 96000])
def test_whole_whistle_is_measured(sr):
    x = 0.05 * RNG.standard_normal(3 * sr)
    t = np.arange(int(1.2 * sr)) / sr
    f = 9000 + 3000 * np.sin(2 * np.pi * 1.25 * t)  # starts at 9 kHz, one and a half cycles, three turns
    x[sr : sr + len(t)] += tone(sr, f)
    w = [c for c in find(x, sr) if c["kind"] == "whistle"]
    assert len(w) == 1
    c = w[0]
    assert abs(c["min_hz"] - 6000) < 250 and abs(c["max_hz"] - 12000) < 250 and abs(c["start_hz"] - 9000) < 500
    assert abs(c["duration_s"] - 1.2) < 0.06 and c["inflections"] == 3 and not c["cut_max"]


def test_whistle_running_out_of_the_band_is_marked():
    sr = 20000
    x = 0.05 * RNG.standard_normal(2 * sr)
    f = np.linspace(6000, 14000, int(0.8 * sr))
    y = tone(sr, f)
    y[f > 9900] = 0
    x[sr // 2 : sr // 2 + len(y)] += y
    w = [c for c in find(x, sr) if c["kind"] == "whistle"]
    assert w and w[0]["cut_max"] and w[0]["cut_end"] and not w[0]["cut_start"]


def test_noise_clicks_and_steady_tones_are_not_whistles():
    sr = 48000
    x = 0.05 * RNG.standard_normal(4 * sr)
    assert not find(x, sr)
    clicks = x.copy()
    for s in np.arange(0.2, 3.8, 0.11):
        clicks[int(s * sr) : int(s * sr) + 60] += 3 * RNG.standard_normal(60)
    assert not [c for c in find(clicks, sr) if c["kind"] == "whistle"]
    assert not [c for c in find(x + 0.3 * np.sin(2 * np.pi * 5000 * np.arange(len(x)) / sr), sr) if c["kind"] == "whistle"]


@pytest.mark.parametrize("rate", [40, 150, 600, 1200])
def test_pulse_rate(rate):
    sr = 48000
    x = np.zeros(int(0.5 * sr))
    k = np.arange(20)
    pulse = np.sin(2 * np.pi * 8000 * k / sr) * np.hanning(20)
    for s in np.arange(0, 0.49, 1 / rate):
        x[int(s * sr) : int(s * sr) + 20] += pulse
    got, r = pulse_rate(x + 0.02 * RNG.standard_normal(len(x)), sr)
    assert abs(got / rate - 1) < 0.05 and r > 0.5


def test_shared_tapes_cover_renamed_species_and_modern_days():
    sys.path.insert(0, str(ROOT / "scripts"))
    from v3_select import shared_tapes

    if not (ROOT / "data/metadata/locked.parquet").exists():
        pytest.skip("archive not downloaded")
    h = shared_tapes()
    assert "58021" in h["Delphinus capensis"]
    assert "azores-2026-07-16" in h["Grampus griseus"] & h["Tursiops truncatus"]


def test_cut_values_are_pushed_above_their_limit():
    from ancestral.v3.bayes import fit
    from ancestral.v3.models import Units, World

    rng = np.random.default_rng(0)
    S = 12
    C = np.repeat((0.5 * np.ones((S, S)) + 0.5 * np.eye(S))[None], 2, 0)
    sp = np.repeat(np.arange(S), 3)
    true = rng.standard_normal(S)
    true[0] = 2.0
    Y = (true[sp] + rng.normal(0, 0.2, len(sp)))[:, None]
    bound = np.full_like(Y, np.nan)
    bound[sp == 0] = 0.0  # known only to lie above 0
    Y[sp == 0] = np.nan
    u = Units(Y, bound, np.full_like(Y, 0.01), sp, np.zeros(len(sp), int), np.full(len(sp), 16.0))
    _, post, _ = fit(u, World(C[0], C, np.zeros(S) + rng.normal(0, 0.1, S)), None, 300, 100, 0, keep=True)
    x = post["species"][:, 0, 0]
    assert x.mean() > 0.2 and x.std() > 0.15  # above the limit, and honest about not knowing how far


def test_the_locked_tapes_need_a_committed_winner(tmp_path, monkeypatch):
    from ancestral.v3 import data

    monkeypatch.setattr(data, "WINNER", tmp_path / "winner.json")
    with pytest.raises(PermissionError):
        data.calls("locked")


def test_an_ancestor_sits_at_its_own_depth():
    from ancestral.v3.ancestor import with_ancestor
    from ancestral.v3.models import World

    C = np.array([[10.0, 6, 2], [6, 10, 2], [2, 2, 10]])  # a and b split at 6, c at 2
    w, i = with_ancestor(World(C, C[None], np.zeros(3)), ["a", "b", "c"], ["a", "b"])
    assert w.main[i].tolist() == [6, 6, 2, 6] and np.array_equal(w.trees[0], w.main)


def test_simple_models_know_more_about_an_ancestor_close_to_its_descendants():
    from ancestral.v3.ancestor import estimate, with_ancestor
    from ancestral.v3.models import Units, World

    rng, S = np.random.default_rng(0), 16
    C = np.full((S, S), 0.0)
    for a in range(0, S, 4):
        C[a : a + 4, a : a + 4] = 9.0
    np.fill_diagonal(C, 10.0)
    y = np.linalg.cholesky(C) @ rng.standard_normal(S)
    w, i = with_ancestor(World(C, C[None], np.zeros(S)), [str(k) for k in range(S)], ["0", "1", "2", "3"])
    u = Units(y[:, None], np.full((S, 1), np.nan), np.zeros((S, 1)), np.arange(S), np.zeros(S, int), np.zeros(S))
    m, sd = estimate("old", u, w, i)[0]
    assert abs(m - y[:4].mean()) < 1.0 and sd < y.std()
