import numpy as np
import pytest

from ancestral.v3.calls import find, pulse_rate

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
