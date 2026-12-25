import numpy as np
import pytest
import soundfile as sf

from ancestral.acoustic_features.features import SCALARS, extract, from_model_space, to_model_space
from ancestral.config import load_config
from ancestral.preprocessing.audio import assess, load, mel_spectrogram, resample, segment

CFG = load_config()["features"]


def test_load_downmixes_and_removes_dc(tmp_path, tone):
    x = tone()
    sf.write(tmp_path / "a.wav", np.stack([x + 0.2, x + 0.2], 1), 16000)
    y, sr = load(tmp_path / "a.wav")
    assert y.ndim == 1 and sr == 16000 and abs(y.mean()) < 1e-6


def test_quality_flags(tone):
    assert assess(tone(), 16000).ok
    assert assess(np.zeros(16000, np.float32), 16000).reason == "silent"
    assert assess(np.zeros(10, np.float32), 16000).reason == "too short"
    assert assess(np.sign(tone(noise=0.1)).astype(np.float32), 16000).reason == "heavily clipped"


@pytest.mark.parametrize("sr", [8000, 48000, 81920])
def test_resample_keeps_length_and_pitch(sr, tone):
    y = resample(tone(1000, sr), sr, 16000)
    assert abs(len(y) - 16000) <= 2
    assert abs(np.fft.rfftfreq(len(y), 1 / 16000)[np.abs(np.fft.rfft(y)).argmax()] - 1000) < 5


def test_segment_picks_the_loud_part():
    x = np.zeros(1000, np.float32)
    x[700:800] = 1
    assert segment(x, 100, 1.0).sum() == 100


@pytest.mark.parametrize("freq", [300, 1000, 5000])
def test_dominant_frequency(freq, tone):
    s = extract(tone(freq), 16000, CFG)["scalars"]
    assert set(s) == set(SCALARS)
    assert abs(s["dominant_hz"] - freq) < 20
    assert s["tonality"] > 0.5


def test_unrecordable_bands_are_missing_not_silent(tone):
    p = extract(tone(300, 2000), 2000, CFG)["profile"]
    assert np.isnan(p[-1]) and np.isfinite(p[20])
    assert np.nanmax(p) == 0


def test_same_sound_at_two_rates_gives_the_same_features(tone):
    a = extract(tone(2000, 16000), 16000, CFG)["scalars"]
    b = extract(tone(2000, 48000), 48000, CFG)["scalars"]
    assert abs(a["dominant_hz"] - b["dominant_hz"]) < 30


def test_model_space_roundtrip():
    for k in SCALARS:
        assert np.isclose(from_model_space(k, to_model_space(k, 0.37)), 0.37)


def test_mel_shape(tone):
    assert mel_spectrogram(tone(), 16000).shape[0] == 96
