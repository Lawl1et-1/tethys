"""Interpretable acoustic features.

Everything is measured as salience: energy in excess of the recording's own
stationary background, divided by that background (spectral whitening). Without
this step mains hum, flow and ship noise below 100 Hz dominate many field tapes.
The rule is the same for every species. A high-pass filter only for dolphins
would clean the data too, but it would also leak the answer.

Bandwidth matters here: the archive spans sample rates from 600 Hz to over
160 kHz. Frequencies above a recording's usable band are marked missing (NaN),
never treated as silence. Otherwise equipment would pass for biology.
"""
from __future__ import annotations

import numpy as np

from ancestral.preprocessing.audio import spectrogram

SCALARS = {
    # name: (label, unit, log-transformed for modelling)
    "dominant_hz": ("Dominant frequency", "Hz", True),
    "low_hz": ("Lower frequency edge (5% energy)", "Hz", True),
    "high_hz": ("Upper frequency edge (95% energy)", "Hz", True),
    "centroid_hz": ("Spectral centroid", "Hz", True),
    "bandwidth_hz": ("Spectral bandwidth", "Hz", True),
    "rolloff_hz": ("Spectral rolloff (85%)", "Hz", True),
    "entropy": ("Spectral entropy", "0-1", False),
    "tonality": ("Tonality", "0-1", False),
    "modulation_hz": ("Temporal modulation rate", "Hz", True),
    "sweep_oct": ("Frequency sweep", "octaves", False),
    "call_s": ("Active call duration", "s", True),
}


def band_edges(cfg: dict) -> np.ndarray:
    return np.geomspace(cfg["band_min_hz"], cfg["band_max_hz"], cfg["n_bands"] + 1)


def band_centres(cfg: dict) -> np.ndarray:
    e = band_edges(cfg)
    return np.sqrt(e[1:] * e[:-1])


def extract(x: np.ndarray, sr: int, cfg: dict, max_hz: float | None = None) -> dict:
    """Scalar features and a log-band spectral profile (dB below its peak).

    max_hz limits the analysis to a band that every compared recorder captured.
    """
    limit = min(cfg["band_max_hz"], 0.45 * sr, max_hz or np.inf)
    # Longer windows for low-rate recordings, whose calls are low and slow.
    window = max(cfg["n_fft_seconds"], 256 / sr)
    f, t, p = spectrogram(x, sr, window)
    usable = (f >= cfg["band_min_hz"]) & (f <= limit)
    f, p = f[usable], p[usable]
    floor = np.percentile(p, 20, axis=1, keepdims=True)
    # Smooth the floor over frequency so single quiet bins are not amplified.
    k = max(3, len(f) // 64) | 1
    smooth = np.apply_along_axis(lambda v: np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, "valid"), 0, floor)
    background = np.maximum(floor, smooth) + 1e-7 * p.max()
    clean = np.maximum(p - 3 * floor, 0) / background
    energy = clean.sum(0)
    if energy.max() <= 0:
        clean, energy = p, p.sum(0)
    active = energy > 0.1 * np.percentile(energy, 98)
    spec = clean[:, active].mean(1) + 1e-20
    q = spec / spec.sum()
    cum = np.cumsum(q)

    def edge(v: float) -> float:
        return float(f[min(np.searchsorted(cum, v), len(f) - 1)])

    centroid = float((f * q).sum())
    peak_track = f[clean[:, active].argmax(0)]
    # Tonality: how concentrated energy is within each active frame.
    fr = clean[:, active] / (clean[:, active].sum(0) + 1e-20)
    ent = -(fr * np.log(fr + 1e-20)).sum(0) / np.log(len(f))
    hop = t[1] - t[0] if len(t) > 1 else window / 4
    env = np.sqrt(energy)
    mod = np.nan
    if len(env) >= 16:
        e = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env)))) ** 2
        mf = np.fft.rfftfreq(len(env), hop)
        ok = (mf >= 0.5) & (mf <= 40)
        if ok.any() and e[ok].sum() > 0:
            mod = float((mf[ok] * e[ok]).sum() / e[ok].sum())
    feats = {
        "dominant_hz": float(f[spec.argmax()]),
        "low_hz": edge(0.05),
        "high_hz": edge(0.95),
        "centroid_hz": centroid,
        "bandwidth_hz": float(np.sqrt((((f - centroid) ** 2) * q).sum())) + 1.0,
        "rolloff_hz": edge(0.85),
        "entropy": float(-(q * np.log(q)).sum() / np.log(len(f))),
        "tonality": float(1 - np.median(ent)),
        "modulation_hz": mod,
        "sweep_oct": float(np.subtract(*np.percentile(np.log2(peak_track), [90, 10]))),
        "call_s": float(active.sum() * hop),
    }
    edges = band_edges(cfg)
    profile = np.full(len(edges) - 1, np.nan)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if hi > limit * 1.001:
            break
        m = (f >= lo) & (f < hi)
        # Narrow low bands may fall between FFT bins: use the nearest bin.
        d = spec[m].mean() if m.any() else spec[np.abs(f - np.sqrt(lo * hi)).argmin()]
        profile[i] = 10 * np.log10(d)
    profile = np.maximum(profile - np.nanmax(profile), -60)
    return {"scalars": feats, "profile": profile.astype(np.float32)}


def to_model_space(name: str, v):
    return np.log2(v) if SCALARS[name][2] else v


def from_model_space(name: str, v):
    return 2.0 ** np.asarray(v, float) if SCALARS[name][2] else np.asarray(v, float)
