"""Version 3 generator: learns the shape of single calls, not pictures of recordings.

A whistle is a frequency track with a loudness track. A pulsed call is a pulse
rate track with a loudness track in each of 24 bands. Both are stored on a fixed
number of steps, and the duration is a trait like any other. A small diffusion
model draws tracks for given traits, and the sound is then built directly:
an oscillator for whistles, filtered pulses for pulsed calls.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft
from torch import nn
from torch.nn import functional as F

from ancestral.v3.calls import PULSED, WHISTLE

SR, STEPS, BANDS = 48000, 64, 24
EDGES = np.geomspace(300, 20000, BANDS + 1)
MID = np.sqrt(EDGES[1:] * EDGES[:-1])
COND = {"whistle": list(WHISTLE), "pulsed": [*PULSED, "duration_s"]}
CHANNELS = {"whistle": 2, "pulsed": BANDS + 1}


def _squeeze(v, n=STEPS):
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(v)), v)


def whistle_tracks(contour: dict) -> np.ndarray:
    """[log2 frequency, loudness in dB below the peak / 10]"""
    level = uniform_filter1d(contour["level"].astype(float), 7, mode="nearest")
    f = uniform_filter1d(contour["f"], 3, mode="nearest")
    return np.stack([np.log2(_squeeze(f)), np.clip(_squeeze(level) - level.max(), -25, 0) / 10]).astype(np.float32)


def pulsed_tracks(x: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """[loudness of each band / 10, log2 pulse rate]"""
    from ancestral.v3.calls import pulse_rate

    f, t, z = stft(x, sr, nperseg=int(0.01 * sr), noverlap=int(0.0075 * sr), boundary=None)
    P = np.abs(z) ** 2
    B = np.stack([P[(f >= a) & (f < b)].mean(0) if ((f >= a) & (f < b)).any() else np.full(P.shape[1], np.nan) for a, b in zip(EDGES, EDGES[1:])])
    B = np.where(np.isfinite(B), B, np.nanmin(B))
    L = 10 * np.log10(uniform_filter1d(B, 3, axis=1, mode="nearest") + 1e-20)
    L = np.clip(L - L.max(), -40, 0) / 10
    n = max(int(0.05 * sr), int(5 * sr / rate))
    r = []
    for c in np.linspace(n / 2, max(len(x) - n / 2, n / 2), 9):
        v, q = pulse_rate(x[max(0, int(c - n / 2)) : int(c + n / 2)], sr)
        r.append(v if q >= 0.25 and abs(np.log2(v / rate)) < 0.6 else np.nan)
    r = np.array(r)
    ok = np.isfinite(r)
    r = np.interp(np.arange(9), np.flatnonzero(ok), r[ok]) if ok.sum() >= 3 else np.full(9, rate)
    return np.concatenate([np.stack([_squeeze(b) for b in L]), np.log2(_squeeze(r))[None]]).astype(np.float32)


def play_whistle(T: np.ndarray, seconds: float) -> np.ndarray:
    n = max(int(seconds * SR), 256)
    f, a = 2.0 ** _squeeze(T[0], n), 10 ** (_squeeze(np.minimum(T[1], 0), n) / 2)
    fade = np.minimum(1, np.minimum(np.arange(n), n - 1 - np.arange(n)) / (0.012 * SR))
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * a * fade).astype(np.float32)


def play_pulsed(T: np.ndarray, seconds: float, seed: int = 0) -> np.ndarray:
    n = max(int(seconds * SR), 1024)
    rate = 2.0 ** _squeeze(T[-1], n)
    k = np.floor(np.cumsum(rate) / SR)
    x = np.zeros(n)
    x[np.flatnonzero(np.diff(k, prepend=0) > 0)] = 1.0
    f, _, z = stft(x, SR, nperseg=512, noverlap=384)
    L = np.stack([_squeeze(b, z.shape[1]) for b in np.minimum(T[:-1], 0)])
    G = np.stack([np.interp(np.log(np.maximum(f, 1)), np.log(MID), c, left=-6, right=-6) for c in L.T], 1)
    from scipy.signal import istft

    y = istft(z * 10 ** (G / 2), SR, nperseg=512, noverlap=384)[1][:n]
    y = np.pad(y, (0, n - len(y)))
    fade = np.minimum(1, np.minimum(np.arange(n), n - 1 - np.arange(n)) / (0.008 * SR))
    return (y * fade / (np.abs(y).max() + 1e-9)).astype(np.float32)


class Block(nn.Module):
    def __init__(self, c, e, d):
        super().__init__()
        self.n, self.a, self.b = nn.GroupNorm(8, c), nn.Conv1d(c, c, 5, padding=2 * d, dilation=d), nn.Conv1d(c, c, 1)
        self.film = nn.Linear(e, 2 * c)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b.bias)

    def forward(self, x, e):
        s, m = self.film(e)[..., None].chunk(2, 1)
        return x + self.b(F.silu(self.a(F.silu(self.n(x) * (1 + s) + m))))


class TrackNet(nn.Module):
    """Dilated 1-D convolutions. Sees the whole call at every step."""

    def __init__(self, channels: int, cond: int, w: int = 128, layers: int = 10):
        super().__init__()
        self.inp, self.out = nn.Conv1d(channels + 1, w, 1), nn.Conv1d(w, channels, 1)
        self.time = nn.Sequential(nn.Linear(32, w), nn.SiLU(), nn.Linear(w, w))
        self.cond = nn.Sequential(nn.Linear(2 * cond, w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList([Block(w, w, 2 ** (i % 5)) for i in range(layers)])
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, c, m):
        """c: traits in SDs, m: 1 where a trait is given."""
        f = t[:, None] * 1000 * torch.exp(-math.log(1e4) * torch.arange(16, device=x.device) / 16)
        e = F.silu(self.time(torch.cat([f.sin(), f.cos()], 1)) + self.cond(torch.cat([c * m, m], 1)))
        pos = torch.linspace(-1, 1, x.shape[2], device=x.device).expand(len(x), 1, -1)
        h = self.inp(torch.cat([x, pos], 1))
        for b in self.blocks:
            h = b(h, e)
        return self.out(h)

    @torch.no_grad()
    def sample(self, c, m, size, steps=20, generator=None, tick=None):
        x = torch.randn(len(c), *size, generator=generator).to(c.device)
        ts = torch.linspace(1, 0, steps + 1)
        for i in range(steps):
            a, s = math.cos(float(ts[i]) * math.pi / 2), math.sin(float(ts[i]) * math.pi / 2)
            v = self(x, ts[i].expand(len(x)).to(x.device), c, m)
            x0, n = a * x - s * v, s * x + a * v
            x = math.cos(float(ts[i + 1]) * math.pi / 2) * x0 + math.sin(float(ts[i + 1]) * math.pi / 2) * n
            if tick:
                tick((i + 1) / steps)
        return x
