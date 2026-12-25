"""Denoised mel spectrograms and their inversion back to audio."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

SR, N_FFT, HOP, N_MELS, FRAMES = 44100, 2048, 512, 128, 128
FMIN, FMAX, RANGE_DB = 100.0, 20000.0, 60.0


@lru_cache
def filterbank() -> np.ndarray:
    import librosa

    return librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX, norm=None)


@lru_cache
def mel_centres() -> np.ndarray:
    import librosa

    return librosa.mel_frequencies(N_MELS + 2, fmin=FMIN, fmax=FMAX)[1:-1]


def to_mel(x: np.ndarray) -> np.ndarray:
    """0..1 log-mel image [mels, frames], stationary background removed."""
    x = torch.from_numpy(np.asarray(x, np.float32))
    if len(x) < N_FFT:
        x = torch.nn.functional.pad(x, (0, N_FFT - len(x)))
    z = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT), return_complex=True, pad_mode="constant")
    m = filterbank() @ z.abs().pow(2).numpy()
    floor = np.percentile(m, 20, axis=1, keepdims=True)
    smooth = np.convolve(np.pad(floor[:, 0], 3, mode="edge"), np.ones(7) / 7, "valid")[:, None]
    # Same whitening as the acoustic features, so hum is not learned as voice.
    m = np.maximum(m - 3 * floor, 0) / (np.maximum(floor, smooth) + 1e-7 * m.max())
    db = 10 * np.log10(m / (m.max() + 1e-20) + 1e-10)
    return (np.clip(db, -RANGE_DB, 0) / RANGE_DB + 1).astype(np.float32)


@lru_cache
def _lines(length: int) -> tuple[np.ndarray, ...]:
    """Thin line kernels in 12 directions."""
    r = np.arange(length) - length // 2
    out = []
    for a in np.arange(12) * np.pi / 12:
        k = np.zeros((length, length), np.float32)
        k[np.round(r * np.sin(a)).astype(int) + length // 2, np.round(r * np.cos(a)).astype(int) + length // 2] = 1
        out.append(k / k.sum())
    return tuple(out)


def clean(img: np.ndarray, seed: float = 0.45, grow: float = 0.33) -> np.ndarray:
    """Keep line-like shapes (whistles, harmonics, clicks), drop diffuse tape noise.

    A pixel starts a shape when a long line through it is bright along most of its
    length, and a shape grows through pixels that pass a looser test.
    """
    from scipy.ndimage import label
    from scipy.signal import oaconvolve

    # Neighbouring low rows overlap in frequency, so noise there looks like short lines.
    shared = np.clip(SR / N_FFT / np.gradient(mel_centres()) - 0.5, 0, 1)[:, None] * 0.25
    line, long = (np.max([oaconvolve(img, k, mode="same") for k in _lines(n)], 0) for n in (15, 27))
    parts, n = label((line > grow + shared) & (img > 0.1), np.ones((3, 3)))
    good = np.zeros(n + 1, bool)
    good[np.unique(parts[(long > seed + shared) & (parts > 0)])] = True
    good[0] = False
    size = np.bincount(parts.ravel(), minlength=n + 1)
    return np.where(good[parts] & (size[parts] >= 12), img, 0).astype(np.float32)


def to_audio(img: np.ndarray, iterations: int = 80, seed: int = 0) -> np.ndarray:
    """Griffin-Lim phase recovery (with momentum) from a 0..1 mel image."""
    power = 10 ** ((np.clip(img, 0, 1) - 1) * RANGE_DB / 10)
    power[img <= 0.02] = 0  # the bottom of the range means "nothing here"
    fb = filterbank()
    lin = (fb.T @ power) / np.maximum(fb.sum(0)[:, None], 1e-6)
    mag = torch.from_numpy(np.sqrt(lin).astype(np.float32))
    win = torch.hann_window(N_FFT)
    g = torch.Generator().manual_seed(seed)
    ang = torch.polar(torch.ones_like(mag), 2 * torch.pi * torch.rand(mag.shape, generator=g))
    prev = torch.zeros_like(ang)
    for _ in range(iterations):
        y = torch.istft(mag * ang, N_FFT, HOP, window=win)
        z = torch.stft(y, N_FFT, HOP, window=win, return_complex=True, pad_mode="constant")
        n = z - 0.99 / 1.99 * prev
        ang, prev = n / (n.abs() + 1e-9), z
    y = torch.istft(mag * ang, N_FFT, HOP, window=win).numpy()
    fade = np.minimum(1, np.minimum(np.arange(len(y)), np.arange(len(y))[::-1]) / (0.01 * SR))
    return (0.8 * y * fade / (np.abs(y).max() + 1e-9)).astype(np.float32)
