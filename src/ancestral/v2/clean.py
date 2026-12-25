"""Mains hum removal that leaves low whale calls alone.

A whale call comes and goes; hum does not. A line is treated as hum only if it
is narrow, equally loud in the quiet and the loud half of the clip, and belongs
to a 50 or 60 Hz series with at least two such lines.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import filtfilt, iirnotch

WIDTH = 2.0  # Hz removed around each line
MAX_HZ = 1000.0


def _psd(x: np.ndarray, sr: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Power spectra of overlapping windows: (frequencies, windows x bins)."""
    starts = np.arange(0, len(x) - n + 1, max(1, n // 4))
    w = np.hanning(n)
    P = np.abs(np.fft.rfft(np.stack([x[s : s + n] for s in starts]) * w, axis=1)) ** 2
    return np.fft.rfftfreq(n, 1 / sr), P


def hum_lines(x: np.ndarray, sr: int) -> list[float]:
    n = int(sr * 1.0)
    if len(x) < 1.75 * n:  # needs four windows to tell steady from passing
        return []
    f, P = _psd(x, sr, n)
    order = np.argsort(P.sum(1))
    half = len(order) // 2
    quiet, loud = P[order[:half]].mean(0), P[order[half:]].mean(0)
    best: list[float] = []
    for base in (50.0, 60.0):
        found = []
        for k in range(1, int(min(MAX_HZ, 0.45 * sr) // base) + 1):
            tol = min(0.02 * k * base, 4.0)  # tapes run up to 2% fast or slow
            near = np.flatnonzero(np.abs(f - k * base) <= max(tol, 1.0))
            i = near[quiet[near].argmax()]
            ring = (np.abs(f - f[i]) >= 4) & (np.abs(f - f[i]) <= 14)
            db = lambda a, b: 10 * np.log10((a + 1e-30) / (b + 1e-30))  # noqa: E731
            if db(quiet[i], np.median(quiet[ring])) >= 10 and abs(db(loud[i], quiet[i])) <= 3:
                found.append((k, float(f[i])))
        if len(found) >= 2:
            speed = np.array([v / (k * base) for k, v in found])
            found = [v for (k, v), s in zip(found, speed) if abs(s - np.median(speed)) < 0.012]
            if len(found) >= 2 and len(found) > len(best):
                best = found
    return best


def remove_hum(x: np.ndarray, sr: int) -> tuple[np.ndarray, list[float]]:
    lines = hum_lines(x, sr)
    y = x.astype(float)
    for v in lines:
        b, a = iirnotch(v, v / WIDTH, sr)
        y = filtfilt(b, a, y, padlen=min(len(y) - 1, int(sr)))
    return y.astype(np.float32), lines
