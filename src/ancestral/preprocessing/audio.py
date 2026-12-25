"""Audio loading, quality checks, segmentation and spectrograms."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft


@dataclass
class Quality:
    duration: float
    sample_rate: int
    peak: float
    clipped_fraction: float
    silent_fraction: float
    snr_db: float
    ok: bool
    reason: str | None

    def dict(self) -> dict:
        return asdict(self)


def load(path: Path) -> tuple[np.ndarray, int]:
    """Mono float audio with the DC offset removed, at its native rate."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return x - (x.mean() if len(x) else 0.0), sr


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    from math import gcd

    g = gcd(int(sr), int(target))
    up, down = target // g, sr // g
    if max(up, down) > 5000:  # awkward archive rates: use an FFT-based resampler
        import librosa

        return librosa.resample(x, orig_sr=sr, target_sr=target, res_type="soxr_hq")
    return resample_poly(x, up, down).astype(np.float32)


def assess(x: np.ndarray, sr: int, min_duration: float = 0.1) -> Quality:
    n = len(x)
    peak = float(np.abs(x).max()) if n else 0.0
    reason = None
    clipped = silent = snr = 0.0
    if n < min_duration * sr:
        reason = "too short"
    elif peak < 1e-5:
        reason = "silent"
    else:
        clipped = float((np.abs(x) > 0.999 * peak).mean()) if peak > 0.98 else 0.0
        frame = max(int(0.02 * sr), 16)
        k = n // frame
        rms = np.sqrt((x[: k * frame].reshape(k, frame) ** 2).mean(1) + 1e-16)
        silent = float((rms < 1e-4 * peak).mean())
        snr = float(20 * np.log10(np.percentile(rms, 95) / np.percentile(rms, 10)))
        if clipped > 0.05:
            reason = "heavily clipped"
        elif silent > 0.8:
            reason = "mostly silent"
    return Quality(n / sr, sr, peak, clipped, silent, snr, reason is None, reason)


def segment(x: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """The loudest window of the given length (whole clip when shorter)."""
    n = int(seconds * sr)
    if len(x) <= n:
        return x
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    i = int(np.argmax(c[n:] - c[:-n]))
    return x[i : i + n]


def spectrogram(x: np.ndarray, sr: int, window_s: float = 0.046, hop_s: float | None = None):
    """Power spectrogram: (frequencies, times, power[f, t])."""
    n = max(64, 2 ** int(round(np.log2(window_s * sr))))
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    hop = max(1, int((hop_s or window_s / 4) * sr))
    hop = min(hop, n // 2)
    f, t, z = stft(x, sr, nperseg=n, noverlap=n - hop, boundary=None, padded=False)
    return f, t, np.abs(z) ** 2


def mel_spectrogram(x: np.ndarray, sr: int, n_mels: int = 96, fmax: float | None = None) -> np.ndarray:
    import librosa

    n_fft = 1024
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    m = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=n_fft, hop_length=256, n_mels=n_mels, fmax=fmax or sr / 2)
    return librosa.power_to_db(m, ref=np.max)
