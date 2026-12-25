"""Follow whistles along their whole path.

A whistle is a narrow line that stands out from its neighbours in frequency.
Each frame of the spectrogram is compared with the band around every bin, so a
click or a burst, which is wide, does not stand out. The best path through the
picture is then found by dynamic programming over frequency and slope. A path
may start and stop anywhere, bridges short gaps, and must bend smoothly.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter1d, percentile_filter, uniform_filter1d

WINDOW, HOP, STEP = 0.0128, 0.0032, 50.0  # seconds, seconds, Hz per bin
LOW, HIGH = 700.0, 44000.0
S = 4  # steepest slope, bins per frame: 62 kHz per second


def spectrum(x: np.ndarray, sr: int):
    """Power in dB on a fixed grid: 50 Hz by 3.2 ms, whatever the sample rate."""
    n, h = int(round(WINDOW * sr)), int(round(HOP * sr))
    nfft = max(n, int(round(sr / STEP)))
    if len(x) < n + 4 * h:
        return None
    w = np.hanning(n)
    i = np.arange(0, len(x) - n, h)
    f = np.arange(nfft // 2 + 1) * sr / nfft
    keep = (f >= LOW - 600) & (f <= min(HIGH, 0.49 * sr))
    P = np.empty((keep.sum(), len(i)), np.float32)
    for a in range(0, len(i), 512):
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[i[a : a + 512]] * w
        P[:, a : a + 512] = (np.abs(np.fft.rfft(frames, nfft)) ** 2)[:, keep].T
    return f[keep], (i + n / 2) / sr, P


def standout(P: np.ndarray) -> np.ndarray:
    """dB above the band around each bin, and above the steady level of that bin."""
    P = uniform_filter1d(P, 3, axis=1, mode="nearest") + 1e-12 * P.max() + 1e-30
    L = 10 * np.log10(P)
    wide = percentile_filter(L, 50, size=(31, 1), mode="nearest")  # 1.5 kHz around the bin, same instant
    steady = np.percentile(L, 30, axis=1, keepdims=True)
    loud = maximum_filter1d(L, 41, axis=0, mode="nearest")  # leakage beside a very loud line is not a line
    return np.minimum(np.minimum(L - wide, L - steady), L - loud + 32)


@njit(cache=True)
def _forward(D, bend, jump):
    """Best score of a path ending at each frame, bin and slope."""
    F, T = D.shape
    K = 2 * S + 1
    score = np.full((F, K), -1e9, np.float32)
    back = np.full((T, F, K), -1, np.int8)
    ends = np.zeros((T, F), np.float32)
    which = np.zeros((T, F), np.int8)
    for t in range(T):
        new = np.full((F, K), -1e9, np.float32)
        for f in range(F):
            d0 = D[f, t]
            for k in range(K):
                p, best, arg = f - (k - S), 0.0, -1  # -1: the path starts here
                if t and 0 <= p < F:
                    for q in range(max(0, k - 2), min(K, k + 3)):
                        d = abs(q - k)
                        v = score[p, q] - (0.0 if d == 0 else bend if d == 1 else jump)
                        if v > best:
                            best, arg = v, q
                v = best + d0
                if v > 0:
                    new[f, k] = v
                    back[t, f, k] = arg
                    if v > ends[t, f]:
                        ends[t, f], which[t, f] = v, k
        score = new
    return ends, which, back


@njit(cache=True)
def _collect(D, ends, which, back, order, least, reach):
    """Trace the best endpoints that do not meet a better path, then blank them."""
    F, T = D.shape
    taken = np.zeros((F, T), np.bool_)
    out = []
    for o in order:
        t, f = o // F, o % F
        if ends[t, f] < least or taken[f, t]:
            continue
        k, path, ok = which[t, f], [], True
        while True:
            if taken[f, t]:
                ok = False
                break
            path.append((t, f))
            q = back[t, f, k]
            if q < 0:
                break
            f, k, t = f - (k - S), q, t - 1
        for a, b in path:  # block the neighbourhood even when the path is dropped
            taken[max(0, b - reach) : b + reach + 1, a] = True
        if ok:
            out.append(path[::-1])
    for path in out:
        for i, (a, b) in enumerate(path):
            # A steep sweep smears over more bins within one window.
            p, q = path[max(0, i - 3)], path[min(len(path) - 1, i + 3)]
            r = reach + 1 + int(4 * abs(q[1] - p[1]) / max(1, q[0] - p[0]))
            D[max(0, b - r) : b + r + 1, a] = -6
    return out


def paths(L: np.ndarray, floor: float, most: int = 40, least: float = 60.0) -> list[np.ndarray]:
    """Take out the best paths, blank them, repeat. Each path is rows of (frame, bin)."""
    D = np.clip(L - floor, -6, 12).astype(np.float32)
    out: list[np.ndarray] = []
    for _ in range(6):
        ends, which, back = _forward(D, 0.4, 3.0)
        flat = ends.ravel()
        order = np.flatnonzero(flat >= least)
        if not len(order) or len(out) >= most:
            break
        order = order[np.argsort(-flat[order])]
        got = _collect(D, ends, which, back, order, least, 5)
        if not got:
            break
        out += [np.array(p) for p in got]
    return out[:most]


FLOOR = 6.0  # on pure noise the longest path at this level stays under 40 ms


def raw_contours(x: np.ndarray, sr: int) -> list[dict]:
    """Every path longer than 60 ms, with what is needed to judge it."""
    got = spectrum(x, sr)
    if got is None:
        return []
    f, t, P = got
    L = standout(P)
    if L.shape[0] < 40 or L.shape[1] < 25:
        return []
    top = f[-1]
    # A frame belongs to a burst when a third of the band is 6 dB above its steady level.
    dB = 10 * np.log10(uniform_filter1d(P, 3, axis=1, mode="nearest") + 1e-12 * P.max() + 1e-30)
    burst = ((dB - np.percentile(dB, 30, axis=1, keepdims=True)) > 6).mean(0)
    steady = np.percentile(dB, 30, axis=1)
    band = {"f": f, "steady": uniform_filter1d(steady, 9, mode="nearest").astype(np.float32)}
    out = []
    for p in paths(L, FLOOR):
        if len(p) * HOP < 0.06:
            continue
        i, b = p[:, 0], p[:, 1]
        # The same line before and after the path means a steady tone, not a call.
        pad = int(0.15 / HOP)
        near = np.r_[max(0, i[0] - pad) : max(0, i[0] - 5), min(L.shape[1], i[-1] + 6) : min(L.shape[1], i[-1] + pad)]
        level = np.median(L[max(0, b[0] - 1) : b[0] + 2, near].max(0)) if len(near) > 10 else np.nan
        k = np.clip(b[:, None] + np.arange(-1, 2), 0, len(f) - 1)
        w = np.maximum(10 ** (L[k, i[:, None]] / 10) - 1, 1e-3)
        out.append({"t": t[i], "f": (f[k] * w).sum(1) / w.sum(1), "level": L[b, i], "burst": burst[i], "outside": level, "top": top, "clip": t[-1], "band": band})
    return out

GAP = 10  # frames: a silence longer than 32 ms ends the whistle
MIN_S, MIN_DB, MIN_COVER = 0.1, 11.0, 0.8


def split(c: dict) -> list[dict]:
    """Cut a path where the line is gone for more than 32 ms, and trim its ends."""
    on = c["level"] > FLOOR
    on = uniform_filter1d(on.astype(float), 5, mode="constant") >= 0.6
    i = np.flatnonzero(on)
    if not len(i):
        return []
    parts = np.split(i, np.flatnonzero(np.diff(i) > GAP) + 1)
    out = []
    for p in parts:
        a, z = p[0], p[-1] + 1
        q = {k: (v[a:z] if isinstance(v, np.ndarray) else v) for k, v in c.items()}
        q["cover"] = float((q["level"] > FLOOR).mean())
        out.append(q)
    return out


def judge(c: dict) -> dict:
    """Numbers used to accept or refuse a contour."""
    return {"s": float(c["t"][-1] - c["t"][0]), "db": float(np.mean(c["level"])), "cover": c["cover"],
            "burst": float((c["burst"] > 0.33).mean()), "sd": float(np.std(c["f"])), "outside": float(c["outside"])}  # fmt: skip
