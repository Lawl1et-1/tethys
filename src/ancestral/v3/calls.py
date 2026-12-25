"""Whistles and pulsed calls, measured with the traits used in published studies."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_closing, median_filter, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from ancestral.preprocessing.audio import resample
from ancestral.v3.contours import HOP, MIN_COVER, MIN_DB, MIN_S, judge, raw_contours, split

WHISTLE = ("min_hz", "max_hz", "start_hz", "end_hz", "range_hz", "duration_s", "inflections")
PULSED = ("pulse_rate_hz", "peak_hz")
RATES = (20.0, 2000.0)  # pulses per second that count as a pulsed call


def _overlap(a: dict, b: dict) -> float:
    n = min(a["t"][-1], b["t"][-1]) - max(a["t"][0], b["t"][0])
    return max(0.0, n) / max(a["t"][-1] - a["t"][0], 1e-6)


def _at(c: dict, t: np.ndarray) -> np.ndarray:
    return np.interp(t, c["t"], c["f"])


def _stack(c: dict, others: list[dict]) -> float | None:
    """Spacing of the sidebands if c is one of three or more evenly spaced lines."""
    t = c["t"][:: max(1, len(c["t"]) // 8)]
    gaps = []
    for k in t:
        at = np.sort([_at(o, k) for o in others if o["t"][0] <= k <= o["t"][-1]])
        i = np.argmin(np.abs(at - _at(c, k)))
        near = at[max(0, i - 2) : i + 3]
        d = np.diff(near)
        if len(near) >= 3 and np.median(d) < 2500:
            gaps.append(np.median(d))
    return float(np.median(gaps)) if len(gaps) >= 0.5 * len(t) else None


def _edge(c: dict, f: float) -> bool:
    """Does the file stop holding sound just above f? Either its band ends there,
    or the background drops by 10 dB, which is where the tape recorder stopped."""
    if f >= 0.96 * c["top"]:
        return True
    g, s = c["band"]["f"], c["band"]["steady"]
    lo, hi = (g > f - 1500) & (g < f - 300), (g > f + 300) & (g < f + 1500)
    return bool(lo.any() and hi.any() and np.median(s[lo]) - np.median(s[hi]) >= 10)


def _inflections(f: np.ndarray) -> int:
    """Changes between rising and falling, ignoring wobbles below 300 Hz."""
    y = uniform_filter1d(median_filter(f, 9, mode="nearest"), 9, mode="nearest")
    n, sign, ref = 0, 0, y[0]
    for v in y:
        if sign >= 0 and v > ref or sign <= 0 and v < ref:
            if sign:
                ref = v
            elif abs(v - y[0]) > 300:
                sign, ref = (1 if v > y[0] else -1), v
        elif sign and abs(v - ref) > 300:
            n, sign, ref = n + 1, -sign, v
    return n


def measure(c: dict) -> dict:
    f = median_filter(c["f"], 5, mode="nearest")
    a, z = float(np.median(f[:3])), float(np.median(f[-3:]))
    lo, hi = float(np.percentile(f, 1)), float(np.percentile(f, 99))
    j = judge(c)
    cut = _edge(c, hi)
    return {
        "min_hz": lo, "max_hz": hi, "start_hz": a, "end_hz": z, "range_hz": max(hi - lo, 25.0), "duration_s": len(f) * HOP,
        "inflections": float(_inflections(c["f"])), "cut_max": cut, "cut_start": cut and a > 0.95 * hi, "cut_end": cut and z > 0.95 * hi,
        "w": float(np.clip((j["db"] - 8) / 8, 0.25, 1) * j["cover"]), "db": j["db"],
    }  # fmt: skip


def whistles(raw: list[dict], noise: bool = False) -> tuple[list[dict], list[dict]]:
    """(whistles, sideband stacks). noise=True returns weak chance paths instead."""
    seg = [q for c in raw for q in split(c)]
    J = [judge(q) for q in seg]
    if noise:
        return [{**measure(q), "start": q["t"][0], "end": q["t"][-1]} for q, j in zip(seg, J) if j["s"] >= 0.06 and j["db"] < 8.0], []
    good = [q for q, j in zip(seg, J) if j["s"] >= MIN_S and j["db"] >= MIN_DB and j["cover"] >= MIN_COVER and j["burst"] < 0.5 and j["sd"] >= 25]
    weak = [q for q, j in zip(seg, J) if j["s"] >= 0.06 and j["db"] >= 9.0]
    out, stacks = [], []
    for c in good:
        space = _stack(c, weak)
        if space:
            stacks.append({"start": c["t"][0], "end": c["t"][-1], "space": space})
            continue
        # A harmonic runs at two or three times the frequency of a line below it.
        harmonic = False
        for o in weak:
            if o is not c and _overlap(c, o) >= 0.6 and np.median(o["f"]) < np.median(c["f"]):
                t = c["t"][(c["t"] >= o["t"][0]) & (c["t"] <= o["t"][-1])]
                r = _at(c, t) / _at(o, t)
                harmonic |= any(np.median(np.abs(r - k)) < 0.04 * k for k in (2, 3))
        if not harmonic:
            out.append({**measure(c), "start": c["t"][0], "end": c["t"][-1]})
    return out, stacks


def pulse_rate(x: np.ndarray, sr: int) -> tuple[float, float]:
    """(pulses per second, strength from 0 to 1) from the rhythm of the envelope."""
    e = x.astype(float) ** 2
    lag = np.arange(int(sr / RATES[1]), min(int(sr / RATES[0]), len(x) // 2))
    if len(lag) < 5:
        return np.nan, 0.0
    e = uniform_filter1d(e, max(1, int(0.00015 * sr)))
    e = e - e.mean()
    n = 2 ** int(np.ceil(np.log2(2 * len(e))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, n)) ** 2)[: lag[-1] + 2]
    ac = ac / ac[0] * len(e) / (len(e) - np.arange(len(ac)))
    r = ac[lag]
    peak = np.flatnonzero((r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:])) + 1
    if not len(peak):
        return np.nan, 0.0
    best = r[peak].max()
    if best <= 0:
        return np.nan, 0.0
    k = peak[r[peak] >= 0.8 * best][0]  # the shortest strong period, not a multiple of it
    return float(sr / lag[k]), float(best)


def pulsed(x: np.ndarray, sr: int, found: list[dict], stacks: list[dict]) -> list[dict]:
    """Broadband sound of at least 80 ms, or a stack of sidebands, with a clear pulse rate."""
    n, h = int(0.008 * sr), int(0.002 * sr)
    if len(x) < 10 * n or sr < 4000:
        return []
    i = np.arange(0, len(x) - n, h)
    P = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, n)[i] * np.hanning(n), axis=1)).T ** 2
    f = np.fft.rfftfreq(n, 1 / sr)
    m = (f >= 200) & (f <= min(20000, 0.45 * sr))
    f, P = f[m], P[m]
    floor = np.percentile(P, 25, axis=1, keepdims=True) + 1e-9 * P.max() + 1e-30
    SN = P / floor * 0.288
    on = (SN > 4).mean(0) > 0.3
    on = binary_closing(np.pad(on, 8), np.ones(9))[8:-8]
    d = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    spans = [(a * h / sr, z * h / sr, None) for a, z in zip(d[::2], d[1::2])] + [(s["start"], s["end"], s["space"]) for s in stacks]
    spans = sorted((s for s in spans if s[1] - s[0] >= 0.08), key=lambda s: s[0] - s[1])
    hp = sosfiltfilt(butter(4, 1000, "high", fs=sr, output="sos"), x)
    out: list[dict] = []
    for a, z, space in spans:
        if any(min(z, o["end"]) - max(a, o["start"]) > 0.3 * (z - a) for o in out):
            continue
        rate, r = pulse_rate(hp[int(a * sr) : int(z * sr)], sr)
        if space and not (r >= 0.3 and abs(np.log2(rate / space)) < 0.4):
            rate, r = space, 0.5  # sidebands give the rate directly
        if not r >= 0.3:
            continue
        S = SN[:, int(a * sr / h) : max(int(a * sr / h) + 1, int(z * sr / h))].mean(1)
        k = int(S.argmax())
        out.append({"start": a, "end": z, "pulse_rate_hz": rate, "peak_hz": float(f[k]), "duration_s": z - a, "cut_max": bool(f[k] >= 0.96 * f[-1]), "w": float(min(1.0, r)), "stack": space is not None})
    return out[:40]


def prepare(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    if sr > 96000:
        x, sr = resample(x, sr, 96000), 96000
    return x[: 30 * sr], sr


def find(x: np.ndarray, sr: int, raw: list[dict] | None = None) -> list[dict]:
    x, sr = prepare(x, sr)
    raw = raw_contours(x, sr) if raw is None else raw
    w, stacks = whistles(raw)
    return [{"kind": "whistle", **c} for c in w] + [{"kind": "pulsed", **c} for c in pulsed(x, sr, w, stacks)]
