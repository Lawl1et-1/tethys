"""Find single calls in a clip, name their type and measure them.

Every toothed whale goes through identical rules. Types:
  whistle      a narrow line that moves smoothly for at least 0.1 s
  pulsed       broadband sound lasting at least 0.08 s without a gap
  click        broadband sound shorter than 0.03 s
  baleen_call  any sound standing clear of the background in a baleen clip
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_closing, median_filter

from ancestral.preprocessing.audio import resample, spectrogram

FEATURES = {  # name: modelled on a log2 scale
    "dominant_hz": True, "low_hz": True, "high_hz": True, "centroid_hz": True, "bandwidth_hz": True,
    "rolloff_hz": True, "entropy": False, "modulation_hz": True, "sweep_oct": False, "call_s": True,
}  # fmt: skip
UPPER = ("dominant_hz", "high_hz", "centroid_hz", "bandwidth_hz", "rolloff_hz", "entropy", "sweep_oct")
BAND = {"whistle": (500, 20000), "pulsed": (200, 20000), "baleen_call": (10, 20000)}
MAX_CALLS = 12
MIN_LEVEL_DB = 16.0  # keeps false whistles low on sperm whales, which never whistle


@dataclass
class Call:
    kind: str
    start: float
    end: float
    features: dict


def _snr(x, sr, window, lo, hi):
    f, t, p = spectrogram(x, sr, window)
    m = (f >= lo) & (f <= min(hi, 0.45 * sr))
    f, p = f[m], p[m]
    floor = np.percentile(p, 25, axis=1, keepdims=True)
    k = max(3, len(f) // 64) | 1
    floor = np.maximum(floor, median_filter(floor[:, 0], k, mode="nearest")[:, None]) + 1e-9 * p.max() + 1e-30
    return f, t, p / floor * 0.288  # the 25th percentile of noise power is 0.288 of its mean


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    d = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(d[::2], d[1::2]))


def _measure(f, hop, S, on: np.ndarray) -> dict:
    """Features of one call. S is power over background, zero outside the call."""
    spec = S.mean(1)
    if spec.sum() <= 0:
        return {}
    q = spec / spec.sum()
    cum = np.cumsum(q)
    edge = lambda v: float(f[min(np.searchsorted(cum, v), len(f) - 1)])  # noqa: E731
    c = float((f * q).sum())
    live = S.sum(0) > 0
    track = f[S[:, live].argmax(0)]
    env, mod = np.sqrt(S.sum(0)), np.nan
    if len(env) * hop >= 0.25 and len(env) >= 16:
        e = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env)))) ** 2
        mf = np.fft.rfftfreq(len(env), hop)
        ok = (mf >= 2) & (mf <= 40)
        if ok.sum() >= 3 and e[ok].sum() > 0:
            mod = float((mf[ok] * e[ok]).sum() / e[ok].sum())
    nz = q[q > 0]
    return {
        "dominant_hz": float(f[spec.argmax()]), "low_hz": edge(0.05), "high_hz": edge(0.95), "centroid_hz": c,
        "bandwidth_hz": float(np.sqrt((((f - c) ** 2) * q).sum())) + float(f[1] - f[0]), "rolloff_hz": edge(0.85),
        "entropy": float(-(nz * np.log(nz)).sum() / np.log(len(f))), "modulation_hz": mod,
        "sweep_oct": float(np.subtract(*np.percentile(np.log2(track), [90, 10]))), "call_s": float(on.sum() * hop),
    }  # fmt: skip


def whistles(x, sr) -> list[Call]:
    f, t, S = _snr(x, sr, 0.021, *BAND["whistle"])
    if S.shape[1] < 8:
        return []
    hop, df = t[1] - t[0], f[1] - f[0]
    w = max(2, int(round(450 / df)))
    # A ridge stands 6 dB above its surroundings 450 Hz away on both sides.
    side = np.maximum(np.roll(S, w, 0), np.roll(S, -w, 0))
    side[:w], side[-w:] = np.inf, np.inf
    peak = (S > 4) & (S > 4 * side) & (S >= np.roll(S, 1, 0)) & (S >= np.roll(S, -1, 0))
    jump = max(2, int(round(50000 * hop / df)))  # sweeps of up to 50 kHz per second
    live, done = [], []
    for j in range(S.shape[1]):
        bins = list(np.flatnonzero(peak[:, j]))
        bins = sorted(bins, key=lambda b: -S[b, j])[:15]
        for tr in sorted(live, key=len, reverse=True):
            last, prev = tr[-1], tr[max(0, len(tr) - 5)]
            guess = last[1] + (last[1] - prev[1]) * (j - last[0]) / max(last[0] - prev[0], 1)
            near = [b for b in bins if abs(b - guess) <= jump]
            if near:
                b = min(near, key=lambda b: abs(b - guess))
                tr.append((j, b))
                bins.remove(b)
        done += [tr for tr in live if j - tr[-1][0] > 5]
        live = [tr for tr in live if j - tr[-1][0] <= 5] + [[(j, b)] for b in bins]
    done = [tr for tr in done + live if len(tr) >= 5]
    # Join pieces of one whistle: a short gap, close in frequency.
    done.sort(key=lambda tr: tr[0][0])
    joined: list[list] = []
    for tr in done:
        for old in joined:
            gap = tr[0][0] - old[-1][0]
            if 0 < gap * hop <= 0.05 and abs(tr[0][1] - old[-1][1]) * df <= 200 + 30000 * gap * hop:
                old.extend(tr)
                break
        else:
            joined.append(list(tr))
    level = lambda tr: float(np.median([10 * np.log10(S[b, j]) for j, b in tr]))  # noqa: E731
    done = [tr for tr in joined if (tr[-1][0] - tr[0][0]) * hop >= 0.1 and len(tr) >= 0.6 * (tr[-1][0] - tr[0][0]) and level(tr) >= MIN_LEVEL_DB]
    if not done:
        return []
    def stacked(tr) -> bool:
        """Three or more evenly close lines at once: sidebands of a pulsed call."""
        j = np.arange(tr[0][0], tr[-1][0] + 1)[:: max(1, len(tr) // 8)]
        hits = 0
        for k in j:
            at = sorted(f[int(np.interp(k, [q[0] for q in o], [q[1] for q in o]))] for o in done if o[0][0] <= k <= o[-1][0])
            hits += len(at) >= 3 and np.median(np.diff(at)) < 2500
        return hits >= 0.5 * len(j)

    out, half = [], max(1, int(round(100 / df)))
    for tr in sorted(done, key=lambda tr: -sum(S[b, j] for j, b in tr)):
        a, z = tr[0][0], tr[-1][0] + 1
        if any(c.start < z * hop and c.end > a * hop for c in out):
            continue
        if stacked(tr):
            M = np.where(S[:, a:z] > 4, S[:, a:z] - 1, 0)
            out.append(Call("pulsed", a * hop, z * hop, _measure(f, hop, M, np.ones(z - a))))
            continue
        M = np.zeros_like(S[:, a:z])
        for j, b in tr:
            lo, hi = max(0, b - half), b + half + 1
            M[lo:hi, j - a] = S[lo:hi, j]
        out.append(Call("whistle", a * hop, z * hop, _measure(f, hop, M, np.ones(z - a))))
        if len(out) >= MAX_CALLS:
            break
    return out


def broadband(x, sr, found=()) -> list[Call]:
    f, t, S = _snr(x, sr, 0.008, *BAND["pulsed"])
    if S.shape[1] < 8:
        return []
    hop = t[1] - t[0]
    filled = (S > 4).mean(0)  # share of the band 6 dB above mean noise (2% by chance)
    on = binary_closing(np.pad(filled > 0.3, 4), np.ones(max(1, int(0.010 / hop)) | 1))[4:-4]
    out = []
    for a, z in _runs(on):
        d = (z - a) * hop
        kind = "pulsed" if d >= 0.08 else "click" if d <= 0.03 else None
        if kind and not any(c.kind == "pulsed" and c.start < z * hop and c.end > a * hop for c in found):
            M = np.where(S[:, a:z] > 4, S[:, a:z] - 1, 0)
            out.append((float(M.sum()), Call(kind, a * hop, z * hop, _measure(f, hop, M, np.ones(z - a)))))
    out.sort(key=lambda c: -c[0])
    keep = []
    for kind in ("pulsed", "click"):
        keep += [c for _, c in out if c.kind == kind][: MAX_CALLS if kind == "pulsed" else 200]
    return keep


def baleen(x, sr) -> list[Call]:
    f, t, S = _snr(x, sr, max(0.092, 256 / sr), *BAND["baleen_call"])
    if S.shape[1] < 4:
        return []
    hop = t[1] - t[0]
    M = np.where(S > 5, S - 1, 0)
    e = M.sum(0)
    on = e > 0.1 * np.percentile(e, 98)
    out = []
    for a, z in _runs(on & (e > 0)):
        if (z - a) * hop >= 0.15:
            feats = _measure(f, hop, M[:, a:z], np.ones(z - a))
            # Does the call run into the top of the file's band? Needs real energy
            # there (3 dB above background) that is within 20 dB of the peak.
            level = S[:, a:z].mean(1)
            top = level[f >= 0.9 * f[-1]].mean()
            feats["edge"] = float(top >= 2 and top >= 0.01 * level.max())
            out.append((float(e[a:z].sum()), Call("baleen_call", a * hop, z * hop, feats)))
    return [c for _, c in sorted(out, key=lambda c: -c[0])[:MAX_CALLS]]


def find_calls(x: np.ndarray, sr: int, group: str, strict: bool = True) -> tuple[list[Call], int]:
    """strict drops whistles found inside a broadband burst, where ridges appear
    by chance. The frozen benchmark was built before this rule (strict=False)."""
    if sr > 48000:
        x, sr = resample(x, sr, 48000), 48000
    if group == "baleen":
        return baleen(x, sr), sr
    w = whistles(x, sr)
    if strict:
        burst = [b for b in broadband(x, sr) if b.kind == "pulsed"]
        inside = lambda c: sum(max(0.0, min(c.end, b.end) - max(c.start, b.start)) for b in burst)  # noqa: E731
        w = [c for c in w if c.kind != "whistle" or inside(c) <= 0.5 * (c.end - c.start)]
    return w + broadband(x, sr, w), sr


def noise_features(x: np.ndarray, sr: int, kind: str) -> dict:
    """The same spectral features measured on the background between calls."""
    lo, hi = BAND[kind]
    f, t, p = spectrogram(x, sr, 0.021 if kind != "baleen_call" else max(0.092, 256 / sr))
    m = (f >= lo) & (f <= min(hi, 0.45 * sr))
    f, p = f[m], p[m]
    e = p.sum(0)
    q = p[:, e <= np.percentile(e, 25)]
    out = _measure(f, t[1] - t[0] if len(t) > 1 else 0.01, q, np.ones(q.shape[1])) if q.size else {}
    return {k: v for k, v in out.items() if k not in ("modulation_hz", "call_s")}
