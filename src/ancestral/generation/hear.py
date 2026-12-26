"""Measure generated calls. Kept free of PyTorch: four helper processes load this, and
PyTorch would reserve more than a gigabyte in each of them."""
from __future__ import annotations

import numpy as np

from ancestral.v3.data import to_log


def listen(x: np.ndarray, sr: int) -> list[dict]:
    """The calls in a generated sound. The detector compares with the background, and
    digital silence has none, so a faint noise floor (-58 dB) is added first."""
    from ancestral.v3.calls import find

    x = np.asarray(x, np.float32)
    x = x / (np.abs(x).max() + 1e-9) * 0.8
    return find(x + np.random.default_rng(0).standard_normal(len(x)).astype(np.float32) * 1e-3, sr)


def heard(q: dict, kind: str, traits: list[str]) -> np.ndarray:
    """Traits of a generated call, measured by the detector used on real recordings."""
    c = [k for k in listen(q["audio"], q["sr"]) if k["kind"] == kind]
    if not c:
        return np.full(len(traits), np.nan)
    best = max(c, key=lambda k: k["end"] - k["start"])
    return np.array([to_log(best[t], t) for t in traits])
