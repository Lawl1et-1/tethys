"""Draw calls from the version 3 generator and keep those closest to a request."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ancestral.config import ROOT
from ancestral.generation.tracks import CHANNELS, COND, SR, STEPS, TrackNet, play_pulsed, play_whistle
from ancestral.v3.data import to_log

PATH = ROOT / "models/tracks.pt"
STEPS_SAMPLER = 20


def tone(q: dict, kind: str) -> float:
    """Duration in seconds asked of a call, kept within what real calls do."""
    return float(np.clip(q, 0.08, 4.0)) if kind == "pulsed" else float(np.clip(q, 0.1, 4.0))


class Speaker:
    """Stays loaded. One batch of draws at a time."""

    def __init__(self, path=PATH):
        self.meta = torch.load(path, map_location="cpu", weights_only=False)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.lock = threading.Lock()
        self.net = {}
        for k in COND:
            n = TrackNet(CHANNELS[k], len(COND[k])).eval()
            n.load_state_dict(self.meta[k]["state"])
            self.net[k] = n.to(self.dev)

    @torch.no_grad()
    def tracks(self, kind: str, want: np.ndarray, seed: int, steps: int = STEPS_SAMPLER, tick=None) -> np.ndarray:
        """want: draws x traits on the log2 scale, nan where unknown."""
        m = self.meta[kind]
        c = (torch.from_numpy(want).float() - m["c_mean"].float()) / m["c_std"].float()
        given = torch.isfinite(c).float()
        c = torch.where(given > 0, c, 0.0).clamp(-3, 3)
        g = torch.Generator().manual_seed(seed)
        with self.lock:
            x = self.net[kind].sample(c.to(self.dev), given.to(self.dev), (CHANNELS[kind], STEPS), steps, g, tick).cpu().numpy()
        return x * m["std"].numpy() + m["mean"].numpy()

    def draw(self, kind: str, want: np.ndarray, seed: int = 0, tick=None) -> list[dict]:
        want = np.asarray(want, float)
        T = self.tracks(kind, want, seed, tick=tick)
        j = COND[kind].index("duration_s")
        want = want.copy()
        want[~np.isfinite(want[:, j]), j] = float(self.meta[kind]["c_mean"][j])  # a sound must have some length
        out = []
        for i, t in enumerate(T):
            s = tone(2 ** want[i, j], kind)
            t = t.copy()
            t[0] = np.clip(t[0], np.log2(200), np.log2(22000)) if kind == "whistle" else t[0]
            y = play_whistle(t, s) if kind == "whistle" else play_pulsed(t, s, seed + i)
            out.append({"audio": np.pad(y / (np.abs(y).max() + 1e-9) * 0.8, SR // 5), "sr": SR, "tracks": t, "seconds": s})
        return out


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


def requests(kind: str, traits: list[str], mean: np.ndarray, extra: dict, draws: int) -> np.ndarray:
    """draws x traits on the log2 scale. Traits the model does not estimate come from living species."""
    want = np.full((draws, len(COND[kind])), np.nan)
    for t, v in extra.items():
        want[:, COND[kind].index(t)] = v
    want[:, [COND[kind].index(t) for t in traits]] = mean
    return want


def choose(Q: list[dict], got: list[np.ndarray], mean: np.ndarray, sd: np.ndarray, keep: int) -> list[dict]:
    """The calls whose measured traits sit closest to the estimate, in units of its uncertainty."""
    for q, g in zip(Q, got):
        q["achieved"], q["deviation"] = g, (g - mean) / sd
        q["misfit"] = float(np.sqrt(np.mean(q["deviation"] ** 2))) if np.isfinite(g).all() else np.inf
    return sorted(Q, key=lambda q: q["misfit"])[:keep]


def generate(speaker: Speaker, kind: str, traits: list[str], mean, sd, extra: dict, draws: int = 32, keep: int = 3, seed: int = 0) -> list[dict]:
    """In one process, for scripts. The app uses worker.py."""
    Q = speaker.draw(kind, requests(kind, traits, mean, extra, draws), seed)
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(lambda q: heard(q, kind, traits), Q))
    return choose(Q, got, np.asarray(mean), np.asarray(sd), keep)
