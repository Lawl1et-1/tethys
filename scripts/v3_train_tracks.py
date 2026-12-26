"""Train the version 3 generator on single calls. usage: v3_train_tracks.py [minutes per call type]

The tapes that the first generator never saw are kept out here too, so both can
be tested on them. Locked tapes are never read.
"""
import copy
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from ancestral.config import VOICE_MODEL  # noqa: E402
from ancestral.generation.model import schedule  # noqa: E402
from ancestral.generation.tracks import CHANNELS, COND, STEPS, TrackNet, pulsed_tracks, whistle_tracks  # noqa: E402
from ancestral.preprocessing.audio import load  # noqa: E402
from ancestral.v3.calls import prepare  # noqa: E402
from ancestral.v3.contours import split  # noqa: E402
from ancestral.v3.data import to_log  # noqa: E402
from v3_contours import clips  # noqa: E402

PARTS, CACHE = ("unlocked", "extra", "modern"), R / "data/v3/tracks.pkl"
OUT = R / "models/tracks.pt"


def one(job):
    """Tracks of every measured call of one clip."""
    rows, path, raw = job
    out = []
    W = rows[rows.kind == "whistle"]
    if len(W):
        seg = {(round(q["t"][0], 4), round(q["t"][-1], 4)): q for c in raw for q in split(c)}
        for r in W.itertuples():
            q = seg.get((round(r.start, 4), round(r.end, 4)))
            if q is not None:
                out.append((r.Index, whistle_tracks(q)))
    if (rows.kind == "pulsed").any():
        x, sr = prepare(*load(Path(path)))
        for r in rows[rows.kind == "pulsed"].itertuples():
            y = x[int(r.start * sr) : int(r.end * sr)]
            if sr >= 20000 and len(y) > 0.06 * sr:
                out.append((r.Index, pulsed_tracks(y, sr, r.pulse_rate_hz)))
    return out


def prepare_all():
    frames, jobs = [], []
    for part in PARTS:
        d = pd.read_parquet(R / f"data/v3/calls_{part}.parquet")
        d = d[d.kind != "noise"].assign(part=part)
        d.index = [f"{part}{i}" for i in range(len(d))]
        frames.append(d)
        path = clips(part).set_index("record_id").path
        with open(R / f"data/v3/raw_{part}.pkl", "rb") as f:
            raw = {r[0]: r[1] for r in pickle.load(f)}
        jobs += [(g, path[k], raw[k]) for k, g in d.groupby("record_id")]
    with ProcessPoolExecutor(6) as ex:
        T = dict(q for rs in ex.map(one, jobs, chunksize=16) for q in rs)
    d = pd.concat(frames)
    CACHE.write_bytes(pickle.dumps((d[d.index.isin(T)], T)))
    print(len(T), "of", len(d), "calls have tracks")


def train(kind, d, T, held, minutes, dev):
    d = d[d.kind == kind]
    X = np.stack([T[i] for i in d.index])
    C = np.stack([to_log(d[t], t) for t in COND[kind]], 1).astype(np.float32)
    va = d.session.isin(held).to_numpy()
    mean, std = X[~va].mean((0, 2), keepdims=True)[0], X[~va].std((0, 2), keepdims=True)[0] + 1e-3
    cm, cs = C[~va].mean(0), C[~va].std(0) + 1e-3
    X, C = torch.from_numpy((X - mean) / std).float().to(dev), torch.from_numpy((C - cm) / cs).to(dev)
    # Species count equally, and so do the tapes of a species.
    g = d.assign(n=1.0)[~va].groupby(["species", "session"]).n.sum()
    k = g.groupby("species").size()
    w = np.array([0.0 if v else 1 / (g[s, t] * k[s]) for s, t, v in zip(d.species, d.session, va)])
    w = torch.from_numpy(w / w.sum())
    torch.manual_seed(0)
    net = TrackNet(CHANNELS[kind], len(COND[kind])).to(dev)
    ema, opt = copy.deepcopy(net).eval().requires_grad_(False), torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)

    def loss(model, i, t, noise, m):
        a, b = (q[:, None, None] for q in schedule(t))
        return ((model(a * X[i] + b * noise, t, C[i], m) - (a * noise - b * X[i])) ** 2).mean()

    vi = torch.from_numpy(np.flatnonzero(va))
    gen = torch.Generator().manual_seed(1)
    vt, vn = torch.rand(len(vi), generator=gen).to(dev), torch.randn(len(vi), *X.shape[1:], generator=gen).to(dev)
    best, state, t0, step, log = np.inf, None, time.time(), 0, []
    while (el := (time.time() - t0) / 60 / minutes) < 1:
        for q in opt.param_groups:
            q["lr"] = 1e-3 * min(1, step / 200) * (0.5 + 0.5 * np.cos(np.pi * el))
        i = torch.multinomial(w, 128, replacement=True)
        # A trait is hidden one time in ten: published species lack some of them.
        m = (torch.rand(128, C.shape[1], device=dev) > 0.1).float()
        li = loss(net, i, torch.rand(128, device=dev), torch.randn(128, *X.shape[1:], device=dev), m)
        opt.zero_grad(set_to_none=True)
        li.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 0.002 if step > 500 else 0.02)
        step += 1
        if step % 250 == 0:
            with torch.no_grad():
                v = float(loss(ema, vi, vt, vn, torch.ones(len(vi), C.shape[1], device=dev)))
            log.append(v)
            if v < best:
                best, state = v, {a: b.cpu().clone() for a, b in ema.state_dict().items()}
    print(kind, len(d), "calls,", int(va.sum()), "held out,", step, "steps, held-out loss", round(best, 4), "last", round(log[-1], 4), flush=True)
    return {"state": state, "mean": torch.tensor(mean), "std": torch.tensor(std), "c_mean": torch.tensor(cm), "c_std": torch.tensor(cs), "loss": best,
            "held_out": sorted(set(d.session[va])), "calls": int((~va).sum()), "tapes": int(d.session[~va].nunique())}  # fmt: skip


def held_out() -> set:
    k = torch.load(VOICE_MODEL, map_location="cpu", weights_only=True)
    s = pd.read_parquet(R / "data/metadata/catalog.parquet").set_index("record_id").session
    rng = np.random.default_rng(0)
    modern = sorted(clips("modern").session.unique())  # new tapes: one day in eight
    return set(s.reindex(k["held_out"]).dropna()) | set(rng.choice(modern, max(1, len(modern) // 8), replace=False))


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 3
    if not CACHE.exists():
        prepare_all()
    d, T = pickle.loads(CACHE.read_bytes())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {k: train(k, d, T, held_out(), minutes, dev) for k in COND}
    torch.save(out, OUT)
