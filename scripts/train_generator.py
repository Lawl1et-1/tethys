"""Train the conditional diffusion model on real toothed-whale recordings.

usage: python scripts/train_generator.py [minutes]
"""
import copy
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ancestral.config import RAW, ROOT, load_config  # noqa: E402
from ancestral.dataset import Evidence  # noqa: E402
from ancestral.generation import mel  # noqa: E402
from ancestral.generation.model import Denoiser, schedule  # noqa: E402
from ancestral.phylogeny.tree import Phylogeny  # noqa: E402
from ancestral.preprocessing.audio import load, resample  # noqa: E402

MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 30
PCS, BATCH, EMA = 8, 16, 0.999


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cfg = load_config()
    tree = Phylogeny.from_json(ROOT / cfg["reconstruction"]["tree"])
    toothed = set(tree.descendants(next(i for i, n in tree.nodes.items() if (n.name or "").startswith("Odontoceti"))))
    ev = Evidence()
    use = np.flatnonzero((ev.rec.species.isin(toothed) & (ev.rec.q_sample_rate >= 20000)).to_numpy())

    def prepare(i):
        x, sr = load(RAW / f"{ev.rec.record_id[i]}.wav")
        x = resample(x[: 20 * sr], sr, mel.SR)
        im = mel.clean(mel.to_mel(x))
        if im.shape[1] < mel.FRAMES:
            im = np.pad(im, ((0, 0), (0, mel.FRAMES - im.shape[1])))
        return torch.from_numpy(im), int((mel.mel_centres() < 0.45 * sr).sum())

    with ThreadPoolExecutor(4) as ex:
        imgs, tops = zip(*ex.map(prepare, use))
    S = ev.S[use]
    E = ev.E["clap"][use]
    s_mean, s_std = np.nanmean(S, 0), np.nanstd(S, 0) + 1e-6
    e_mean = E.mean(0)
    _, sv, vt = np.linalg.svd(E - e_mean, full_matrices=False)
    axes, e_std = vt[:PCS], sv[:PCS] / np.sqrt(len(E))
    C = np.concatenate([np.nan_to_num((S - s_mean) / s_std), (E - e_mean) @ axes.T / e_std], 1).clip(-3, 3).astype(np.float32)
    # Whole tapes go to validation, so the loss is not flattered by siblings.
    tapes = ev.rec.session.iloc[use].to_numpy()
    held = set(rng.choice(np.unique(tapes), len(np.unique(tapes)) // 8, replace=False))
    va = np.array([t in held for t in tapes])
    sp = ev.rec.species.iloc[use].to_numpy()
    n_sp = {s: ((sp == s) & ~va).sum() for s in set(sp)}
    w = np.array([0 if v else 1 / n_sp[s] for s, v in zip(sp, va)])  # species-balanced
    w /= w.sum()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Denoiser(C.shape[1]).to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
    print(f"{len(use)} recordings, {va.sum()} held out ({len(held)} tapes), {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters", flush=True)

    def crop(i, r):
        im = imgs[i]
        e = im.sum(0).cumsum(0)
        starts = r.integers(0, im.shape[1] - mel.FRAMES + 1, 6)  # prefer windows with sound
        st = max(starts, key=lambda s: float(e[s + mel.FRAMES - 1] - e[s]))
        return im[:, st : st + mel.FRAMES]

    def batch(ix, r):
        x = torch.stack([crop(i, r) for i in ix])[:, None].to(dev) * 2 - 1
        m = torch.stack([(torch.arange(mel.N_MELS) < tops[i]).float() for i in ix])[:, None, :, None].to(dev)
        return x, m, torch.from_numpy(C[ix]).to(dev)

    def loss(model, x, m, c, t, noise, keep=None):
        a, b = (q[:, None, None, None] for q in schedule(t))
        v = model(a * x + b * noise, t, c, keep)
        d = (v - (a * noise - b * x)) ** 2 * m  # bands the recorder could not capture do not count
        return (d.mean((1, 2, 3)) / m.mean((1, 2, 3))).mean()

    vi = np.flatnonzero(va)
    t0, step, history, run = time.time(), 0, [], []
    total = MINUTES * 60
    while (el := time.time() - t0) < total:
        for g in opt.param_groups:
            g["lr"] = 3e-4 * min(1, (step + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * el / total)))
        x, m, c = batch(rng.choice(len(use), BATCH, p=w), rng)
        keep = (torch.rand(len(x), 1, device=dev) > 0.12).float()
        q = loss(net, x, m, c + 0.1 * torch.randn_like(c), torch.rand(len(x), device=dev), torch.randn_like(x), keep)
        q.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        step += 1
        run.append(float(q.detach()))
        with torch.no_grad():
            d = min(EMA, step / (step + 20))
            for p, o in zip(ema.parameters(), net.parameters()):
                p.lerp_(o, 1 - d)
        if step % 500 == 0:
            g = torch.Generator().manual_seed(1)
            with torch.no_grad():
                v = []
                for j in range(0, len(vi), BATCH):
                    x, m, c = batch(vi[j : j + BATCH], np.random.default_rng(5))
                    v.append(float(loss(ema, x, m, c, torch.rand(len(x), generator=g).to(dev), torch.randn(x.shape, generator=g).to(dev))))
            history.append((step, float(np.mean(run)), float(np.mean(v))))
            run = []
            print("step %d train %.4f held-out %.4f" % history[-1], f"{el:.0f}s", flush=True)
    state = {a: b.detach().cpu().clone() for a, b in ema.state_dict().items()}
    f = lambda a: torch.from_numpy(np.asarray(a, np.float32))  # noqa: E731
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"state": state, "cond": C.shape[1], "s_mean": f(s_mean), "s_std": f(s_std), "e_mean": f(e_mean),
                "e_axes": f(axes), "e_std": f(e_std), "history": history, "steps": step, "n_recordings": int((~va).sum()),
                "trained_on": ev.rec.record_id.iloc[use[~va]].tolist(), "held_out": ev.rec.record_id.iloc[use[va]].tolist()}, ROOT / "models/voice.pt")  # fmt: skip


if __name__ == "__main__":
    main()
