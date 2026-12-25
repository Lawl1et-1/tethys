"""Test the sound generator on tapes it never trained on.

1. Control: ask for the features of a held-out recording. Is the result closer
   to them than to those of another recording?
2. Copying: is a generated image closer to a training image than an unseen real
   recording is?

Writes experiments/generator.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ancestral.acoustic_features.features import SCALARS, extract, to_model_space  # noqa: E402
from ancestral.config import EXPERIMENTS, RAW, load_config  # noqa: E402
from ancestral.dataset import Evidence  # noqa: E402
from ancestral.generation import mel  # noqa: E402
from ancestral.generation.voice import VoiceModel  # noqa: E402
from ancestral.preprocessing.audio import load, resample, segment  # noqa: E402

N = 48


def images(ev, ids):
    """The loudest window of each recording, prepared as in training."""
    out = []
    for i in ids:
        x, sr = load(RAW / f"{ev.rec.record_id[i]}.wav")
        im = mel.despeckle(mel.to_mel(resample(segment(x, sr, mel.FRAMES * mel.HOP / mel.SR), sr, mel.SR)))[:, : mel.FRAMES]
        out.append(np.pad(im, ((0, 0), (0, mel.FRAMES - im.shape[1]))))
    return np.stack(out)


def nearest(a, b):
    """Highest correlation of each image in a with any in b, over time shifts."""

    def spec(x):
        x = torch.nn.functional.avg_pool2d(torch.from_numpy(x)[:, None], 2)[:, 0]
        x = x - x.mean((1, 2), keepdim=True)
        x = x / (x.norm(dim=(1, 2), keepdim=True) + 1e-9)
        return torch.fft.rfft(x, n=128, dim=2)

    A, B = spec(a), spec(b)
    return np.array([float(torch.fft.irfft((q.conj()[None] * B).sum(1), n=128, dim=1).max()) for q in A])


def main():
    voice, ev, cfg = VoiceModel(), Evidence(), load_config()["features"]
    pos = {r: i for i, r in enumerate(ev.rec.record_id)}
    rng = np.random.default_rng(0)
    held = np.array([pos[r] for r in voice.meta["held_out"]])
    held = rng.choice(held, min(N, len(held)), replace=False)
    train = np.array([pos[r] for r in voice.meta["trained_on"]])
    c = torch.from_numpy(np.stack([voice.condition(np.where(np.isfinite(ev.S[i]), ev.S[i], voice.meta["s_mean"].numpy()), ev.E["clap"][i]) for i in held]))
    gen = np.stack([mel.despeckle(im) for im in voice._sample(c, 0)])
    got = np.array([[to_model_space(k, max(v, 1e-3)) for k, v in extract(mel.to_audio(im, 40), mel.SR, cfg)["scalars"].items()] for im in gen])
    z = lambda x: (x - voice.meta["s_mean"].numpy()) / voice.meta["s_std"].numpy()  # noqa: E731
    want, have = z(ev.S[held]), z(got)
    right = np.nanmean(np.abs(have - want))
    wrong = np.array([np.nanmean(np.abs(have - want[rng.permutation(len(held))])) for _ in range(200)])
    T = images(ev, train)
    g, r = nearest(gen, T), nearest(images(ev, held), T)
    out = {
        "held_out_recordings": len(held),
        "feature_error": float(right), "feature_error_shuffled": float(wrong.mean()), "p": float((1 + (wrong <= right).sum()) / 201),
        "correlation": {k: float(np.corrcoef(have[ok, j], want[ok, j])[0, 1]) for j, k in enumerate(SCALARS) for ok in [np.isfinite(have[:, j]) & np.isfinite(want[:, j])]},
        "bias_sd": {k: float(np.nanmean(have[:, j] - want[:, j])) for j, k in enumerate(SCALARS)},
        "nearest_training_similarity": {"generated": float(np.median(g)), "generated_max": float(g.max()), "unseen_real": float(np.median(r)), "unseen_real_max": float(r.max())},
    }  # fmt: skip
    (EXPERIMENTS / "generator.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
