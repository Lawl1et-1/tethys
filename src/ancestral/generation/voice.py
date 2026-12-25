"""Turn reconstructed characteristics into a hypothetical sound.

Procedure: draw many spectrograms from the conditional model, shape each one's
average spectrum towards the reconstructed profile, measure the resulting audio
with the same feature extractor used on real recordings, and keep the draws
closest to the reconstruction in units of its own uncertainty.
"""
from __future__ import annotations

import numpy as np
import torch

from ancestral.acoustic_features.features import SCALARS, band_centres, extract, to_model_space
from ancestral.config import VOICE_MODEL
from ancestral.generation import mel
from ancestral.generation.model import Denoiser

MAX_GAIN_DB = 12.0


class VoiceModel:
    def __init__(self, path=VOICE_MODEL):
        k = torch.load(path, map_location="cpu", weights_only=True)
        self.meta = k
        self.net = Denoiser(k["cond"]).eval()
        self.net.load_state_dict(k["state"])
        self.draws = 32 if torch.cuda.is_available() else 8  # a CPU gets fewer candidates, not worse ones

    def _sample(self, c: torch.Tensor, seed: int) -> np.ndarray:
        size = (mel.N_MELS, mel.FRAMES)
        out = []
        for j in range(0, len(c), 8):
            for dev in ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",):
                try:
                    g = torch.Generator().manual_seed(seed + j)
                    out.append(self.net.to(dev).sample(c[j : j + 8].to(dev), size, 30, generator=g).cpu())
                    break
                except torch.cuda.OutOfMemoryError:  # another program holds the GPU
                    torch.cuda.empty_cache()
        self.net.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return torch.cat(out)[:, 0].numpy()

    def condition(self, scalars: np.ndarray, embedding: np.ndarray) -> np.ndarray:
        k = self.meta
        s = (scalars - k["s_mean"].numpy()) / k["s_std"].numpy()
        e = (embedding / np.linalg.norm(embedding) - k["e_mean"].numpy()) @ k["e_axes"].numpy().T / k["e_std"].numpy()
        return np.clip(np.concatenate([s, e]), -3, 3).astype(np.float32)

    @torch.no_grad()
    def generate(self, scalars, sd, profile, embedding, cfg: dict, draws: int | None = None, keep: int = 3, seed: int = 0) -> list[dict]:
        c = torch.from_numpy(self.condition(scalars, embedding))[None].repeat(draws or self.draws, 1)
        imgs = [mel.despeckle(im) for im in self._sample(c, seed)]
        target = np.interp(np.log(mel.mel_centres()), np.log(band_centres(cfg)), np.nan_to_num(profile, nan=-60.0))
        out = []
        for i, im in enumerate(imgs):
            db = (im - 1) * mel.RANGE_DB
            now = 10 * np.log10((10 ** (db / 10)).mean(1) + 1e-9)
            gain = np.clip((target - target.max()) - (now - now.max()), -MAX_GAIN_DB, MAX_GAIN_DB)
            gain = np.convolve(np.pad(gain, 4, mode="edge"), np.ones(9) / 9, "valid")
            lit = im > 0.05
            shaped = np.where(lit, db + gain[:, None], -mel.RANGE_DB)
            shaped = np.clip((shaped - shaped.max()) / mel.RANGE_DB + 1, 0, 1)
            y = mel.to_audio(shaped, seed=seed + i, iterations=40)
            got = np.array([to_model_space(k, max(v, 1e-3)) for k, v in extract(y, mel.SR, cfg)["scalars"].items()])
            dev = (got - scalars) / sd
            out.append({"image": shaped, "achieved": got, "deviation": dev, "misfit": float(np.sqrt(np.nanmean(dev**2))), "seed": seed + i})
        out.sort(key=lambda o: o["misfit"])
        for o in out[:keep]:
            o["audio"] = mel.to_audio(o["image"], iterations=120, seed=o["seed"])
        return out[:keep]


assert len(SCALARS) == 11  # the checkpoint layout depends on this
