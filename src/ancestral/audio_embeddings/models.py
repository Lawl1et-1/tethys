"""Pretrained audio encoders behind one interface: embed(list of clips) -> array."""
from __future__ import annotations

import numpy as np
import torch

from ancestral.preprocessing.audio import resample


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Clap:
    """General audio-language model. Sees up to 24 kHz."""

    key, label, sample_rate = "clap", "CLAP (laion/clap-htsat-unfused)", 48000

    def __init__(self):
        from transformers import ClapFeatureExtractor, ClapModel

        repo = "laion/clap-htsat-unfused"
        self.fx = ClapFeatureExtractor.from_pretrained(repo)
        self.model = ClapModel.from_pretrained(repo).eval().to(_device())

    @torch.no_grad()
    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        x = self.fx(clips, sampling_rate=self.sample_rate, return_tensors="pt").to(_device())
        e = self.model.get_audio_features(**x)
        e = getattr(e, "pooler_output", e)
        return e.float().cpu().numpy()


class Ast:
    """Audio Spectrogram Transformer, AudioSet. Sees up to 8 kHz only."""

    key, label, sample_rate = "ast", "AST (MIT, AudioSet)", 16000

    def __init__(self):
        from transformers import ASTFeatureExtractor, ASTModel

        repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
        self.fx = ASTFeatureExtractor.from_pretrained(repo)
        self.model = ASTModel.from_pretrained(repo).eval().to(_device())

    @torch.no_grad()
    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        x = self.fx([c if len(c) >= 400 else np.pad(c, (0, 400 - len(c))) for c in clips],
                    sampling_rate=self.sample_rate, return_tensors="pt").to(_device())  # fmt: skip
        return self.model(**x).pooler_output.float().cpu().numpy()


class BeatsBio:
    """BEATs fine-tuned on animal sound by Earth Species Project (optional: pip install avex)."""

    key, label, sample_rate = "beats_bio", "BEATs-bio (Earth Species Project)", 16000

    def __init__(self):
        import avex

        self.model = avex.load_model("esp_aves2_naturelm_audio_v1_beats", device=_device()).eval()

    @torch.no_grad()
    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        out = []
        for c in clips:  # variable length, so one at a time instead of padding
            c = np.pad(c, (0, max(0, 8000 - len(c))))
            out.append(self.model.batch_inference(torch.from_numpy(c)[None].to(_device())).mean(1)[0].float().cpu().numpy())
        return np.stack(out)


class BeatsAudioSet(BeatsBio):
    """Plain BEATs, trained on AudioSet only. Used for hidden-species tests, since
    BEATs-bio was trained on the Watkins archive itself.

    Weights: BEATs_iter3_plus_AS2M.pt, path in the BEATS_WEIGHTS variable.
    """

    key, label = "beats", "BEATs (AudioSet)"

    def __init__(self):
        import os

        from avex.models.beats.beats import BEATs, BEATsConfig

        ck = torch.load(os.environ["BEATS_WEIGHTS"], map_location="cpu", weights_only=True)
        known = BEATsConfig.model_fields
        net = BEATs(BEATsConfig(**{k: v for k, v in ck["cfg"].items() if k in known}))
        missing, _ = net.load_state_dict(ck["model"], strict=False)
        missing = [m for m in missing if not m.startswith("fbank")]
        if missing:
            raise RuntimeError(f"BEATs weights do not fit: {missing[:5]}")
        self.model = net.eval().to(_device())

    @torch.no_grad()
    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        out = []
        for c in clips:
            c = np.pad(c, (0, max(0, 8000 - len(c))))
            y = self.model.extract_features(torch.from_numpy(c)[None].to(_device()), feature_only=True)
            out.append((y[0] if isinstance(y, tuple) else y).mean(1)[0].float().cpu().numpy())
        return np.stack(out)


MODELS = {m.key: m for m in (Clap, Ast, BeatsBio, BeatsAudioSet)}


def embed_all(key: str, clips, batch: int = 8, progress=None) -> np.ndarray:
    """clips: iterable of (audio, sample_rate). Output rows are unit length."""
    model, out, buf, done = MODELS[key](), [], [], 0
    for x, sr in clips:
        y = resample(x, sr, model.sample_rate)
        buf.append((y / (np.abs(y).max() + 1e-9)).astype(np.float32))
        if len(buf) == batch:
            out.append(model.embed(buf))
            done += len(buf)
            buf = []
            if progress:
                progress(done)
    if buf:
        out.append(model.embed(buf))
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)
