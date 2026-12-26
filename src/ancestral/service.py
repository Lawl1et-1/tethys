"""Everything the API can do, independent of HTTP."""
from __future__ import annotations

import base64
import io
import json
import logging
import threading
from functools import cached_property, lru_cache

import numpy as np
import pandas as pd
import soundfile as sf

from ancestral.acoustic_features.features import SCALARS, band_centres, from_model_space
from ancestral.config import EXPERIMENTS, METADATA, RAW, ROOT, VOICE_MODEL, load_config
from ancestral.dataset import CALLS, Evidence
from ancestral.generation import mel
from ancestral.generation.worker import Cancelled
from ancestral.phylogeny.tree import Phylogeny
from ancestral.preprocessing.audio import load, resample, segment, spectrogram
from ancestral.reconstruction.methods import METHODS, STATISTICAL, interval, reconstruct
from ancestral.v3 import serve as v3
from ancestral.validation.holdout import ALL_METHODS, _mean, predict_hidden, score

MODEL_LABELS = {"clap": "CLAP", "ast": "AST", "beats_bio": "BEATs-bio (heard these recordings in training)", "beats": "BEATs"}

# The archive's own labels run words together ("Short-Finned(Pacific)PilotWhale").
COMMON_NAMES = {
    "Balaena mysticetus": "Bowhead whale", "Balaenoptera acutorostrata": "Minke whale", "Balaenoptera physalus": "Fin whale",
    "Delphinapterus leucas": "Beluga", "Delphinus delphis": "Common dolphin", "Eschrichtius robustus": "Gray whale",
    "Eubalaena australis": "Southern right whale", "Eubalaena glacialis": "North Atlantic right whale",
    "Globicephala macrorhynchus": "Short-finned pilot whale", "Globicephala melas": "Long-finned pilot whale", "Grampus griseus": "Risso's dolphin",
    "Inia geoffrensis": "Amazon river dolphin", "Lagenodelphis hosei": "Fraser's dolphin", "Lagenorhynchus acutus": "Atlantic white-sided dolphin",
    "Lagenorhynchus albirostris": "White-beaked dolphin", "Megaptera novaeangliae": "Humpback whale", "Monodon monoceros": "Narwhal", "Orcinus orca": "Killer whale",
    "Peponocephala electra": "Melon-headed whale", "Phocoena phocoena": "Harbour porpoise", "Physeter catodon": "Sperm whale", "Pseudorca crassidens": "False killer whale",
    "Stenella attenuata": "Pantropical spotted dolphin", "Stenella coeruleoalba": "Striped dolphin", "Stenella frontalis": "Atlantic spotted dolphin",
    "Stenella longirostris": "Spinner dolphin", "Steno bredanensis": "Rough-toothed dolphin", "Tursiops truncatus": "Bottlenose dolphin",
}  # fmt: skip


class Unavailable(Exception):
    """Something the user asked for cannot be done honestly; says why."""


def clean(v):
    """JSON-safe numbers: NaN becomes null, never a made-up value."""
    if isinstance(v, np.ndarray) and v.ndim == 0:
        v = v.item()
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 5) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return None if v is pd.NaT else v


def image(a: np.ndarray) -> dict:
    """0..1 array [rows low->high frequency, columns] as base64 bytes."""
    b = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return {"rows": b.shape[0], "cols": b.shape[1], "data": base64.b64encode(b.tobytes()).decode()}


def envelope(x: np.ndarray, n: int = 600) -> list[float]:
    k = max(1, len(x) // n)
    y = np.abs(x[: len(x) // k * k]).reshape(-1, k).max(1)
    return clean(y / (y.max() + 1e-12))


class Service:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.tree = Phylogeny.from_json(ROOT / self.cfg["reconstruction"]["tree"])
        self.tree_meta = json.loads((ROOT / self.cfg["reconstruction"]["tree"]).read_text("utf8"))["meta"]
        self._voice_lock = threading.Lock()
        r = self.cfg["reconstruction"]
        if r.get("version", 1) not in (1, 3):
            raise ValueError(f"reconstruction.version must be 1 or 3, not {r['version']!r}")
        if r.get("version", 1) == 3 and not v3.available():
            logging.getLogger("uvicorn.error").warning("The results of version 3 are missing, so version 1 is used.")
        self.v3 = v3.Ancestors(r.get("toothed_model", "auto")) if r.get("version", 1) == 3 and v3.available() else None

    @cached_property
    def ev(self) -> Evidence:
        try:
            return Evidence()
        except FileNotFoundError as e:
            raise Unavailable("No processed recordings yet. Run scripts/download_audio.py, then scripts/process_audio.py.") from e

    @cached_property
    def common(self) -> dict[str, str]:
        d = self.ev.rec.groupby("species").common_name.first()
        return {s: COMMON_NAMES.get(s, str(n).replace("_", " ")) for s, n in d.items()}

    @lru_cache(64)
    def traits(self, model: str | None, call: str = "all"):
        self._check(model, call)
        return self.ev.traits(model, call)

    def _check(self, model, call):
        if model is not None and model not in self.ev.models:
            raise Unavailable(f"Embeddings for {model!r} have not been computed. Available: {', '.join(self.ev.models) or 'none'}.")
        if call not in CALLS:
            raise ValueError(f"unknown call type {call!r}")

    # -- overview -----------------------------------------------------------
    def status(self) -> dict:
        r, a = self.ev.rec, self.ev.all
        g = r.groupby("species")
        return clean({
            "recordings": len(r), "species": int(r.species.nunique()), "tapes": int(r.session.nunique()),
            "archive_recordings": len(pd.read_parquet(METADATA / "catalog.parquet", columns=["record_id"])) if (METADATA / "catalog.parquet").exists() else None,
            "rejected": a.status[a.status != "ok"].value_counts().to_dict(),
            "source": self.cfg["source"], "tree": self.tree_meta,
            "models": [{"key": m, "label": MODEL_LABELS.get(m, m)} for m in self.ev.models],
            "methods": METHODS, "features": {k: {"label": v[0], "unit": v[1]} for k, v in SCALARS.items()},
            "bands": band_centres(self.cfg["features"]),
            "generation": self.generation_status(),
            "ancestor_version": 3 if self.v3 else 1, "ancestor_models": self.v3.models() if self.v3 else [], "traits": v3.TRAITS,
            "per_species": [{"species": s, "common_name": self.common[s], "recordings": len(x), "tapes": x.session.nunique(),
                             "whistle": int(x.whistle.sum()), "pulsed": int(x.pulsed.sum()), "baleen_call": int(x.baleen_call.sum()),
                             "median_rate": float(x.q_sample_rate.median()),
                             "years": [int(y) for y in (x.date.dropna().str[:4].min(), x.date.dropna().str[:4].max())] if x.date.notna().any() else None}
                            for s, x in g],
        })  # fmt: skip

    def tree_view(self) -> dict:
        have = set(self.ev.rec.species)
        nodes = []
        for i, n in self.tree.nodes.items():
            desc = self.tree.descendants(i) if not n.is_tip else [n.species]
            nodes.append({"id": i, "parent": n.parent, "age": n.age, "species": n.species, "name": n.name,
                          "common_name": self.common.get(n.species), "sampled": sum(s in have for s in desc), "total": len(desc),
                          "reconstruct": self.node_block(i) is None, "blocked": self.node_block(i), "calls": self.calls_for(i), "used": bool(self.v3 and n.species in self.v3.used)})  # fmt: skip
        return clean({"meta": self.tree_meta, "nodes": nodes})

    # -- recordings ---------------------------------------------------------
    def recording(self, rid: str) -> pd.Series:
        m = self.ev.rec[self.ev.rec.record_id == rid]
        if m.empty:
            raise KeyError(f"no recording {rid!r}")
        return m.iloc[0]

    def recordings(self, species: str | None, call: str | None) -> list[dict]:
        r = self.ev.rec
        if species:
            r = r[r.species == species]
        if call and call != "all":
            r = r[r[call]]
        cols = ["record_id", "session", "species", "call_type", "note", "date", "location", "lat", "lon", "q_duration", "q_sample_rate", "q_snr_db", *SCALARS]
        return [clean(x) for x in r[cols].astype(object).where(r[cols].notna(), None).to_dict("records")]

    def audio(self, rid: str, speed: float = 1.0) -> bytes:
        """Browser-playable WAV. speed > 1 raises pitch, to make infrasound audible."""
        self.recording(rid)
        x, sr = load(RAW / f"{rid}.wav")
        rate = int(np.clip(sr * speed, 1000, 400000))
        y = resample(x[: int(60 * sr)], rate, 48000)
        return self.wav(y / (np.abs(y).max() + 1e-9) * 0.8, 48000)

    @staticmethod
    def wav(y: np.ndarray, sr: int) -> bytes:
        b = io.BytesIO()
        sf.write(b, y, sr, format="WAV", subtype="PCM_16")
        return b.getvalue()

    @lru_cache(128)
    def recording_view(self, rid: str) -> dict:
        x, sr = load(RAW / f"{rid}.wav")
        x = x[: int(60 * sr)]
        lo, hi = max(10.0, sr / 2000), min(0.5 * sr, 24000)
        f, t, p = spectrogram(x, sr, max(0.023, 256 / sr), hop_s=max(len(x) / sr / 500, 0.002))
        grid = np.linspace(0, hi, 160)
        db = 10 * np.log10(p + 1e-14)
        db -= np.percentile(db, 30, axis=1, keepdims=True)
        im = np.stack([np.interp(grid, f, c) for c in db.T], 1)
        top = np.percentile(im, 99.7)
        r = self.recording(rid)
        return clean({"record_id": rid, "duration": len(x) / sr, "sample_rate": sr, "fmin": 0.0, "fmax": hi, "lowest": lo, "waveform": envelope(x),
                      "spectrogram": image(im / max(top, 1e-6)), "profile": np.asarray(r.profile, float),
                      "scalars": {k: r[k] for k in SCALARS}})  # fmt: skip

    @lru_cache(16)
    def species_view(self, species: str) -> dict:
        r = self.ev.rec[self.ev.rec.species == species]
        if r.empty:
            raise KeyError(f"no recordings of {species!r}")
        i = r.index.to_numpy()
        S = self.ev.S[i]
        t = self.traits(None)
        k = t.species.index(species)
        return clean({"species": species, "common_name": self.common[species], "recordings": len(r), "tapes": r.session.nunique(),
                      "call_types": r.call_type.fillna("not noted").value_counts().to_dict(),
                      "scalars": {n: {"mean": from_model_space(n, t.scalars[k, j]), "p10": from_model_space(n, np.nanpercentile(S[:, j], 10)),
                                      "p90": from_model_space(n, np.nanpercentile(S[:, j], 90))} for j, n in enumerate(SCALARS)},
                      "profile": t.profile[k]})  # fmt: skip

    @lru_cache(8)
    def embedding_map(self, model: str) -> dict:
        self._check(model, "all")
        E = self.ev.E[model]
        c = E.mean(0)
        _, s, vt = np.linalg.svd(E - c, full_matrices=False)
        xy = (E - c) @ vt[:2].T
        t = self.traits(model)
        A = t.embedding - t.embedding.mean(0)
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        r = self.ev.rec
        return clean({"model": model, "explained": (s[:2] ** 2 / (s**2).sum()),
                      "points": [{"id": a, "species": b, "x": float(p[0]), "y": float(p[1])} for a, b, p in zip(r.record_id, r.species, xy)],
                      "species": t.species, "similarity": A @ A.T})  # fmt: skip

    # -- reconstruction -----------------------------------------------------
    def node_block(self, node: str) -> str | None:
        """Why this node cannot be reconstructed, or None."""
        if node not in self.tree.nodes:
            raise KeyError(f"no node {node!r}")
        if self.tree.nodes[node].is_tip:
            return "This is a living species. Its real recordings are in the Acoustic Lab."
        if self.v3 and any((self.tree.nodes[i].name or "").startswith("Mysticeti") for i in self.tree.path_to_root(node)):
            return v3.BALEEN
        if not self.calls_for(node):
            if self.tree.nodes[node].parent is None:
                return "Baleen whales call with the larynx and toothed whales with nasal lips. A single voice for their common ancestor would average two different instruments, so none is given."
            if self.v3:
                return v3.ONE_SIDE if any((self.tree.nodes[i].name or "").startswith("Delphinidae") for i in self.tree.path_to_root(node)) else v3.OUTSIDE
            return "Whistles and pulsed calls are reconstructed for oceanic dolphin ancestors only, and baleen calls for baleen whale ancestors only. Outside those groups too few living species make the same kind of sound."
        if self.v3:
            return None  # evidence on both sides of the split was required when the estimates were made
        have = set(self.ev.rec.species)
        sides = [sum(s in have for s in self.tree.descendants(c)) for c in self.tree.nodes[node].children]
        if sum(x > 0 for x in sides) < 2:
            return "Recordings exist on only one side of this split, so the data cannot place this ancestor."
        return None

    def calls_for(self, node: str) -> tuple[str, ...]:
        """Call types that can be reconstructed here. The first is the default."""
        if self.v3:
            return self.v3.calls_for(node)
        for i in self.tree.path_to_root(node):
            name = self.tree.nodes[i].name or ""
            if name.startswith("Delphinidae"):
                return ("whistle", "pulsed")
            if name.startswith("Mysticeti"):
                return ("baleen_call",)
        return ()

    def pick_call(self, node: str, call: str) -> str:
        if why := self.node_block(node):
            raise Unavailable(why)
        ok = self.calls_for(node)
        if call == "all":
            return ok[0]
        if call not in ok:
            if self.v3:
                raise Unavailable("Toothed whales do not make baleen calls. Choose whistles or pulsed calls." if call == "baleen_call" else f"This ancestor has no estimate for {v3.CALLS.get(call, call)}. {v3.ONE_SIDE}")
            raise Unavailable("Baleen whales are compared on baleen calls only." if ok == ("baleen_call",) else "Oceanic dolphins are compared on whistles or pulsed calls only.")
        return call

    @cached_property
    def published(self) -> dict:
        return json.loads((ROOT / "data/reference/southall2019.json").read_text("utf8"))

    def clicks(self, node: str) -> dict:
        """Click frequencies from the literature. These recordings cannot hold most clicks."""
        p = self.published["species"]
        rows = [{"species": s, "low": p[s][1][0] * 1000, "high": p[s][1][1] * 1000} for s in self.tree.descendants(node) if s in p and p[s][1]]
        return {"source": self.published["source"], "species": rows}

    def reconstruct(self, node: str, method: str, model: str, call: str = "all", progress=lambda *_: None) -> dict:
        call = self.pick_call(node, call)
        if self.v3:
            return self.estimate(node, method, call, progress)
        method = self.first_version(method)
        progress("Averaging living species, one vote per tape")
        t = self.traits(model, call)
        if len(t.species) < 5:
            raise Unavailable("Fewer than five species have enough recordings of this call type.")
        progress("Reconstructing acoustic features")
        s = reconstruct(self.tree, t.species, t.scalars, node, method, observed_tip=True)
        progress("Reconstructing the spectral profile")
        p = reconstruct(self.tree, t.species, t.profile, node, method, observed_tip=True)
        progress("Reconstructing the embedding")
        e = reconstruct(self.tree, t.species, t.embedding, node, method, pooled=True)
        n, desc = self.tree.nodes[node], self.tree.descendants(node)
        # Yardstick: how much living species of the same suborder differ. Using
        # all cetaceans would make every estimate look informative.
        group, peers = self.peers(node, t.species)
        spread = np.nanstd(t.scalars[peers], axis=0, ddof=1)
        lo, hi = interval(s) if s.sd is not None else (s.mean * np.nan,) * 2
        plo, phi = interval(p) if p.sd is not None else (p.mean * np.nan,) * 2
        inside = [i for i, x in enumerate(t.species) if x in desc]
        feats = {}
        for j, k in enumerate(SCALARS):
            ratio = s.sd[j] / spread[j] if s.sd is not None else None
            feats[k] = {"value": from_model_space(k, s.mean[j]), "low": from_model_space(k, lo[j]), "high": from_model_space(k, hi[j]),
                        "parameter": s.parameter[j] if s.parameter is not None else None,
                        "confidence": None if ratio is None else "constrained" if ratio < 0.6 else "weak" if ratio < 0.95 else "unconstrained",
                        "sd_ratio": ratio,
                        "living": [{"species": t.species[i], "value": from_model_space(k, t.scalars[i, j])} for i in inside]}  # fmt: skip
        c = t.embedding.mean(0)
        v, A = e.mean - c, t.embedding - c
        near = A @ v / (np.linalg.norm(A, axis=1) * max(np.linalg.norm(v), 1e-9))
        order = np.argsort(-near)
        return clean({"node": node, "name": n.name, "age": n.age, "method": method, "method_label": METHODS[method], "model": model, "call": call,
                      "descendants": desc, "peer_group": group, "evidence_species": [t.species[i] for i in inside], "features": feats,
                      "profile": {"mean": p.mean, "low": plo, "high": phi},
                      "weights": sorted([{"species": a, "weight": float(w), "descendant": a in desc} for a, w in zip(t.species, s.weights)], key=lambda q: -abs(q["weight"])),
                      "embedding": {"dimensions": len(e.mean), "strength": float(np.linalg.norm(v) / np.mean(np.linalg.norm(A, axis=1))),
                                    "nearest": [{"species": t.species[i], "similarity": near[i]} for i in order[:6]] if method != "global" else []},
                      "clicks": self.clicks(node), "warnings": self.warnings(node, method)})  # fmt: skip

    def first_version(self, method: str) -> str:
        return self.cfg["reconstruction"]["default_method"] if method == "auto" else method

    def estimate(self, node: str, method: str, call: str, progress=lambda *_: None) -> dict:
        """Version 3: contour traits of one call type, estimated in advance."""
        known = {m["key"]: m for m in self.v3.models()}
        method = self.v3.live if method in METHODS or method == "auto" else method
        if method not in known:
            raise ValueError(f"unknown model {method!r}")
        progress("Reading the estimate made from all recordings")
        n, desc = self.tree.nodes[node], self.tree.descendants(node)
        ev = self.v3.evidence(call, desc)
        have = [e["species"] for e in ev if e["descendant"]]
        warn = [f"{len(have)} of {len(desc)} living descendants have usable values."] if len(have) < len(desc) else []
        return clean({"version": 3, "node": node, "name": n.name, "age": n.age, "method": method, "method_label": known[method]["label"], "live": known[method]["live"],
                      "call": call, "descendants": desc, "peer_group": "toothed whale", "evidence_species": have, "evidence": ev,
                      "features": self.v3.features(node, call, method, desc), "not_estimated": self.v3.not_estimated(call),
                      "clicks": self.clicks(node), "warnings": warn})  # fmt: skip

    def peers(self, node: str, species: list[str]) -> tuple[str, list[int]]:
        for i in self.tree.path_to_root(node):
            name = self.tree.nodes[i].name or ""
            if name.startswith(("Odontoceti", "Mysticeti")):
                inside = set(self.tree.descendants(i))
                return "toothed whale" if name.startswith("Odontoceti") else "baleen whale", [k for k, s in enumerate(species) if s in inside]
        return "whale or dolphin", list(range(len(species)))

    def warnings(self, node: str, method: str) -> list[str]:
        out = []
        n, desc = self.tree.nodes[node], self.tree.descendants(node)
        have = sum(s in set(self.ev.rec.species) for s in desc)
        if method not in STATISTICAL:
            out.append("This method has no model of evolution, so it cannot say how uncertain it is.")
        if have < len(desc):
            out.append(f"{have} of {len(desc)} living descendants have usable recordings.")
        return out

    # -- generation ---------------------------------------------------------
    @cached_property
    def voice(self):
        from ancestral.generation.voice import VoiceModel

        if not VOICE_MODEL.exists():
            raise Unavailable("The sound generator has not been trained. Run scripts/train_generator.py.")
        return VoiceModel()

    def generation_status(self) -> dict:
        if self.v3:
            ok = (ROOT / "models/tracks.pt").exists()
            return {"available": ok, "reason": None if ok else "The sound generator has not been trained. Run scripts/v3_train_tracks.py."}
        ok = VOICE_MODEL.exists() and "clap" in self.ev.models
        return {"available": ok, "reason": None if ok else "The sound generator has not been trained on this machine."}

    def generation_block(self, node: str) -> str | None:
        if why := self.node_block(node):
            return why
        if self.v3:
            return None
        if "whistle" not in self.calls_for(node):
            return "Sound is generated for oceanic dolphin ancestors only. Most baleen recordings here were digitised at rates too low to teach a generator what the voice sounds like."
        return None

    def generate(self, node: str, method: str, call: str = "all", seed: int = 0, progress=lambda *_: None) -> dict:
        if why := self.generation_block(node):
            raise Unavailable(why)
        if self.v3:
            call = self.pick_call(node, call)
            rec = self.estimate(node, method, call, progress)
            takes = self.v3.takes(node, call, rec["method"], seed, progress)
            return {"reconstruction": rec, "takes": takes, "mel_centres": clean(mel.mel_centres()), "label": "Hypothetical, generated by a model. Not a recording.",
                    "generator": {"draws": 32, "version": 3}}  # fmt: skip
        method = self.first_version(method)
        if method not in STATISTICAL:
            raise Unavailable("Generation needs an uncertainty estimate. Choose a statistical method.")
        call = self.pick_call(node, call)
        rec = self.reconstruct(node, method, "clap", call, progress)
        t = self.traits("clap", call)
        s = reconstruct(self.tree, t.species, t.scalars, node, method, observed_tip=True)
        p = reconstruct(self.tree, t.species, t.profile, node, method, observed_tip=True)
        e = reconstruct(self.tree, t.species, t.embedding, node, method, pooled=True)
        progress("Drawing candidate sounds and measuring each one")
        with self._voice_lock:
            takes = self.voice.generate(s.mean, s.sd, p.mean, e.mean, self.cfg["features"], seed=seed)
        progress("Preparing the three closest candidates")
        out = []
        for k in takes:
            a = {n: {"achieved": from_model_space(n, k["achieved"][j]), "target": from_model_space(n, s.mean[j]), "deviation_sd": k["deviation"][j]} for j, n in enumerate(SCALARS)}
            out.append({"audio": base64.b64encode(self.wav(k["audio"], mel.SR)).decode(), "duration": len(k["audio"]) / mel.SR,
                        "waveform": envelope(k["audio"], 400), "spectrogram": image(k["image"]), "misfit": k["misfit"], "features": a})  # fmt: skip
        return {"reconstruction": rec, "takes": clean(out), "mel_centres": clean(mel.mel_centres()),
                "label": "Hypothetical, generated by a model. Not a recording.",
                "generator": {"recordings": self.voice.meta["n_recordings"], "draws": self.voice.draws}}  # fmt: skip

    # -- validation ---------------------------------------------------------
    def validate(self, species: str, model: str, call: str = "all", progress=lambda *_: None) -> dict:
        self._check(model, call)
        if species not in self.traits(model, call).species:
            raise Unavailable(f"{species} has too few recordings of this call type to test.")
        methods = {}
        for m in ALL_METHODS:
            if getattr(progress, "cancelled", bool)():
                raise Cancelled
            progress(f"Predicting without {species}: {METHODS.get(m, 'Similar equipment (control)')}")
            r = predict_hidden(self.ev, self.tree, species, m, model, call)
            s = r["estimate"]["scalars"]
            lo, hi = interval(s) if not isinstance(s, np.ndarray) and s.sd is not None else (None, None)
            mean = _mean(s)
            methods[m] = {"label": METHODS.get(m, "Similar equipment (control)"), "score": score(r, species),
                          "features": {k: {"predicted": from_model_space(k, mean[j]), "actual": from_model_space(k, r["truth"]["scalars"][j]),
                                           "low": from_model_space(k, lo[j]) if lo is not None else None, "high": from_model_space(k, hi[j]) if hi is not None else None}
                                       for j, k in enumerate(SCALARS)},
                          "profile": _mean(r["estimate"]["profile"])}  # fmt: skip
        tip = self.tree.tip_of[species]
        ev = r["evidence"]
        near = sorted(ev.species, key=lambda s: self.tree.distance(self.tree.tip_of[s], tip))[:3]
        return clean({"species": species, "common_name": self.common[species], "model": model, "call": call, "methods": methods,
                      "actual_profile": r["truth"]["profile"], "evidence_species": len(ev.species),
                      "nearest": [{"species": s, "split_age": self.tree.distance(self.tree.tip_of[s], tip) / 2} for s in near]})  # fmt: skip

    def experiments(self) -> dict:
        """Stored outputs of scripts/run_validation.py, aggregated."""
        out: dict = {"loo": {}, "clade": {}, "ceiling": {}, "permutation": {}}
        out["v3"] = {k: json.loads(f.read_text("utf8")) for k, f in v3.FILES.items() if k != "ancestors" and f.exists()}
        if v3.available():
            out["v3"]["unselected"] = v3.unselected()
        cols = ["mae", "profile_rmse_db", "cosine", "rank", "cover_50", "cover_80", "cover_95"]
        for f in sorted(EXPERIMENTS.glob("*_*.*")):
            kind, _, model = f.stem.partition("_")
            if kind == "permutation":
                out[kind][model] = json.loads(f.read_text())
            elif kind == "ceiling":
                d = pd.read_csv(f)
                out[kind][model] = {"mae": d.mae.mean(), "cosine": d.cosine.mean(), "species": len(d)}
            elif kind == "clade":
                out[kind][model] = pd.read_csv(f).groupby("method")[cols].mean().to_dict("index")
            elif kind == "loo":
                d = pd.read_csv(f)
                res = {}
                for (scope, call), g in d.groupby(["scope", "call"]):
                    piv = g.pivot(index="species", columns="method", values="mae")
                    rng = np.random.default_rng(self.cfg["validation"]["seed"])
                    ix = rng.integers(0, len(piv), (self.cfg["validation"]["bootstrap"], len(piv)))
                    rows = {}
                    for m in piv:
                        ci = np.percentile(piv[m].to_numpy()[ix].mean(1), [2.5, 97.5])
                        rows[m] = {**g[g.method == m][cols].mean().to_dict(), "mae_ci": ci}
                        for rival in ("nearest", "global", "equipment"):  # paired over species
                            diff = (piv[m] - piv[rival]).to_numpy()
                            rows[m][f"vs_{rival}"] = diff.mean()
                            rows[m][f"vs_{rival}_ci"] = np.percentile(diff[ix].mean(1), [2.5, 97.5])
                    res[f"{scope}/{call}"] = {"species": len(piv), "methods": rows, "per_species": piv.reset_index().to_dict("records")}
                out[kind][model] = res
        return clean(out)
