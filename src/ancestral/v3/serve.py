"""What the app shows for ancestors since version 3.

The estimates are computed once by scripts/v3_ancestors.py, so this only reads them.
"""
from __future__ import annotations

import base64
import json
import threading
from functools import cache, cached_property

import numpy as np
import pandas as pd

from ancestral.config import ROOT
from ancestral.v3.data import natural

FILES = {k: ROOT / f"results/v3/{k}.json" for k in ("ancestors", "final", "selection", "generator", "setup", "simulation", "speed")}
TRAITS = {
    "min_hz": {"label": "Lowest frequency", "unit": "Hz"}, "max_hz": {"label": "Highest frequency", "unit": "Hz"}, "start_hz": {"label": "Start frequency", "unit": "Hz"},
    "end_hz": {"label": "End frequency", "unit": "Hz"}, "range_hz": {"label": "Frequency range", "unit": "Hz"}, "duration_s": {"label": "Duration", "unit": "s"},
    "inflections": {"label": "Turns in pitch", "unit": ""}, "pulse_rate_hz": {"label": "Pulses per second", "unit": "/s"}, "peak_hz": {"label": "Loudest frequency", "unit": "Hz"},
}  # fmt: skip
SOURCES = ("Watkins tapes", "modern recordings", "published studies")
BALEEN = (
    "Baleen ancestors are no longer estimated. Only seven baleen species have usable recordings here, and in the tests the family tree "
    "predicted a hidden baleen whale no better than the average of the others, while the recorder alone did better than both. "
    "Such an estimate would describe tape recorders, not whales. The real recordings are still in the Acoustic lab."
)
ONE_SIDE = "Living species with usable values exist on only one side of this split, so the data cannot place the ancestor."
OUTSIDE = "Whistles and pulsed calls are estimated for oceanic dolphin ancestors only. Outside that group too few living species make the same kind of sound."
CALLS = {"whistle": "whistles", "pulsed": "pulsed calls", "baleen_call": "baleen calls"}
Z80 = 1.2816


def available() -> bool:
    return FILES["ancestors"].exists() and FILES["final"].exists()


@cache
def unselected() -> dict:
    """The other candidates on the locked tapes, against the old method. For information only:
    the winner was named before the test, and nothing may be picked from this."""
    from ancestral.v3.score import CANDIDATES, paired, per_species

    M = per_species(pd.read_csv(ROOT / "results/v3/final_errors.csv"))
    win = json.loads(FILES["final"].read_text("utf8"))["winner"]
    return {c: paired(M[c], M.old) for c in CANDIDATES if c not in ("old", win)}


class Ancestors:
    def __init__(self, choice: str = "auto"):
        self._lock, self._worker = threading.Lock(), None
        self.data = json.loads(FILES["ancestors"].read_text("utf8"))
        self.final = json.loads(FILES["final"].read_text("utf8"))
        # The rule fixed before the test: the new model is used only if it won outright.
        self.live = self.final["used_in_app"] if choice == "auto" else choice
        if self.live not in self.data["models"]:
            raise ValueError(f"toothed_model {self.live!r} has no estimates. Choose from {', '.join(self.data['models'])}.")

    def models(self) -> list[dict]:
        order = sorted(self.data["models"], key=lambda k: (k != self.live, k == "mean"))
        return [{"key": k, "label": self.data["models"][k], "live": k == self.live} for k in order]

    def calls_for(self, node: str) -> tuple[str, ...]:
        return tuple(k for k, v in self.data["calls"].items() if node in v["nodes"])

    def features(self, node: str, call: str, model: str, descendants: list[str]) -> dict:
        c = self.data["calls"][call]
        out = {}
        for t, (m, sd) in zip(c["traits"], c["nodes"][node][model]):
            ratio = sd / c["spread"][t]
            out[t] = {"value": float(natural(m, t)), "low": float(natural(m - Z80 * sd, t)), "high": float(natural(m + Z80 * sd, t)), "sd_ratio": ratio,
                      "confidence": "constrained" if ratio < 0.6 else "weak" if ratio < 0.95 else "unconstrained",
                      "living": [{"species": s, "value": float(natural(v[t], t))} for s, v in c["living"].items() if s in descendants and t in v]}  # fmt: skip
        return out

    def evidence(self, call: str, descendants: list[str]) -> list[dict]:
        L = self.data["calls"][call]["living"]
        rows = [{"species": s, "units": v["units"], "descendant": s in descendants, "sources": [SOURCES[i] for i in v["sources"]]} for s, v in L.items()]
        return sorted(rows, key=lambda r: (not r["descendant"], -r["units"]))

    def not_estimated(self, call: str) -> dict:
        return {t: float(natural(v, t)) for t, v in self.data["calls"][call]["not_estimated"].items()}

    # -- sound ---------------------------------------------------------------
    @property
    def worker(self):
        """The generator process. A new one replaces it if it died."""
        from ancestral.generation.worker import Worker

        with self._lock:
            if self._worker is None or self._worker.dead:
                self._worker = Worker()
            return self._worker

    def close(self):
        if self._worker:
            self._worker.close()

    @cached_property
    def used(self) -> set[str]:
        """Living species whose values feed the estimates, with or without recordings here."""
        return {s for c in self.data["calls"].values() for s in c["living"]}

    def takes(self, node: str, call: str, model: str, seed: int, progress) -> list[dict]:
        """Three generated calls, closest first."""
        from ancestral.generation import mel
        from ancestral.preprocessing.audio import resample
        from ancestral.service import Service, clean, envelope, image

        c = self.data["calls"][call]
        e = np.array(c["nodes"][node][model])
        q = {"kind": call, "traits": c["traits"], "mean": e[:, 0].tolist(), "sd": e[:, 1].tolist(), "extra": c["not_estimated"], "seed": seed}
        got = self.worker.run((node, call, model, seed), q, progress, progress.part, progress.cancelled)
        out = []
        for k in got:
            y = np.asarray(k["audio"], np.float32)
            f = {t: {"achieved": float(natural(k["achieved"][j], t)), "target": float(natural(e[j, 0], t)), "deviation_sd": k["deviation"][j]} for j, t in enumerate(c["traits"])}
            out.append({"audio": base64.b64encode(Service.wav(y, k["sr"])).decode(), "duration": len(y) / k["sr"], "waveform": envelope(y, 400),
                        "spectrogram": image(mel.to_mel(resample(y, k["sr"], mel.SR))), "misfit": k["misfit"], "features": f})  # fmt: skip
        return clean(out)
