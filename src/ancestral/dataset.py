"""Processed evidence: species-level traits built from recordings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ancestral.acoustic_features.features import SCALARS, to_model_space
from ancestral.config import EMBEDDINGS, PROCESSED

CALLS = ("all", "whistle", "pulsed", "baleen_call")
BALEEN = ("Balaena ", "Balaenoptera ", "Caperea ", "Eschrichtius ", "Eubalaena ", "Megaptera ")


def label_calls(df: pd.DataFrame, detected: Path) -> pd.DataFrame:
    """Which call types each recording holds: detected from the sound, or read from the note if detection has not run."""
    if detected.exists():
        d = pd.read_parquet(detected, columns=["record_id", "whistle", "pulsed", "baleen_call", "excluded"])
        d[["whistle", "pulsed", "baleen_call"]] = (d[["whistle", "pulsed", "baleen_call"]] > 0).to_numpy() & d.excluded.isna().to_numpy()[:, None]
        out = df.merge(d.drop(columns="excluded"), on="record_id", how="left")
        out[["whistle", "pulsed", "baleen_call"]] = out[["whistle", "pulsed", "baleen_call"]].astype("boolean").fillna(False).astype(bool)
        return out
    baleen = df.species.str.startswith(BALEEN)
    return df.assign(whistle=df.call_type.isin(("tonal", "mixed")) & ~baleen, pulsed=df.call_type.isin(("pulsed", "mixed")) & ~baleen, baleen_call=baleen)


@dataclass
class Traits:
    species: list[str]
    scalars: np.ndarray  # species x features, model space
    profile: np.ndarray  # species x bands, dB, NaN where not recordable
    embedding: np.ndarray | None  # species x dims
    sample_rate: np.ndarray  # median native rate, for the equipment check


class Evidence:
    def __init__(self, processed: Path = PROCESSED, embeddings: Path = EMBEDDINGS, matched: bool = False):
        """matched: use features limited to the band every recorder captured."""
        df = pd.read_parquet(processed / "features.parquet")
        self.all = df
        pre = "m_" if matched else ""
        self.rec = df[(df.status == "ok") & df[pre + "dominant_hz"].notna()].reset_index(drop=True)
        self.rec = label_calls(self.rec, processed.parent / "v2_fixed" / "recordings.parquet")
        self.S = np.column_stack([to_model_space(k, np.maximum(self.rec[pre + k].to_numpy(float), 1e-3)) for k in SCALARS])
        self.P = np.stack([np.asarray(p, float) for p in self.rec[pre + "profile"]])
        self.E: dict[str, np.ndarray] = {}
        for f in sorted(embeddings.glob("*.npz"), key=lambda f: (f.stem != "clap", f.stem)):  # CLAP hears the widest band, so it leads
            z = np.load(f)
            pos = {r: i for i, r in enumerate(z["record_id"])}
            if all(r in pos for r in self.rec.record_id):
                self.E[f.stem] = z["embedding"][[pos[r] for r in self.rec.record_id]].astype(float)

    @property
    def models(self) -> list[str]:
        return list(self.E)

    def rows(self, call: str = "all", exclude_sessions: set[str] = frozenset()) -> np.ndarray:
        m = ~self.rec.session.isin(exclude_sessions).to_numpy()
        if call != "all":
            m &= self.rec[call].to_numpy()
        return np.flatnonzero(m)

    def traits(self, model: str | None = None, call: str = "all", rows: np.ndarray | None = None,
               min_recordings: int = 5) -> Traits:  # fmt: skip
        """Species means, each tape counted once so long tapes do not dominate."""
        rows = self.rows(call) if rows is None else rows
        sub = self.rec.iloc[rows]
        names, S, P, E, sr = [], [], [], [], []
        for sp, g in sub.groupby("species"):
            if len(g) < min_recordings:
                continue
            tapes = [np.asarray(ix) for ix in g.groupby("session").indices.values()]
            pos = g.index.to_numpy()

            def mean(X):
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN bands stay NaN
                    return np.nanmean([np.nanmean(X[pos[t]], axis=0) for t in tapes], axis=0)

            names.append(sp)
            S.append(mean(self.S))
            p = mean(self.P)
            p[np.isfinite(self.P[pos]).sum(0) < min_recordings] = np.nan
            P.append(p)
            if model:
                v = mean(self.E[model])
                E.append(v / np.linalg.norm(v))
            sr.append(np.median(g.q_sample_rate))
        return Traits(names, np.array(S), np.array(P), np.array(E) if model else None, np.array(sr, float))
