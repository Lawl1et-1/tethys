"""Synthetic fixtures. They exist only to test code and are never results."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

# Point the app at an empty folder before anything reads its configuration,
# so tests can never touch or depend on real recordings.
_TMP = Path(tempfile.mkdtemp(prefix="av-test-"))
os.environ["AV_DATA"], os.environ["AV_EXPERIMENTS"] = str(_TMP / "data"), str(_TMP / "experiments")

from ancestral.phylogeny.tree import Phylogeny, parse_newick  # noqa: E402

NEWICK = "(((A_a:1,B_b:1):2,C_c:3):7,(D_d:4,E_e:4):6);"


@pytest.fixture
def small_tree() -> Phylogeny:
    return parse_newick(NEWICK)


@pytest.fixture(scope="session")
def whale_tree() -> Phylogeny:
    return Phylogeny.from_json(ROOT / "data/phylogeny/cetacea.json")


@pytest.fixture
def tone():
    """tone(freq, sr, seconds) with a little noise."""

    def make(freq=1000.0, sr=16000, seconds=1.0, noise=0.01, seed=0):
        t = np.arange(int(sr * seconds)) / sr
        r = np.random.default_rng(seed)
        env = (np.sin(2 * np.pi * 3 * t) > 0).astype(float)
        return (0.5 * env * np.sin(2 * np.pi * freq * t) + noise * r.standard_normal(len(t))).astype(np.float32)

    return make


@pytest.fixture(scope="session")
def synthetic_dataset():
    """Eight species of synthetic beeps, processed by the real pipeline."""
    import pandas as pd
    import soundfile as sf

    from ancestral.config import EMBEDDINGS, METADATA, PROCESSED, RAW
    from scripts.process_audio import one

    for d in (RAW, METADATA, PROCESSED, EMBEDDINGS):
        d.mkdir(parents=True, exist_ok=True)
    pitch = {"Orcinus orca": 1500, "Tursiops truncatus": 6000, "Stenella attenuata": 7000, "Stenella coeruleoalba": 7500,
             "Grampus griseus": 3500, "Globicephala melas": 3000, "Physeter catodon": 2500, "Balaena mysticetus": 400}  # fmt: skip
    rng, rows = np.random.default_rng(0), []
    for s, (sp, f) in enumerate(pitch.items()):
        for i in range(8):
            rid, sr = f"{60000 + 10 * s + i % 3}{i:03d}", 40000
            t = np.arange(sr // 2) / sr
            x = 0.4 * (np.sin(2 * np.pi * 6 * t) > 0) * np.sin(2 * np.pi * f * (1 + 0.05 * rng.normal()) * t) + 0.01 * rng.standard_normal(len(t))
            sf.write(RAW / f"{rid}.wav", x.astype(np.float32), sr)
            rows.append({"record_id": rid, "session": rid[:5], "species": sp, "common_name": "Test" + sp.split()[0], "note": "synthetic",
                         "call_type": ("tonal", "mixed", "tonal", "mixed", "tonal", "mixed", "pulsed", "pulsed")[i % 8], "date": None, "location": None, "lat": np.nan, "lon": np.nan})  # fmt: skip
    df = pd.DataFrame(rows)
    df = df.merge(pd.DataFrame([one(r) for r in df.record_id]), on="record_id")
    assert (df.status == "ok").all()
    df.to_parquet(PROCESSED / "features.parquet")
    e = rng.standard_normal((len(df), 16)) + 3 * rng.standard_normal((8, 16)).repeat(8, 0)
    np.savez(EMBEDDINGS / "clap.npz", record_id=df.record_id.to_numpy(str), embedding=e / np.linalg.norm(e, axis=1, keepdims=True))
    return df
