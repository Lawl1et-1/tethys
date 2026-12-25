"""Neural embeddings, cached per model. usage: embed_audio.py [clap ast beats_bio]"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ancestral.audio_embeddings.models import embed_all  # noqa: E402
from ancestral.config import EMBEDDINGS, PROCESSED, RAW, load_config  # noqa: E402
from ancestral.preprocessing.audio import load, segment  # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    df = pd.read_parquet(PROCESSED / "features.parquet").query("status == 'ok'")
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    for key in sys.argv[1:] or ["clap", "ast"]:
        out = EMBEDDINGS / f"{key}.npz"
        if out.exists() and list(np.load(out)["record_id"]) == list(df.record_id):
            print(key, "cached")
            continue

        def clips():
            for rid in df.record_id:
                x, sr = load(RAW / f"{rid}.wav")
                yield segment(x, sr, cfg["audio"]["segment_seconds"]), sr

        t = time.time()
        e = embed_all(key, clips())
        np.savez_compressed(out, record_id=df.record_id.to_numpy(str), embedding=e.astype(np.float32))
        print(key, e.shape, f"{time.time() - t:.0f}s")
