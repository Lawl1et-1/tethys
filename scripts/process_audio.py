"""Quality checks + acoustic features for every downloaded recording."""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ancestral.acoustic_features.features import SCALARS, extract  # noqa: E402
from ancestral.config import METADATA, PROCESSED, RAW, load_config  # noqa: E402
from ancestral.preprocessing.audio import assess, load, segment  # noqa: E402

CFG = load_config()


def one(rid: str) -> dict:
    path = RAW / f"{rid}.wav"
    if not path.exists():
        return {"record_id": rid, "status": "not downloaded"}
    try:
        x, sr = load(path)
    except Exception as e:
        return {"record_id": rid, "status": f"unreadable: {type(e).__name__}"}
    q = assess(x, sr)
    row = {"record_id": rid, **{f"q_{k}": v for k, v in q.dict().items() if k not in ("ok", "reason")}}
    row["sha1"] = hashlib.sha1(x.tobytes()).hexdigest()
    if not q.ok:
        return {**row, "status": f"rejected: {q.reason}"}
    if sr < CFG["audio"]["min_native_rate"]:
        return {**row, "status": "rejected: sample rate too low"}
    seg, top = segment(x, sr, CFG["audio"]["segment_seconds"]), CFG["features"]["matched_max_hz"]
    f = extract(seg, sr, CFG["features"])
    if 0.45 * sr >= top:
        g = extract(seg, sr, CFG["features"], top)
        row |= {f"m_{k}": v for k, v in g["scalars"].items()} | {"m_profile": g["profile"].tolist()}
    return {**row, **f["scalars"], "profile": f["profile"].tolist(), "status": "ok"}


if __name__ == "__main__":
    parts = [METADATA / "selection.parquet", METADATA / "added.parquet"]  # archive, then the user's own
    sel = pd.concat([pd.read_parquet(p) for p in parts if p.exists()], ignore_index=True)
    with ProcessPoolExecutor(6) as ex:
        res = pd.DataFrame(ex.map(one, sel.record_id, chunksize=16))
    df = sel.merge(res, on="record_id")
    dup = (df.status == "ok") & df.sha1.duplicated()
    df.loc[dup, "status"] = "rejected: duplicate audio"
    # Trust the file, not the catalogue, but record any disagreement.
    df["rate_mismatch"] = (df.q_sample_rate / df.sample_rate_archive - 1).abs() > 0.05
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "features.parquet")
    print(df.status.value_counts().to_string())
    print("sample-rate mismatches:", int(df.rate_mismatch.sum()))
    ok = df[df.status == "ok"]
    print(ok.groupby("species")[[*SCALARS]].median().round(2).to_string())
