"""Trace every candidate contour in the unlocked clips and keep them for the rules."""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from ancestral.preprocessing.audio import load  # noqa: E402
from ancestral.v3.contours import raw_contours  # noqa: E402

BALEEN = ("Balaen", "Eschr", "Eubal", "Megap", "Caper")


def one(job):
    rid, path = job
    try:
        x, sr = load(Path(path))
    except Exception as e:  # noqa: BLE001
        return rid, None, repr(e)
    if sr > 96000:
        from ancestral.preprocessing.audio import resample

        x, sr = resample(x, sr, 96000), 96000
    return rid, raw_contours(x[: 30 * sr], sr), sr


def clips(part: str) -> pd.DataFrame:
    """record_id, species, session and path of the clips of one part."""
    if part == "modern":
        rows = []
        for d, sp in {"bottlenose_dolphin_Azores": "Tursiops truncatus", "rissos_dolphin_Azores": "Grampus griseus",
                      "bottlenose_dolphin_Eastern_Mediterranean": "Tursiops truncatus", "common_dolphin_Eastern_Mediterranean": "Delphinus delphis"}.items():  # fmt: skip
            for p in sorted((R / "data/external" / d).glob("*.wav")):
                day = p.stem.split("_")[1] if p.stem.startswith("rec") else p.stem.split("_")[0]
                rows.append((f"{d[:4]}_{p.stem}", sp, f"{'azores' if 'Azores' in d else 'med'}-{day}", str(p)))
        return pd.DataFrame(rows, columns=["record_id", "species", "session", "path"])
    folder, table = {"unlocked": ("raw", "selection"), "extra": ("raw_extra", "extra"), "locked": ("locked/raw", "locked")}[part]
    c = pd.read_parquet(R / f"data/metadata/{table}.parquet")
    c = c[~c.species.str.startswith(BALEEN)]
    return c.assign(path=[str(R / "data" / folder / f"{r}.wav") for r in c.record_id])


if __name__ == "__main__":
    part = sys.argv[1]
    c = clips(part)
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, zip(c.record_id, c.path), chunksize=8))
    (R / "data/v3").mkdir(exist_ok=True)
    with open(R / f"data/v3/raw_{part}.pkl", "wb") as f:
        pickle.dump(res, f)
    print(part, len(res), "clips,", sum(r[1] is None for r in res), "unreadable")
