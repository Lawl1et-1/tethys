"""Add your own recordings to the dataset.

usage: python scripts/add_recordings.py recordings.csv

The CSV needs the columns file, species and session. Paths are relative to the
CSV. "session" names the recording occasion: files from one tape, one day or one
animal share it, because they are not independent evidence. Optional columns:
common_name, call_type (tonal, pulsed or mixed), note, date, location, lat, lon.
Anything left out stays unknown. Run process_audio.py and embed_audio.py after.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ancestral.config import METADATA, RAW, ROOT, load_config  # noqa: E402
from ancestral.phylogeny.tree import Phylogeny  # noqa: E402
from ancestral.preprocessing.audio import load  # noqa: E402

OPTIONAL = ["common_name", "call_type", "note", "date", "location", "lat", "lon"]
CALLS = {"tonal", "pulsed", "mixed"}


def add(csv: Path) -> pd.DataFrame:
    """Validate everything first, then copy. One bad row stops the whole import."""
    df = pd.read_csv(csv, dtype={"session": str, "date": str})
    if missing := {"file", "species", "session"} - set(df.columns):
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    known = set(Phylogeny.from_json(ROOT / load_config()["reconstruction"]["tree"]).species)
    rows, problems = [], []
    for n, r in enumerate(df.to_dict("records"), 2):
        path = csv.parent / str(r["file"])
        call = r.get("call_type")
        if r["species"] not in known:
            problems.append(f"line {n}: {r['species']!r} is not in the tree")
        elif pd.isna(r["session"]):
            problems.append(f"line {n}: session is empty")
        elif not pd.isna(call) and call is not None and call not in CALLS:
            problems.append(f"line {n}: call_type must be one of {', '.join(sorted(CALLS))}")
        elif path.suffix.lower() != ".wav":
            problems.append(f"line {n}: {path.name} is not a WAV file")
        else:
            try:
                _, sr = load(path)
            except Exception as e:
                problems.append(f"line {n}: cannot read {path.name} ({type(e).__name__})")
                continue
            rid = "u" + hashlib.sha1(path.read_bytes()).hexdigest()[:12]
            rows.append({"record_id": rid, "session": f"u-{r['session']}", "species": r["species"], "species_original": r["species"],
                         "sample_rate_archive": float(sr), "_path": path, **{k: r.get(k) for k in OPTIONAL}})  # fmt: skip
    if problems:
        raise ValueError("nothing was added\n" + "\n".join(problems))
    new = pd.DataFrame(rows).drop_duplicates("record_id")
    new["common_name"] = new.common_name.fillna(new.species)
    RAW.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    for r in new.itertuples(index=False):
        shutil.copyfile(r[new.columns.get_loc("_path")], RAW / f"{r.record_id}.wav")
    new = new.drop(columns="_path")
    store = METADATA / "added.parquet"
    if store.exists():
        new = pd.concat([pd.read_parquet(store), new]).drop_duplicates("record_id", keep="last")
    new.to_parquet(store)
    return new


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        print(len(add(Path(sys.argv[1]).resolve())), "added recordings in total. Next: process_audio.py, then embed_audio.py")
    except ValueError as e:
        sys.exit(str(e))
