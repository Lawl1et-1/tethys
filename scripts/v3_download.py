"""Download the locked tapes, and further cuts of old tapes stored in the same blocks.

Locked audio goes to data/locked/raw and is listed with checksums in
results/v3/locked_manifest.csv. Nothing about its content is printed.
"""
import hashlib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ancestral.ingestion.remote import ParallelFile

R = Path(__file__).resolve().parents[1]
LOCKED, EXTRA = R / "data/locked/raw", R / "data/raw_extra"
RENAME = {"Delphinus bairdii": "Delphinus capensis", "Sotalia borneensis": "Sousa chinensis"}  # current names
SCORED = ["Orcinus orca", "Stenella attenuata", "Stenella clymene", "Stenella frontalis", "Stenella longirostris", "Tursiops truncatus",
          "Delphinus bairdii", "Lagenorhynchus albirostris", "Lagenorhynchus obscurus", "Sotalia borneensis"]  # fmt: skip
TOOTHED = ("Delphin", "Globi", "Gramp", "Inia", "Lagen", "Monodon", "Orcinus", "Pepon", "Phocoena", "Physeter", "Pseudorca", "Stene", "Steno", "Tursiops")


def plan() -> pd.DataFrame:
    c = pd.read_parquet(R / "data/metadata/catalog.parquet").drop_duplicates("record_id")
    old = pd.read_parquet(R / "data/metadata/selection.parquet")
    used = c.session.isin(old.session)
    lock = c[~used & c.species.isin(SCORED) & (c.n_species_heard <= 1)].assign(part="locked")
    blocks = lock[["file", "row_group"]].drop_duplicates()
    extra = c[used & ~c.record_id.isin(old.record_id) & c.species.fillna("").str.startswith(TOOTHED) & (c.n_species_heard <= 1)]
    extra = extra.merge(blocks, on=["file", "row_group"]).assign(part="extra")
    p = pd.concat([lock, extra], ignore_index=True)
    return p.assign(species=p.species.replace(RENAME))


def main():
    p = plan()
    for d in (LOCKED, EXTRA):
        d.mkdir(parents=True, exist_ok=True)
    where = p.part.map({"locked": LOCKED, "extra": EXTRA})
    p["path"] = [d / f"{r}.wav" for d, r in zip(where, p.record_id)]
    for (url, g), b in p.groupby(["file", "row_group"], sort=False):
        b = b[[not x.exists() for x in b.path]]
        if len(b):
            with ParallelFile(url) as f:
                col = pq.ParquetFile(f).read_row_group(g, columns=["audio"])["audio"]
            for r in b.itertuples():
                tmp = r.path.with_suffix(".part")
                tmp.write_bytes(col[r.row].as_py()["bytes"])
                tmp.replace(r.path)
            del col
        print(f"block {url[-22:]} {g}: {len(b)} new files, {b.group_mb.max() if len(b) else 0:.0f} MB", flush=True)
    p["sha256"] = [hashlib.sha256(x.read_bytes()).hexdigest() for x in p.path]
    p["bytes"] = [x.stat().st_size for x in p.path]
    p[p.part == "extra"].drop(columns=["path"]).to_parquet(R / "data/metadata/extra.parquet")
    p[p.part == "locked"].drop(columns=["path"]).to_parquet(R / "data/metadata/locked.parquet")
    p[p.part == "locked"][["record_id", "session", "species", "bytes", "sha256"]].to_csv(R / "results/v3/locked_manifest.csv", index=False, lineterminator="\n")
    print(p.groupby("part").agg(clips=("record_id", "size"), tapes=("session", "nunique"), species=("species", "nunique"), gb=("bytes", lambda v: round(v.sum() / 1e9, 2))).to_string())


if __name__ == "__main__":
    main()
