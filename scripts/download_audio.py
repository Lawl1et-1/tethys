"""Select a balanced subset and fetch only those recordings (resumable).

usage: python scripts/download_audio.py [--dry-run]
"""
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ancestral.config import METADATA, RAW, load_config  # noqa: E402
from ancestral.ingestion.catalog import select  # noqa: E402
from ancestral.ingestion.remote import fetch_group  # noqa: E402
from ancestral.phylogeny.tree import Phylogeny  # noqa: E402
from ancestral.config import ROOT  # noqa: E402


def main() -> None:
    cfg = load_config()
    tree = Phylogeny.from_json(ROOT / cfg["reconstruction"]["tree"])
    sel = select(pd.read_parquet(METADATA / "catalog.parquet"), set(tree.species), cfg["selection"])
    sel.to_parquet(METADATA / "selection.parquet")
    print(sel.groupby("species").agg(n=("record_id", "size"), sessions=("session", "nunique")).to_string())
    groups = list(sel.groupby(["file", "row_group"]))
    print(len(sel), "recordings in", len(groups), "blocks,", round(sum(g.group_mb.iloc[0] for _, g in groups)), "MB to read")
    if "--dry-run" in sys.argv:
        return
    RAW.mkdir(parents=True, exist_ok=True)
    failed = 0
    with ThreadPoolExecutor(2) as ex:
        jobs = {ex.submit(fetch_group, f, int(rg), dict(zip(g.row, g.record_id)), RAW): (f, rg) for (f, rg), g in groups}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                print(f"[{i}/{len(jobs)}] +{job.result()}", flush=True)
            except Exception as e:  # keep going; a rerun retries what is missing
                failed += 1
                print("failed", jobs[job], repr(e)[:200], flush=True)
    print("missing:", sum(not (RAW / f"{r}.wav").exists() for r in sel.record_id))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
