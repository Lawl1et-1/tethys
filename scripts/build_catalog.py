"""Read archive metadata remotely and write data/metadata/catalog.parquet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ancestral.config import METADATA, load_config  # noqa: E402
from ancestral.ingestion.catalog import normalise  # noqa: E402
from ancestral.ingestion.remote import read_metadata  # noqa: E402

if __name__ == "__main__":
    cat = normalise(read_metadata(load_config()["source"]["repo"]))
    METADATA.mkdir(parents=True, exist_ok=True)
    cat.to_parquet(METADATA / "catalog.parquet")
    print(len(cat), "recordings,", cat.species.nunique(), "species")
