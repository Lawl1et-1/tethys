"""Metadata catalog: one row per recording, normalised but never invented.

Missing source values stay null. Derived columns are documented here:
  species    scientific name as used in the phylogeny
  session    first five digits of the WHOI record number (year + tape), the
             unit used to keep evaluation recordings independent
  call_type  read from the archivist's free-text note, null if not mentioned
"""
from __future__ import annotations

import re

import pandas as pd

# Names used by the archive -> names used by the tree.
SYNONYMS = {
    "Physeter macrocephalus": "Physeter catodon",
    "Balaena glacialis": "Eubalaena glacialis",
    "Balaena australis": "Eubalaena australis",
    "Globicephala melaena": "Globicephala melas",
    "Globicephala scammoni": "Globicephala macrorhynchus",
    "Lagenorhynchus  obscurus": "Lagenorhynchus obscurus",
    "Stenella plagiodon": "Stenella frontalis",
}
# Order matters: a note mentioning both a tonal call and clicks is "mixed".
_TONAL = re.compile(r"whistl|squeal|moan|song|chirp|tonal|\bcall|scream|trill|mew|\bupsweep|downsweep|cry|cries", re.I)
_PULSED = re.compile(r"click|buzz|burst|creak|crack|pulse|coda|rasp|ratchet|blat|bark|grunt|knock|thump", re.I)


def call_type(note: str | None) -> str | None:
    if not note:
        return None
    tonal, pulsed = bool(_TONAL.search(note)), bool(_PULSED.search(note))
    return "mixed" if tonal and pulsed else "tonal" if tonal else "pulsed" if pulsed else None


def session_of(record_number: str) -> str:
    return str(record_number)[:5]


def normalise(rows: list[dict]) -> pd.DataFrame:
    """Flatten nested archive metadata into the catalog schema."""
    out = []
    for r in rows:
        genus = [g["name"] for g in (r["animal"]["genus"] or []) if g.get("name")]
        coords = (r["location"]["coordinates"] or [{}])[0] or {}
        sci = r["scientific_name"]
        out.append(
            {
                "record_id": r["record_number"],
                "session": session_of(r["record_number"]),
                "species_original": sci,
                "species": SYNONYMS.get(sci, sci),
                "common_name": r["display_name"],
                "n_species_heard": len(set(genus)),
                "note": r["note"],
                "call_type": call_type(r["note"]),
                "archive_class": r["signal"]["class"],
                "archive_quality": r["signal"]["quality"],
                "duration_archive": r["signal"]["cut_size"],
                "sample_rate_archive": r["sound"]["sample_rate"],
                "date": r["observation_date"],
                "location": "; ".join(r["location"]["name"] or []) or None,
                "lat": coords.get("lat"),
                "lon": coords.get("lon"),
                "noise_sources": "; ".join(s["name"] for s in (r["signal"]["source"] or []) if s.get("name")) or None,
                "file": r["_file"],
                "row_group": r["_row_group"],
                "row": r["_row"],
                "group_mb": r["_group_mb"],
            }
        )
    return pd.DataFrame(out)


def select(catalog: pd.DataFrame, tree_species: set[str], cfg: dict) -> pd.DataFrame:
    """Pick a balanced, manageable subset; returns catalog rows to download."""
    c = catalog[
        catalog.species.isin(tree_species)
        & (catalog.n_species_heard <= 1)
        & catalog.duration_archive.between(cfg["min_duration"], cfg["max_duration"])
        & (catalog.group_mb <= cfg["max_group_mb"])
        & ~catalog.record_id.duplicated()
    ]
    # Random within tape, capped per tape, then spread evenly across tapes.
    c = c.sample(frac=1, random_state=cfg["seed"])
    c = c.assign(_k=c.groupby(["species", "session"]).cumcount())
    c = c[c._k < cfg["max_per_session"]].sort_values(["species", "_k"], kind="stable")
    c = c.groupby("species").head(cfg["max_per_species"])
    g = c.groupby("species")
    ok = (g.size() >= cfg["min_recordings"]) & (g.session.nunique() >= cfg["min_sessions"])
    return c[c.species.isin(ok[ok].index)].drop(columns="_k").reset_index(drop=True)
