"""Project paths and configuration."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
# AV_DATA lets tests and small disks point at another data folder.
DATA = Path(os.environ.get("AV_DATA", ROOT / "data"))
RAW, PROCESSED, METADATA, EMBEDDINGS = (DATA / d for d in ("raw", "processed", "metadata", "embeddings"))
VOICE_MODEL = ROOT / "models/voice.pt"
EXPERIMENTS = Path(os.environ.get("AV_EXPERIMENTS", ROOT / "experiments"))


@lru_cache
def load_config() -> dict:
    return yaml.safe_load((ROOT / "configs/default.yaml").read_text("utf8"))
