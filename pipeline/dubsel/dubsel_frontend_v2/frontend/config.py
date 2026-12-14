"""YAML config loading and hashing."""
import hashlib
import json
from pathlib import Path

import yaml


def load_config(path) -> dict:
    with open(Path(path), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return cfg


def config_hash(cfg: dict) -> str:
    """SHA-256 of the key-sorted JSON form, first 12 hex chars."""
    canon = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]
