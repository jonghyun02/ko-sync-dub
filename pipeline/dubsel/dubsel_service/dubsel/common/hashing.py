"""해시 유틸. config_hash 는 정렬된 YAML 내용 sha256 앞 12자리."""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def config_hash(data: dict) -> str:
    """설정 dict 를 키 정렬 YAML 로 직렬화한 내용의 sha256 앞 12자리."""
    text = yaml.safe_dump(data, sort_keys=True, allow_unicode=True, default_flow_style=False)
    return sha256_text(text)[:12]
