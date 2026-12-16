"""style_rules.yaml 로드와 접미사 매칭 표."""
from __future__ import annotations

from pathlib import Path

import yaml

LEVEL_ORDER = ["HASIPSHO", "HAEYO", "HAERA", "HAE"]  # 같은 길이일 때 우선순위


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_rules_path() -> Path:
    return _root() / "config" / "style_rules.yaml"


def load_rules(path=None) -> list[tuple[str, str]]:
    """-> [(접미사, 등급)] 길이 내림차순(같은 길이면 HASIPSHO > HAEYO > HAERA > HAE).

    'ᆸ'(U+11B8)와 'ㅂ'(U+3142)는 정규화하지 않고 그대로 둡니다.
    """
    p = Path(path) if path is not None else default_rules_path()
    if not p.is_absolute() and not p.exists():
        p = _root() / p
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"style_rules 형식 오류(매핑 아님): {p}")
    rules: list[tuple[str, str]] = []
    for level, sufs in data.items():
        if level not in LEVEL_ORDER:
            raise ValueError(f"알 수 없는 말투 등급: {level}")
        if not isinstance(sufs, list) or not all(isinstance(s, str) and s for s in sufs):
            raise ValueError(f"{level}: 접미사 목록 형식 오류")
        rules.extend((s, level) for s in sufs)
    rules.sort(key=lambda r: (-len(r[0]), LEVEL_ORDER.index(r[1])))
    return rules
