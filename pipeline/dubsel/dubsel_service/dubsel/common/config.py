"""설정 로더 (G1). 임계값·가중치·비율은 전부 config/default.yaml 에서 읽습니다.

- 기준 구조는 저장소의 config/default.yaml 입니다. 로드한 설정에 기준 키가 하나라도 없거나
  자료형이 다르면 어떤 키인지 모두 나열하고 ConfigError 로 중단합니다.
- 기준에 없는 추가 키는 허용합니다(선택 필드).
"""
from __future__ import annotations

import copy
import functools
from pathlib import Path
from typing import Any

import yaml

from . import errors
from .errors import ConfigError
from .hashing import config_hash as _config_hash


def repo_root() -> Path:
    """저장소 루트 (dubsel/common/config.py 기준 두 단계 위의 위)."""
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return repo_root() / "config" / "default.yaml"


# 값이 특정 집합 안에 있어야 하는 키
_ENUMS = {
    "selector": {"P", "M"},
    "c1.combine": {"AND", "OR", "VAD", "RMS"},
    "c1.k_prime_def": {"span"},
    "c1.align.method": {"mfa", "word_uniform"},
    "c1.align.fallback": {"word_uniform", "mfa"},
    "units.g2p": {"g2pk", "identity"},
    "calibration.fit": {"nnls"},
    "c2.numerals": {"reject"},
    "c3.unknown": {"pass_warn", "reject", "two_group"},
    "c3.multi": {"last", "all_determinable"},
    "lip.unit": {"sentence", "chunk"},
}


class ConfigNode:
    """dict 를 속성 접근(cfg.c1.vad.threshold)과 키 접근(cfg["c1"])으로 모두 읽게 하는 읽기 전용 래퍼."""

    __slots__ = ("_data", "_path")

    def __init__(self, data: dict, path: str = ""):
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name: str):
        data = object.__getattribute__(self, "_data")
        if name in data:
            return _wrap(data[name], _join(object.__getattribute__(self, "_path"), name))
        raise errors.ConfigError(
            f"설정 키가 없습니다: {_join(object.__getattribute__(self, '_path'), name)}",
            code=errors.E_CONFIG_KEY_MISSING,
        )

    def __getitem__(self, name: str):
        return self.__getattr__(name)

    def __setattr__(self, name, value):
        raise AttributeError("설정은 읽기 전용입니다")

    def __contains__(self, name) -> bool:
        return name in self._data

    def get(self, name: str, default=None):
        return _wrap(self._data[name], _join(self._path, name)) if name in self._data else default

    def keys(self):
        return self._data.keys()

    def items(self):
        return [(k, _wrap(v, _join(self._path, k))) for k, v in self._data.items()]

    def to_dict(self) -> dict:
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:
        return f"ConfigNode({self._path or '<root>'})"


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _wrap(value: Any, path: str):
    if isinstance(value, dict):
        return ConfigNode(value, path)
    return value


class Config(ConfigNode):
    """루트 설정. config_hash 와 원본 경로를 가집니다."""

    __slots__ = ("_hash", "_source")

    def __init__(self, data: dict, source: str | None = None):
        super().__init__(data, "")
        object.__setattr__(self, "_hash", _config_hash(data))
        object.__setattr__(self, "_source", source)

    @property
    def config_hash(self) -> str:
        return object.__getattribute__(self, "_hash")

    @property
    def source(self) -> str | None:
        return object.__getattribute__(self, "_source")

    def __repr__(self) -> str:
        return f"Config(version={self._data.get('version')!r}, hash={self.config_hash}, source={self.source!r})"


def _type_name(v) -> str:
    return type(v).__name__


def _check(ref: Any, val: Any, path: str, problems: list) -> None:
    """기준 값 ref 와 로드한 값 val 을 재귀 비교해 문제를 problems 에 모읍니다."""
    if isinstance(ref, dict):
        if not isinstance(val, dict):
            problems.append((errors.E_CONFIG_TYPE, f"{path}: 기대 dict, 실제 {_type_name(val)}"))
            return
        for k, rv in ref.items():
            sub = _join(path, str(k))
            if k not in val:
                problems.append((errors.E_CONFIG_KEY_MISSING, f"{sub}: 키 누락"))
            else:
                _check(rv, val[k], sub, problems)
        return
    if ref is None:
        return  # 사용자 지정 값(자료형 제한 없음)
    if val is None:
        problems.append((errors.E_CONFIG_TYPE, f"{path}: null 은 허용되지 않음(기대 {_type_name(ref)})"))
        return
    if isinstance(ref, bool):
        ok = isinstance(val, bool)
    elif isinstance(ref, int):
        ok = isinstance(val, int) and not isinstance(val, bool)
    elif isinstance(ref, float):
        ok = isinstance(val, (int, float)) and not isinstance(val, bool)
    elif isinstance(ref, str):
        ok = isinstance(val, str)
    elif isinstance(ref, list):
        ok = isinstance(val, list)
        if ok and len(ref) and len(val) != len(ref):
            problems.append((errors.E_CONFIG_VALUE, f"{path}: 리스트 길이 {len(val)} (기대 {len(ref)})"))
        elif ok:
            for i, (rv, v) in enumerate(zip(ref, val)):
                _check(rv, v, f"{path}[{i}]", problems)
        return
    else:
        ok = isinstance(val, type(ref))
    if not ok:
        problems.append((errors.E_CONFIG_TYPE, f"{path}: 기대 {_type_name(ref)}, 실제 {_type_name(val)} ({val!r})"))


def _get_path(data: dict, dotted: str):
    cur = data
    for part_ in dotted.split("."):
        cur = cur[part_]
    return cur


def validate_config(data: dict, reference: dict | None = None) -> None:
    """설정 dict 검증. 문제가 있으면 모든 문제를 나열한 ConfigError."""
    if reference is None:
        reference = _load_yaml(default_config_path())
    problems: list = []
    if not isinstance(data, dict):
        raise ConfigError(f"설정 최상위는 매핑이어야 합니다(실제 {_type_name(data)})", code=errors.E_CONFIG_TYPE)
    _check(reference, data, "", problems)
    if not problems:
        for key, allowed in _ENUMS.items():
            try:
                v = _get_path(data, key)
            except (KeyError, TypeError):
                continue
            if v not in allowed:
                problems.append((errors.E_CONFIG_VALUE, f"{key}: {v!r} 는 {sorted(allowed)} 중 하나여야 함"))
    if problems:
        code = problems[0][0]
        lines = "\n".join(f"  - {m}" for _, m in problems)
        raise ConfigError(f"설정 오류 {len(problems)}건:\n{lines}", code=code, problems=[m for _, m in problems])


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def load_config(path=None, *, overrides: dict | None = None) -> Config:
    """설정 파일을 읽고 검증해서 Config 로 돌려줍니다.

    path 가 None 이면 저장소의 config/default.yaml. overrides 는 점 표기 키 -> 값 (테스트용).
    키 누락·자료형 오류 시 ConfigError (어떤 키인지 포함).
    """
    p = Path(path) if path is not None else default_config_path()
    if not p.exists():
        raise ConfigError(f"설정 파일이 없습니다: {p}")
    data = _load_yaml(p)
    if overrides:
        for dotted, value in overrides.items():
            cur = data
            keys = dotted.split(".")
            for k in keys[:-1]:
                cur = cur.setdefault(k, {})
            cur[keys[-1]] = value
    validate_config(data)
    return Config(data, source=str(p))


@functools.lru_cache(maxsize=1)
def get_default_config() -> Config:
    """기본 설정(캐시). units 등 cfg 를 받지 않은 호출의 기본값."""
    return load_config()
