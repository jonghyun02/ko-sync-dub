"""보정 NNLS 적합: 언어별 y = a*syl + b*phon, 절편 없음."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..common import errors
from ..common.errors import SchemaError

LANGS = ("ko", "en")
_EPS = 1e-9


def mae_log(pred, actual) -> float:
    """mean |ln(ŷ/y)|. 예측이 0 이하면 아주 작은 양수로 바꿉니다."""
    p = np.maximum(np.asarray(pred, dtype=float), _EPS)
    y = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs(np.log(p / y))))


def load_pairs(path) -> tuple[dict, list[dict]]:
    """p0_pairs.jsonl 읽기 + 검증. 위반이 있으면 SchemaError."""
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SchemaError(f"{Path(path).name} 줄 {i} JSON 파싱 실패: {e}", code=errors.E_SCHEMA_INVALID)
    problems = validate_pairs(rows)
    if problems:
        raise SchemaError("p0_pairs 검증 실패: " + "; ".join(problems[:10]), code=errors.E_SCHEMA_INVALID)
    return rows[0], rows[1:]


def validate_pairs(rows: list) -> list[str]:
    """첫 줄 헤더·duration_ms 정수·lang ∈ {ko,en} 검증. 위반 목록(없으면 빈 리스트)."""
    from ..io.schemas import validate_jsonl
    _, problems = validate_jsonl(rows)
    for i, row in enumerate(rows[1:], 2):
        if isinstance(row, dict) and row.get("lang") not in LANGS:
            problems.append(f"줄 {i} [SCHEMA_INVALID] lang 은 ko/en 이어야 함: {row.get('lang')!r}")
    return problems


def _design(rows: list[dict], lang: str, g2p, cfg):
    from .predict import unit_counts
    X, y = [], []
    for r in rows:
        if r["lang"] != lang:
            continue
        syl, phon = unit_counts(r["text"], lang, g2p, cfg)
        X.append([syl, phon])
        y.append(r["duration_ms"])
    return np.asarray(X, dtype=float).reshape(-1, 2), np.asarray(y, dtype=float)


def belsley_cond(X) -> float:
    """열 길이 정규화 조건 지수(최대값): 각 열을 길이 1로 나눈 뒤(중심화 없음) σmax/σmin.
    절편 없는 모델이라 중심화하지 않습니다. 0 열이 있거나 σmin=0 이면 inf."""
    X = np.asarray(X, dtype=float)
    norms = np.linalg.norm(X, axis=0)
    if X.size == 0 or np.any(norms == 0.0):
        return math.inf
    sv = np.linalg.svd(X / norms, compute_uv=False)
    return float(sv[0] / sv[-1]) if sv[-1] > 0.0 else math.inf


def _nnls(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy.optimize import nnls
    coef, _ = nnls(X, y)
    return coef


def fit_xy(X: np.ndarray, y: np.ndarray, cv_folds: int = 5, seed: int = 0) -> tuple[tuple[float, float], dict]:
    """설계행렬 X=[syl, phon], 길이 y 로 NNLS 적합 -> ((a, b), fit_stats)."""
    n = len(y)
    if n < 3:
        raise ValueError(f"표본이 너무 적음: n={n}")
    coef = _nnls(X, y)
    pred = X @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    stats = {
        "n": int(n),
        "r2": float(r2),
        "cond": float(np.linalg.cond(X)),          # 척도화 전(원시) 값: 기존 출력 호환용, 판정에 쓰지 않음
        "cond_scaled": belsley_cond(X),            # 열 길이 정규화 조건 지수
        "mae_ms": float(np.mean(np.abs(pred - y))),
        "mae_log": mae_log(pred, y),
        "nnls_active": [name for name, c in zip(("a", "b"), coef) if c <= 0.0],
    }
    k = min(cv_folds, n)
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    errs = []
    for f in folds:
        train = np.setdiff1d(idx, f)
        c = _nnls(X[train], y[train])
        errs.append(np.abs(np.log(np.maximum(X[f] @ c, _EPS) / y[f])))
    stats["mae_log_cv"] = float(np.mean(np.concatenate(errs)))
    return (float(coef[0]), float(coef[1])), stats


def fit_calibration(pairs_path, cfg, g2p=None) -> dict:
    """p0_pairs.jsonl -> p0_calibration.json 내용(dict). 언어별 nnls, fit_stats 포함."""
    if g2p is None:
        from ..units.g2p import make_g2p
        g2p = make_g2p(cfg)
    header, rows = load_pairs(pairs_path)
    coef, stats = {}, {}
    for lang in LANGS:
        X, y = _design(rows, lang, g2p, cfg)
        if len(y) == 0:
            continue
        (a, b), st = fit_xy(X, y, seed=0)
        st["syl_mean"] = float(X[:, 0].mean())
        st["phon_per_syl"] = float(X[:, 1].sum() / max(X[:, 0].sum(), 1.0))
        coef[lang], stats[lang] = {"a": a, "b": b}, st
    if not coef:
        raise ValueError("ko/en 표본이 하나도 없음")
    return {"schema": "pstts.calibration.v1", "unit_counter_version": str(cfg.units.version),
            "length_def": header["length_def"], "source": header["source"], "coef": coef, "fit_stats": stats}


def ratio_metric(calib: dict) -> float | None:
    """(a_ko + b_ko·p̄_ko) / (a_en + b_en·p̄_en), p̄ = 그 언어 데이터의 음절당 평균 음소 수. 두 언어가 없으면 None."""
    try:
        ko, en = calib["coef"]["ko"], calib["coef"]["en"]
        pk = calib["fit_stats"]["ko"]["phon_per_syl"]
        pe = calib["fit_stats"]["en"]["phon_per_syl"]
    except KeyError:
        return None
    den = en["a"] + en["b"] * pe
    return (ko["a"] + ko["b"] * pk) / den if den > 0 else math.inf
