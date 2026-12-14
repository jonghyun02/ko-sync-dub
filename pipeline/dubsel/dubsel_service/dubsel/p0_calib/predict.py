"""보정 예측: D̂_lang(text) = a*syl + b*phon (ms), 보정 파일 읽기."""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

from ..common import errors
from ..common.errors import CalibrationMismatchError, SchemaError
from ..common.types import Calibration

log = logging.getLogger(__name__)


def unit_counts(text: str, lang: str, g2p, cfg=None) -> tuple[int, int]:
    """언어별 (syl, phon). ko: 원문 음절 + G2P 발음 음소, en: count_en."""
    if lang == "ko":
        from ..units.count import phon_ko, syl_ko
        return syl_ko(text, cfg), phon_ko(g2p.pronounce(text), cfg)
    if lang == "en":
        from ..units.count import count_en
        return count_en(text)
    raise ValueError(f"지원하지 않는 언어: {lang!r} (ko/en 만 가능)")


def predict_ms(text: str, lang: str, calib: Calibration, g2p, cfg=None) -> float:
    """D̂_lang(text) = a*syl + b*phon (ms)."""
    if not isinstance(text, str):
        raise TypeError(f"text 는 문자열이어야 함: {type(text).__name__}")
    if lang not in calib.coef:
        raise ValueError(f"보정 계수에 없는 언어: {lang!r}")
    a, b = calib.coef[lang]
    syl, phon = unit_counts(text, lang, g2p, cfg)
    return float(a * syl + b * phon)


def load_calibration(path, cfg) -> Calibration:
    """unit_counter_version·length_def 가 현재 설정과 다르면 오류. 파일이 없으면 provisional + 경고."""
    if path is None:
        path = cfg.calibration.path
    if path is None or not Path(path).exists():
        prov = cfg.calibration.provisional
        coef = {lang: (float(prov[lang].a), float(prov[lang].b)) for lang in ("ko", "en")}
        msg = f"{errors.CALIB_PROVISIONAL}: 보정 파일 없음({path}), 임시 계수 사용 - 실행 확인 전용"
        warnings.warn(msg, UserWarning, stacklevel=2)
        log.warning(msg)
        return Calibration(coef=coef, unit_counter_version=str(cfg.units.version),
                           length_def=str(cfg.c1.k_prime_def), source="provisional")
    from ..io.schemas import CalibrationFile, validate_data
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SchemaError(f"{Path(path).name} JSON 파싱 실패: {e}", code=errors.E_SCHEMA_INVALID)
    model, problems = validate_data(data, CalibrationFile)
    if model is None:
        raise SchemaError("p0_calibration 검증 실패: " + "; ".join(problems), code=errors.E_SCHEMA_INVALID)
    if model.unit_counter_version != str(cfg.units.version):
        raise CalibrationMismatchError(
            f"unit_counter_version 불일치: 파일 {model.unit_counter_version}, 설정 {cfg.units.version}",
            code=errors.E_CALIB_MISMATCH)
    if model.length_def != str(cfg.c1.k_prime_def):
        raise CalibrationMismatchError(
            f"length_def 불일치: 파일 {model.length_def}, 설정 {cfg.c1.k_prime_def}", code=errors.E_CALIB_MISMATCH)
    coef = {k: (float(v.a), float(v.b)) for k, v in model.coef.items()}
    return Calibration(coef=coef, unit_counter_version=model.unit_counter_version, length_def=model.length_def,
                       source=model.source, fit_stats=dict(model.fit_stats))
