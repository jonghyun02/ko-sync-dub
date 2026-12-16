"""오류 코드 상수와 예외 클래스.

경고 코드는 문자열 상수로 두고 rc.warn(code, ...)에 그대로 넘깁니다.
"""
from __future__ import annotations

# ---- 경고 코드 (summary.json warning_counts 의 키) ----
W_LIP_DEFAULT = "W_LIP_DEFAULT"
DIGIT_COUNT = "DIGIT_COUNT"
EN_OOV = "EN_OOV"                      # 실제 경고 문자열은 "EN_OOV:<word>"
EN_OOV_FALLBACK = "EN_OOV_FALLBACK"    # g2p_en 도 쓸 수 없어 글자 기반 추정 사용
G2P_FALLBACK = "G2P_FALLBACK"
ASR_SECONDS_CONVERTED = "ASR_SECONDS_CONVERTED"
TAG_REMOVED = "TAG_REMOVED"
NUMERAL = "NUMERAL"
LLM_FAILED = "LLM_FAILED"
CALIB_PROVISIONAL = "CALIB_PROVISIONAL"
STYLE_UNKNOWN = "STYLE_UNKNOWN"
STYLE_TARGET_UNKNOWN = "STYLE_TARGET_UNKNOWN"
DTW_SHORT = "DTW_SHORT"
QE_EMPTY_MT = "QE_EMPTY_MT"
NO_SPEECH = "NO_SPEECH"
NO_TRANSLATION = "NO_TRANSLATION"

# ---- 오류 코드 (예외 .code) ----
E_CONFIG_KEY_MISSING = "CONFIG_KEY_MISSING"
E_CONFIG_TYPE = "CONFIG_TYPE"
E_CONFIG_VALUE = "CONFIG_VALUE"
E_SCHEMA_VERSION = "SCHEMA_VERSION"
E_SCHEMA_INVALID = "SCHEMA_INVALID"
E_SCHEMA_UNKNOWN = "SCHEMA_UNKNOWN"
E_INVARIANT = "INVARIANT"
E_CALIB_MISMATCH = "CALIB_MISMATCH"
E_NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


class DubselError(Exception):
    """프로젝트 공통 예외. code 로 종류를 구분합니다."""

    code = "DUBSEL_ERROR"

    def __init__(self, message: str, *, code: str | None = None, **data):
        super().__init__(message)
        if code is not None:
            self.code = code
        self.data = data


class ConfigError(DubselError):
    code = "CONFIG_ERROR"


class SchemaError(DubselError):
    code = E_SCHEMA_INVALID


class SchemaVersionError(SchemaError):
    code = E_SCHEMA_VERSION


class InvariantError(DubselError):
    code = E_INVARIANT


class CalibrationMismatchError(DubselError):
    code = E_CALIB_MISMATCH
