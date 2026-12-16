"""정수 반올림 규칙(G2). 내장 round()는 계산에 쓰지 않습니다."""
from __future__ import annotations

from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal


def rhu(a: int, b: int) -> int:
    """rhu(a, b) = (2a + b) // (2b). 0.5는 올림. b > 0 인 정수만 허용."""
    if not isinstance(a, int) or not isinstance(b, int) or isinstance(a, bool) or isinstance(b, bool):
        raise TypeError(f"rhu 는 정수만 받는다: a={a!r}, b={b!r}")
    if b <= 0:
        raise ValueError(f"rhu 의 b 는 양수여야 한다: b={b}")
    return (2 * a + b) // (2 * b)


def part(p, m: int) -> int:
    """part(p, m) = floor(p*m + 1/2). p 는 Decimal(str(p)) 로 계산(부동소수점 오차 방지)."""
    value = Decimal(str(p)) * Decimal(m) + Decimal("0.5")
    return int(value.to_integral_value(rounding=ROUND_FLOOR))


def sec_to_ms(seconds) -> int:
    """초 단위 값을 정수 ms 로 변환. Decimal 계산 후 0.5 올림."""
    value = Decimal(str(seconds)) * Decimal(1000)
    return int(value.to_integral_value(rounding=ROUND_HALF_UP))


def fix_float(x: float, digits: int = 6) -> float:
    """출력 직렬화용: 소수 digits 자리로 고정(0.5 올림)."""
    q = Decimal(1).scaleb(-digits)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))
