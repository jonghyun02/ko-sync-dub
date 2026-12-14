"""Time-unit helpers. to_ms is the ONLY place seconds are converted to ms."""
from decimal import Decimal, ROUND_FLOOR


def to_ms(t_sec: float) -> int:
    """floor(t_sec * 1000 + 0.5), computed on the shortest decimal repr so that
    float noise (e.g. 1.2345 * 1000 = 1234.4999...) cannot flip the rounding."""
    d = Decimal(repr(float(t_sec))) * 1000 + Decimal("0.5")
    return int(d.to_integral_value(rounding=ROUND_FLOOR))
