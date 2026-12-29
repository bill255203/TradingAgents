"""What one position must hold to be priced, checked in one place.

Moved from LangAlpha's nyu_risk pack (``positions.py``, Apache-2.0). Changed: only the
position and its checks are here; the portfolio file is TradingAgents' own (``portfolio.py``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

#: Every field a position may carry, in the order the file shows them.
FIELDS = (
    "symbol",
    "instrument_type",
    "quantity",
    "strike",
    "expiry",
    "right",
    "underlying",
    "multiplier",
    "strategy",
    "theme",
    "proxy",
    "mark_price",
    "currency",
    "duration",
    "notes",
)
INSTRUMENT_TYPES = frozenset(
    {"equity", "etf", "option", "future", "bond", "fx", "crypto", "cash", "other"}
)
#: Types with no price series of their own: they need a proxy or a mark.
NEEDS_PROXY_OR_MARK = frozenset({"bond", "other"})
_TEXT_MAX = {
    "symbol": 50,
    "underlying": 50,
    "proxy": 50,
    "strategy": 100,
    "theme": 100,
    "notes": 500,
}


class PortfolioValidationError(ValueError):
    """Positions that cannot be used as written. ``problems`` lists every one,
    as (where, what), so one retry can fix them all."""

    def __init__(self, problems: list[tuple[str, str]]):
        self.problems = problems
        super().__init__(
            f"{len(problems)} problem(s):\n"
            + "\n".join(f"  - {w}: {m}" for w, m in problems)
        )


@dataclass(frozen=True)
class Position:
    portfolio: str
    symbol: str
    instrument_type: str
    quantity: float
    strike: float | None = None
    expiry: date | None = None
    right: str | None = None  # "C" or "P"
    underlying: str | None = None
    multiplier: float = 1.0
    strategy: str = ""
    theme: str = ""
    proxy: str | None = None
    mark_price: float | None = None
    currency: str = "USD"
    notes: str = ""
    duration: float | None = None

    @property
    def key(self) -> str:
        """A label unique within a portfolio."""
        if self.instrument_type == "option":
            return f"{self.underlying} {self.expiry.isoformat()} {self.strike:g}{self.right}"
        return self.symbol

    @property
    def price_symbol(self) -> str | None:
        """The series whose returns drive this position."""
        if self.instrument_type == "option":
            return self.underlying
        if self.proxy:
            return self.proxy
        if (
            self.instrument_type == "cash"
            or self.instrument_type in NEEDS_PROXY_OR_MARK
        ):
            return None
        return self.symbol


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        raise ValueError("true/false is not a value here")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def _num(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("true/false is not a number")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    return float(text)


def parse_position(
    row: dict[str, Any], portfolio: str, where: str, *, today: date
) -> tuple[Position | None, list[tuple[str, str]], bool]:
    """One position checked: (the position or None, its problems, expired).

    An option past its expiry is no problem, so a book that held one still
    saves; it comes back ``expired``, for the refresh to leave out and say so.
    """
    problems: list[tuple[str, str]] = []
    if not isinstance(row, dict):
        return None, [(where, "each position is an object of fields")], False
    unknown = sorted(set(row) - set(FIELDS))
    if unknown:
        problems.append(
            (
                where,
                f"unknown field(s) {', '.join(unknown)}; the fields are {', '.join(FIELDS)}",
            )
        )
    try:
        get = {name: _text(row.get(name)) for name in FIELDS}
    except ValueError as e:
        return None, problems + [(where, str(e))], False
    symbol, itype = get["symbol"], get["instrument_type"].lower()
    if not symbol:
        return None, problems + [(where, "symbol is empty")], False
    where = f"{where} ({symbol})"
    if itype not in INSTRUMENT_TYPES:
        problems.append(
            (
                where,
                f"instrument_type {itype!r} is not one of {', '.join(sorted(INSTRUMENT_TYPES))}",
            )
        )
        return None, problems, False
    for name, limit in _TEXT_MAX.items():
        if len(get[name]) > limit:
            problems.append((where, f"{name} is longer than {limit} characters"))
    try:
        quantity = _num(row.get("quantity"))
        strike = _num(row.get("strike"))
        multiplier = _num(row.get("multiplier"))
        mark = _num(row.get("mark_price"))
        duration = _num(row.get("duration"))
    except ValueError as e:
        return (
            None,
            problems + [(where, f"a numeric field does not parse ({e})")],
            False,
        )
    if quantity is None or quantity == 0:
        return (
            None,
            problems
            + [(where, "quantity must be a non-zero number (negative = short)")],
            False,
        )
    if multiplier is not None and multiplier <= 0:
        problems.append((where, "multiplier must be positive"))
    if mark is not None and mark < 0:
        problems.append((where, "mark_price must not be negative"))
    currency = (get["currency"] or "USD").upper()
    if not re.fullmatch(r"[A-Z]{3}", currency):
        problems.append((where, f"currency {currency!r} is not a 3-letter code"))

    expiry = right = None
    expired = False
    underlying = get["underlying"].upper() or None
    if itype == "option":
        if strike is None or strike <= 0:
            problems.append((where, "an option needs a positive strike"))
        try:
            expiry = date.fromisoformat(get["expiry"])
        except ValueError:
            problems.append(
                (where, f"option expiry {get['expiry']!r} is not YYYY-MM-DD")
            )
        else:
            expired = expiry <= today
        raw_right = get["right"].upper()
        right = {"C": "C", "CALL": "C", "P": "P", "PUT": "P"}.get(raw_right)
        if right is None:
            problems.append((where, f"option right {raw_right!r} must be C or P"))
        if not underlying:
            problems.append((where, "an option needs an underlying"))
        if multiplier is None:
            multiplier = 100.0
    elif any(get[c] for c in ("strike", "expiry", "right")):
        problems.append((where, "strike, expiry and right are for options only"))
    if itype == "future" and multiplier is None:
        problems.append((where, "a future needs its contract multiplier"))
    if itype in NEEDS_PROXY_OR_MARK and not get["proxy"] and mark is None:
        problems.append(
            (where, f"a {itype} needs a proxy (a priced symbol) or a mark_price")
        )
    if itype == "cash" and mark is None:
        mark = 1.0
    if problems:
        return None, problems, False
    position = Position(
        portfolio=portfolio,
        symbol=symbol if itype == "option" else symbol.upper(),
        instrument_type=itype,
        quantity=quantity,
        strike=strike,
        expiry=expiry,
        right=right,
        underlying=underlying,
        multiplier=multiplier if multiplier is not None else 1.0,
        strategy=get["strategy"],
        theme=get["theme"],
        proxy=get["proxy"].upper() or None,
        mark_price=mark,
        currency=currency,
        notes=get["notes"],
        duration=duration,
    )
    return position, [], expired
