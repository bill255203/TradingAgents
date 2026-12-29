"""The caller's portfolio file as the risk engine reads it, before and after a trade."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.portfolio import PortfolioContext, Position as Holding

from . import limits as lim
from .engine import MarketData, compute_portfolio
from .market import fetch_market_data
from .positions import PortfolioValidationError, Position, parse_position

NAME = "book"


def _symbol(h: Holding, kind: str | None) -> tuple[str, str]:
    """(Yahoo symbol, instrument type) of a holding. A name that is also an alias of a future,
    a currency pair or an index (WTI, GOLD) is refused until the file says which it is."""
    raw = h.ticker.strip().upper()
    symbol = normalize_symbol(raw)
    if kind is None:
        if symbol.endswith("-USD"):
            return symbol, "crypto"
        if symbol != raw and any(c in symbol for c in "=^"):
            raise ValueError(f"could be the stock {raw} or {symbol}; give its instrument_type")
        return symbol, "equity"
    if kind in ("equity", "etf", "option") and any(c in symbol for c in "=^"):
        return raw, kind
    return symbol, kind


def _currency(h: Holding, symbol: str) -> str:
    if h.currency:
        return h.currency.strip().upper()
    if "." in symbol:
        raise ValueError("is not a US listing; give the currency it is quoted in, e.g. HKD")
    return "USD"


def to_positions(portfolio: PortfolioContext) -> tuple[list[Position], list[str]]:
    """The holdings as engine positions, cash included, and the expired options left out.
    Every problem in the file is raised at once."""
    problems: list[tuple[str, str]] = []
    expired: list[str] = []
    merged: dict[str, Position] = {}
    ccy = (portfolio.currency or "USD").strip().upper()
    if portfolio.nav and ccy != "USD":
        problems.append(("nav", "is in USD; leave it out of a file kept in another currency"))
    rows: list[tuple[str, dict[str, Any]]] = []
    for i, h in enumerate(portfolio.positions):
        where = f"positions[{i}] ({h.ticker})"
        if not h.quantity:
            continue  # a closed line
        kind = (h.instrument_type or "").strip().lower() or None
        try:
            symbol, kind = _symbol(h, kind)
            currency = _currency(h, symbol)
        except ValueError as exc:
            problems.append((where, str(exc)))
            continue
        if symbol.endswith(".L") and h.mark_price is None:
            problems.append((where, "London prices come in pence; give a mark_price in pounds"))
            continue
        row = {k: getattr(h, k) for k in ("quantity", "strike", "expiry", "right", "multiplier", "strategy",
                                          "theme", "proxy", "mark_price", "duration")}
        row |= {"symbol": symbol, "instrument_type": kind, "currency": currency}
        if kind == "option":
            row["underlying"] = symbol
        rows.append((where, row))
    if portfolio.cash:
        rows.append(("cash", {"symbol": f"CASH_{ccy}", "instrument_type": "cash",
                              "quantity": portfolio.cash, "currency": ccy}))
    for where, row in rows:
        position, found, is_expired = parse_position(row, NAME, where, today=date.today())
        problems += found
        if position is None:
            continue
        if is_expired:
            expired.append(f"{position.key} expired; left out")
        elif position.key in merged:  # one instrument on two lines
            held = merged[position.key]
            merged[position.key] = replace(held, quantity=held.quantity + position.quantity)
        else:
            merged[position.key] = position
    if problems:
        raise PortfolioValidationError(problems)
    return [p for p in merged.values() if p.quantity], expired


@dataclass
class RiskBook:
    """One portfolio with its market data, measured as it is and after a trade."""

    positions: list[Position]
    md: MarketData
    nav: float | None
    nav_source: str
    figures: dict[str, Any]
    limits: dict[str, Any]
    daily_pnl: list[float] | None = None
    notes: list[str] = field(default_factory=list)

    @classmethod
    def load(
        cls, portfolio: PortfolioContext, config_limits: dict[str, Any], extra: tuple[str, ...] = (), *,
        factors: bool = True,
    ) -> RiskBook:
        """``config_limits``: the config's ``risk_limits``, under the file's own. ``extra``: symbols
        a trade may be measured in."""
        checked, problems = lim.parse_limits(config_limits, "risk_limits")
        if problems:
            raise PortfolioValidationError(problems)
        positions, notes = to_positions(portfolio)
        md = fetch_market_data(positions, extra, factors=factors)
        figures = compute_portfolio(NAME, positions, md)
        if factors and md.factors is None:
            notes.append("the Kenneth French data library could not be reached; no factor exposure")
        nav, source = portfolio.nav, "the portfolio file"
        if nav is None and portfolio.cash is not None:
            nav, source = figures["summary"]["market_value"], "cash plus the holdings' value"
            missing = [h["key"] for h in figures["holdings"] if h["market_value"] is None]
            if missing:
                source += f" (without {', '.join(missing)}, which have no price)"
        if not nav or nav <= 0:
            nav, source = figures["summary"]["gross_exposure"] or None, "ASSUMED: gross exposure (put nav or cash in the file)"
        return cls(positions, md, nav, source, figures, lim.effective(checked, portfolio.limits),
                   portfolio.daily_pnl, notes)

    def held(self, symbol: str) -> Position | None:
        """The stock or ETF line in ``symbol``; its options are lines of their own."""
        return next((p for p in self.positions if p.key == symbol and p.instrument_type != "option"), None)

    def after(self, symbol: str, quantity: float, *, instrument_type: str = "equity", theme: str = "") -> dict[str, Any]:
        """The figures after buying (+) or selling (-) ``quantity`` of a USD-priced symbol. NAV does
        not change: the trade swaps cash for the holding at the same price. A held line keeps its
        own type and theme."""
        if symbol not in self.md.closes:
            raise ValueError(f"no prices for {symbol}")
        held = self.held(symbol)
        rest = [p for p in self.positions if p is not held]
        line = (replace(held, quantity=held.quantity + quantity) if held else
                Position(NAME, symbol, instrument_type, quantity, theme=theme))
        return compute_portfolio(NAME, [*rest, line] if line.quantity else rest, self.md)

    def limit_rows(self, figures: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Each limit with its value and status: the book's, or those of ``figures`` after a trade."""
        measured = lim.measure(figures or self.figures, self.nav, self.nav_source, self.daily_pnl)
        return lim.check(measured, self.limits)

    def check_trade(self, symbol: str, quantity: float, *, instrument_type: str = "equity", theme: str = "") -> dict[str, Any]:
        """Whether a trade may go through: ``decision`` (ok, warn, block), ``reasons``, ``warnings``,
        and the limit rows and figures after it."""
        if not self.nav:
            raise ValueError("the book has no value to measure limits against; put nav or cash in the file")
        after = self.after(symbol, quantity, instrument_type=instrument_type, theme=theme)
        rows = self.limit_rows(after)
        grows = after["summary"]["gross_exposure"] > self.figures["summary"]["gross_exposure"] + 1e-6
        verdict = lim.pre_trade(self.limit_rows(), rows, adds_risk=grows)
        held = self.held(symbol)
        for what, now, then in self._traded(symbol, held.theme if held else theme, after):
            # The rows show only the largest name and theme, so growing a second one past
            # block would pass unseen while a larger one is already over.
            level = self.limits[what]["block"]
            if abs(then) > abs(now) + 1e-6 and abs(then) / self.nav >= level and not any(
                    r.startswith(what) for r in verdict["reasons"]):
                verdict["decision"] = "block"
                verdict["reasons"].append(f"{what} {abs(then) / self.nav:.1%} of NAV, this trade's own, past block {level:.1%}")
        if grows and not (held.theme if held else theme):
            verdict["warnings"].append(f"{symbol} has no theme tag, so the theme limit does not see it")
        new_gaps = [g for g in after["gaps"] if g["symbol"] == symbol and g not in self.figures["gaps"]]
        verdict["warnings"] += [f"{g['symbol']}: {g['issue']}" for g in new_gaps]
        if verdict["warnings"] and verdict["decision"] == "ok":
            verdict["decision"] = "warn"
        return {**verdict, "rows": rows, "figures": after}

    def _traded(self, symbol: str, theme: str, after: dict[str, Any]) -> list[tuple[str, float, float]]:
        """(limit, exposure before, after) of the traded name, with its options, and of its theme."""
        def name(f: dict[str, Any]) -> float:
            return sum(h["exposure"] or 0.0 for h in f["holdings"]
                       if h["instrument_type"] in ("equity", "option") and lim._name(h) == symbol)

        out = [("single_name", name(self.figures), name(after))]
        if theme:
            out.append(("sector_net", self.figures["by_theme"].get(theme, 0.0), after["by_theme"].get(theme, 0.0)))
        return out

    def largest_allowed(self, symbol: str, quantity: int, **kw: Any) -> int:
        """The largest whole size, up to ``quantity`` and the same side, that is not blocked; 0 if none."""
        sign, low, high = (1 if quantity > 0 else -1), 0, abs(quantity)
        if self.check_trade(symbol, quantity, **kw)["decision"] != "block":
            return quantity
        while high - low > 1:  # low passes (or is 0), high is blocked
            mid = (low + high) // 2
            if self.check_trade(symbol, sign * mid, **kw)["decision"] == "block":
                high = mid
            else:
                low = mid
        return sign * low
