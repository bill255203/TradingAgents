"""The caller's portfolio file as the risk engine reads it, before and after a trade."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.portfolio import PortfolioContext, Position as Holding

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
    notes: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, portfolio: PortfolioContext, extra: tuple[str, ...] = (), *, factors: bool = True) -> RiskBook:
        """``extra``: symbols a trade may be measured in."""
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
        return cls(positions, md, nav, source, figures, notes)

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
