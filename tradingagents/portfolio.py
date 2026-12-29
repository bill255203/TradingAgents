"""The caller's book, as the decision agents see it.

Optional input to a run: what is held, at what average price, and how much cash
is free. Without it the agents cannot tell adding to a full position from
opening a new one. Three states are distinct and must stay so: a position, a
flat book, and no context at all, since treating "not provided" as "flat" would
invent a fact about the caller's account.

Broker-neutral by construction: quantities are generic units and the currency is
whatever label the caller passes, so nothing here implies a venue or an
execution path.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.risk.limits import parse_limits


class Position(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    ticker: str = Field(description="Instrument symbol, e.g. AAPL")
    quantity: float = Field(description="Signed units held; negative is short")
    average_price: float | None = Field(default=None, description="Average entry price per unit")
    # What the risk figures need beyond a plain stock (tradingagents/risk). All optional: a
    # file without them reads as before, each line a stock or, for a -USD pair, a coin.
    instrument_type: str | None = Field(
        default=None, description="equity, etf, option, future, bond, fx, crypto, cash or other")
    strike: float | None = Field(default=None, description="Option strike; ticker is then the underlying")
    expiry: str | None = Field(default=None, description="Option expiry, YYYY-MM-DD")
    right: str | None = Field(default=None, description="Option right, C or P")
    multiplier: float | None = Field(default=None, description="Contract multiplier; 100 for an option")
    strategy: str | None = Field(default=None, description="Strategy tag")
    theme: str | None = Field(default=None, description="Sector or theme tag, for the theme limit")
    proxy: str | None = Field(default=None, description="A priced symbol standing in for this one")
    mark_price: float | None = Field(default=None, description="Price to use instead of the market's")
    currency: str | None = Field(default=None, description="Quote currency; needed for a non-US listing")
    duration: float | None = Field(default=None, description="Modified duration, for the rates shock")

    @property
    def contract(self) -> str:
        """An option's terms, so its contracts do not read as shares; else empty."""
        if (self.instrument_type or "").lower() != "option":
            return ""
        return f" {self.expiry} {self.strike:g}{(self.right or '').upper()[:1]} option" if self.strike else " option"


class PortfolioContext(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    cash: float | None = Field(default=None, description="Free cash available")
    currency: str | None = Field(default=None, description="Currency label for cash and prices")
    positions: list[Position] = Field(default_factory=list)
    nav: float | None = Field(
        default=None, gt=0, description="Net asset value in USD; left out, cash plus the holdings' value")
    limits: dict[str, Any] | None = Field(
        default=None, description="This book's own risk limits, over the config's: {name: {warn, block}}")
    daily_pnl: list[float] | None = Field(
        default=None, description="Recorded daily P&L in USD, oldest first, for the drawdown limit")

    @field_validator("limits")
    @classmethod
    def _known_limits(cls, v):
        parsed, problems = parse_limits(v, "limits")
        if problems:
            raise ValueError("; ".join(f"{where}: {what}" for where, what in problems))
        return parsed or None

    def positions_in(self, ticker: str) -> list[Position]:
        """The holdings of the instrument the run prices for ``ticker``, under any
        broker spelling (BTCUSDT, 700.HK). Holdings keep the spelling they were
        given: a symbol can also name another instrument (WTI the stock)."""
        symbol = normalize_symbol(ticker)
        return [p for p in self.positions if normalize_symbol(p.ticker) == symbol]

    def position_in(self, ticker: str) -> Position | None:
        held = self.positions_in(ticker)
        return held[0] if held else None

    def render(self, ticker: str) -> str:
        """The portfolio block for the decision agents, led by the analyzed instrument."""
        symbol = normalize_symbol(ticker)
        held = self.positions_in(symbol)
        lines = []
        for position in held:
            price = f", average price {position.average_price:,.2f}" if position.average_price is not None else ""
            spelled = position.ticker.strip().upper()
            listed = f" (listed as {position.ticker})" if spelled != symbol else ""
            lines.append(f"- Current position in {symbol}{position.contract}: {position.quantity:,.4g} units{price}{listed}")
        if not held:
            lines.append(f"- No current position in {symbol}")
        if self.cash is not None:
            lines.append(f"- Cash available: {self.cash:,.2f}{' ' + self.currency if self.currency else ''}")
        others = [p for p in self.positions if all(p is not h for h in held)]
        if others:
            lines.append("- Other positions: " + ", ".join(f"{p.ticker.upper()}{p.contract} {p.quantity:,.4g}" for p in others))
        return "Portfolio at the analysis date:\n" + "\n".join(lines)

    def fingerprint(self) -> str:
        """Stable digest of the book, so a changed one cannot resume a stale run."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


def load_portfolio(path: str | Path) -> PortfolioContext:
    """Read a portfolio JSON file, failing before the run rather than mid-graph."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return PortfolioContext.model_validate(data)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"portfolio file {path} is not usable: {exc}") from exc
