"""What the risk code reads from Yahoo: many daily close series at once.

An outage raises ``VendorUnavailableError``: a holding dropped because a request failed would
make the book look safer than it is. A symbol Yahoo has no prices for is left out.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yfinance as yf

from .common import yf_retry
from .market import get_closes


def fetch_closes(symbols: list[str], start: str, end: str) -> dict[str, pd.Series]:
    """Adjusted daily closes from ``start`` up to, not including, ``end``, by symbol."""
    names = list(dict.fromkeys(symbols))

    def one(symbol: str) -> pd.Series:
        s = get_closes(symbol, start, end).dropna()
        if not s.empty:
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        return s

    with ThreadPoolExecutor(max_workers=8) as pool:
        got = dict(zip(names, pool.map(one, names), strict=True))
    return {k: s.astype(float) for k, s in got.items() if not s.empty}


def fetch_option_quotes(wanted: list[tuple[str, str, str, float, str]]) -> dict[str, dict[str, float | None]]:
    """Last, bid, ask, change and implied vol by key, for ``(key, underlying, expiry, strike, right)``.

    Moved from LangAlpha's nyu_risk pack (``refresh.fetch_option_quotes``, Apache-2.0). A contract
    with no quote is left out; the engine then prices it from its model and says so.
    """
    quotes: dict[str, dict[str, float | None]] = {}
    for underlying, expiry in dict.fromkeys((w[1], w[2]) for w in wanted):
        ticker = yf.Ticker(underlying)
        listed = yf_retry(lambda t=ticker: t.options) or ()
        if expiry not in listed:
            continue
        chain = yf_retry(lambda t=ticker, e=expiry: t.option_chain(e))
        if chain is None:
            continue
        for key, u, e, strike, right in wanted:
            if (u, e) != (underlying, expiry):
                continue
            table = chain.calls if right == "C" else chain.puts
            rows = table[(table["strike"] - strike).abs() < 1e-6]
            if rows.empty:
                continue
            row = rows.iloc[0]
            quotes[key] = {
                field: float(row[col]) if col in row and pd.notna(row[col]) else None
                for field, col in (("last", "lastPrice"), ("bid", "bid"), ("ask", "ask"),
                                   ("change", "change"), ("iv", "impliedVolatility"))
            }
    return quotes
