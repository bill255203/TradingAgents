"""Puts together the market data the risk engine reads. Moved from LangAlpha's nyu_risk pack
(``refresh.fetch_market_data``, Apache-2.0); changed to TradingAgents' data layer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Any

import pandas as pd

from tradingagents.dataflows.vendors.french import fetch_french_factors
from tradingagents.dataflows.vendors.yahoo.risk import fetch_closes, fetch_option_quotes

from .engine import PARAMS, SCENARIOS, MarketData, OptionQuote, _fx_symbol
from .positions import Position


def fetch_market_data(
    positions: list[Position], extra: tuple[str, ...] = (), *,
    params: dict[str, Any] = PARAMS, scenarios: list[dict[str, Any]] = SCENARIOS, factors: bool = True,
) -> MarketData:
    """Everything ``compute_portfolio`` reads for these positions, and the prices of ``extra``
    symbols, so a trade in one can be measured without another download."""
    today = date.today()
    bench = params["benchmark"]
    priced = {p.price_symbol for p in positions if p.price_symbol} | set(extra) | {bench}
    symbols = priced | {params["rates_series"], params["risk_free_series"]}
    symbols |= {_fx_symbol(p.currency) for p in positions if p.currency != "USD"}
    years = int(params["lookback"].rstrip("y"))
    start = (today - timedelta(days=365 * years + 7)).isoformat()
    # The factor files are the slowest download and on another host, so they run alongside.
    side = ThreadPoolExecutor(max_workers=1)
    french = side.submit(fetch_french_factors, start) if factors else None
    side.shutdown(wait=False)
    closes = pd.DataFrame(fetch_closes(sorted(symbols), start, (today + timedelta(days=1)).isoformat())).sort_index()
    if bench in closes:
        closes = closes.loc[closes[bench].notna()].ffill(limit=5)
    windows = {}
    for s in scenarios:
        if s["kind"] == "historical":
            end = (date.fromisoformat(s["end"]) + timedelta(days=1)).isoformat()
            windows[s["id"]] = pd.DataFrame(fetch_closes(sorted(priced), s["start"], end)).sort_index()
    rf = closes[params["risk_free_series"]].dropna() if params["risk_free_series"] in closes else pd.Series(dtype=float)
    wanted = [(p.key, p.underlying, p.expiry.isoformat(), p.strike, p.right)
              for p in positions if p.instrument_type == "option"]
    return MarketData(
        as_of=today,
        closes=closes,
        windows=windows,
        options={k: OptionQuote(**q) for k, q in fetch_option_quotes(wanted).items()},
        risk_free=float(rf.iloc[-1]) / 100.0 if rf.size else None,
        factors=french.result() if french else None,
    )
