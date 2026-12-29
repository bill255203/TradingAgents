"""Trade sizing. Moved from LangAlpha's nyu_risk pack (``quantkit.trade_plan``, Apache-2.0).

Changed: the sizing numbers always come from the caller (the config), never from a default here.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def trade_plan(
    prices: pd.Series, side: str, capital: float, sizing: dict[str, Any], *, lot: int = 1
) -> dict[str, Any]:
    """Size one trade so that hitting its stop loses ``risk_per_trade`` of ``capital``.

    The stop sits ``stop_vol_mult`` daily standard deviations of the last ``vol_window``
    closes' returns away from the last close (below for a buy, above for a sell). Quantity is
    the risk budget over the stop distance, rounded down to ``lot``, then capped so the
    position is at most ``max_weight`` of ``capital``; ``capped`` says when the cap bound.
    A proposal's arithmetic, not an order.
    """
    risk_pct, stop_mult = sizing["risk_per_trade"], sizing["stop_vol_mult"]
    window, max_weight = int(sizing["vol_window"]), sizing["max_weight"]
    if side not in ("buy", "sell"):
        raise ValueError("side is 'buy' or 'sell'")
    if capital <= 0:
        raise ValueError("capital must be positive")
    px = prices.dropna()
    if len(px) < window + 1:
        raise ValueError(f"need at least {window + 1} closes, got {len(px)}")
    entry = float(px.iloc[-1])
    daily_vol = float(px.pct_change().iloc[-window:].std())
    distance = stop_mult * daily_vol * entry
    if not distance > 0:
        raise ValueError("no price movement in the window; cannot set a stop")
    stop = entry - distance if side == "buy" else entry + distance
    if stop <= 0:
        raise ValueError("the stop would be at or below zero; the name is too volatile to size this way")
    budget = risk_pct * capital
    by_risk = int(budget / distance // lot * lot)
    by_cap = int(max_weight * capital / entry // lot * lot)
    qty = min(by_risk, by_cap)
    return {
        "side": side,
        "entry": round(entry, 4),
        "stop": round(stop, 4),
        "stop_pct": round(distance / entry, 4),
        "quantity": qty,
        "notional": round(qty * entry, 2),
        "weight": round(qty * entry / capital, 4),
        "risk_at_stop": round(qty * distance, 2),
        "capital": round(capital, 2),
        "daily_vol": round(daily_vol, 5),
        "capped": by_cap < by_risk,
        "sizing": dict(sizing),
        "prices_as_of": px.index[-1].date().isoformat(),
    }
