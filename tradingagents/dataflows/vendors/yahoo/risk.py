"""What the risk code reads from Yahoo: many daily close series at once.

An outage raises ``VendorUnavailableError``: a holding dropped because a request failed would
make the book look safer than it is. A symbol Yahoo has no prices for is left out.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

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
