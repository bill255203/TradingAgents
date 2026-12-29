"""The desk's chain: trader, limits, risk manager, fixed checks, then a person.

The order and the checks follow LangAlpha's trade-desk workflow (nyu_risk pack, Apache-2.0).
``run`` never approves anything: it ends at ``awaiting_approval`` at most, and only
``cli/desk.py``, reading a person's typing at a terminal, can move a decision past that.
Nothing is ever sent to a broker.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.desk import risk_manager as rm, trader
from tradingagents.desk.llm import DeskError
from tradingagents.portfolio import PortfolioContext
from tradingagents.risk.book import RiskBook


def run(
    trader_llm: Any, risk_llm: Any, portfolio: PortfolioContext, symbol: str, config: dict[str, Any], *,
    theme: str = "", etf: bool = False, idea: str = "", research: str = "",
    step: Callable[[str], None] = lambda _line: None,
) -> dict[str, Any]:
    """One trade through the desk. ``status`` is no_trade, blocked, rejected, failed_checks or
    awaiting_approval, with what each stage said."""
    symbol = trader.tradable_symbol(symbol)
    step("Measuring the book")
    book = RiskBook.load(portfolio, config["risk_limits"], (symbol, trader.BENCHMARK))
    if not book.nav:
        raise DeskError("The book has no value to size against; put nav or cash in the portfolio file.")
    if symbol not in book.md.closes:
        raise DeskError(f"Yahoo has no prices for {symbol}.")
    prices = book.md.closes[[c for c in dict.fromkeys((symbol, trader.BENCHMARK)) if c in book.md.closes]]
    held = book.held(symbol)
    out: dict[str, Any] = {
        "symbol": symbol, "nav": book.nav, "nav_source": book.nav_source, "limits": book.limits,
        "limits_note": "PROVISIONAL (暫定)", "limits_now": book.limit_rows(), "notes": list(book.notes),
        "held_before": held.quantity if held else 0,
    }

    step("Trader: proposing")
    proposal = trader.propose(trader_llm, symbol, book.nav, book.limits["sizing"], px=prices,
                              holdings=portfolio.render(symbol), idea=idea, research=research)
    out["proposal"] = proposal
    if proposal["decision"] == "no_trade" or proposal["quantity"] <= 0:
        return {**out, "status": "no_trade"}

    step("Limits: checking the size")
    sign = 1 if proposal["decision"] == "buy" else -1
    kw = {"instrument_type": "etf" if etf else "equity", "theme": theme}
    as_sized = sign * proposal["quantity"]
    allowed = book.largest_allowed(symbol, as_sized, **kw)
    if not allowed:
        return {**out, "status": "blocked", "checked": _kept(book.check_trade(symbol, as_sized, **kw))}
    out["cut_by_limits"] = {"from": abs(as_sized), "to": abs(allowed)} if allowed != as_sized else None
    checked = book.check_trade(symbol, allowed, **kw)

    step("Risk manager: reviewing")
    trade = {"symbol": symbol, "quantity": allowed, "entry": proposal["entry"], "stop": proposal["stop"],
             "rationale": proposal["rationale"], "invalidated_if": proposal["invalidated_if"]}
    review = rm.review_trade(risk_llm, book, trade, checked, allowed)
    out["review"] = review.model_dump()
    qty, problems = rm.check_review(review, abs(allowed), abs(allowed))
    if review.decision == "reject":
        return {**out, "status": "rejected", "checked": _kept(checked)}
    if problems:
        return {**out, "status": "failed_checks", "problems": problems, "checked": _kept(checked)}

    step("Limits: checking the final size again")
    final = sign * qty
    checked = book.check_trade(symbol, final, **kw)
    out["checked"] = _kept(checked)
    if checked["decision"] == "block":
        return {**out, "status": "failed_checks", "problems": ["the limits block the size the review let through"]}
    entry = proposal["entry"]
    out["order"] = {
        "symbol": symbol, "side": proposal["decision"], "quantity": qty, "entry": entry, "stop": proposal["stop"],
        "notional": round(qty * entry, 2), "weight": round(qty * entry / book.nav, 4),
        "risk_at_stop": round(qty * abs(entry - proposal["stop"]), 2), "held_after": out["held_before"] + final,
    }
    if sign > 0 and portfolio.cash is not None and (portfolio.currency or "USD").upper() == "USD" \
            and qty * entry > portfolio.cash:
        out["checked"]["warnings"].append(f"costs {qty * entry:,.0f}, more than the {portfolio.cash:,.0f} cash in the file")
    if out["held_before"] * out["order"]["held_after"] < 0:
        out["checked"]["warnings"].append("the trade turns the position from long to short, or short to long")
    return {**out, "status": "awaiting_approval"}


def _kept(checked: dict[str, Any]) -> dict[str, Any]:
    """A limits check as the decision file keeps it: the verdict and rows, not every figure."""
    return {"decision": checked["decision"], "reasons": checked["reasons"], "warnings": list(checked["warnings"]),
            "rows": checked["rows"], "figures": rm.headline_figures(checked["figures"])}


def save(result: dict[str, Any], folder: str | Path) -> Path:
    """The decision as a JSON file of its own; an earlier one is never overwritten."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    path = folder / f"{now:%Y-%m-%d_%H%M%S_%f}_{safe_ticker_component(result['symbol'])}.json"
    record = {"saved_at": now.isoformat(timespec="seconds"), "placed": False, **result}
    with path.open("x", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, default=str)
    return path
