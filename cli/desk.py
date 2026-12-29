"""The trade desk's commands. Nothing here places an order."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import typer
from rich.markup import escape
from rich.table import Table

from cli.display import console
from tradingagents.dataflows.errors import VendorError
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.desk.llm import DeskError, desk_llm
from tradingagents.portfolio import load_portfolio

PORTFOLIO = typer.Option(None, "--portfolio", help="JSON file with holdings and cash")
CANNED = typer.Option(None, "--canned", help="Answer from this JSON file instead of a model, to show the flow without a key")
IDEA = typer.Option("", "--idea", help="Your own view, for the trader to weigh")
RESEARCH = typer.Option(None, "--research", help="A saved report to work from, e.g. complete_report.md of a full run")


@contextmanager
def _plain_errors():
    """What went wrong in one line, and exit code 1."""
    try:
        yield
    except (DeskError, VendorError, ValueError, OSError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from None


def _table(title: str, rows: list[tuple], *headers: str) -> None:
    table = Table(title=title, title_justify="left", show_header=bool(headers))
    for i, h in enumerate(headers or ("", "")):
        table.add_column(h, justify="left" if i == 0 or not headers else "right", overflow="fold")
    for row in rows:
        table.add_row(*(escape(str(c)) for c in row))
    console.print(table)


def _show_proposal(p: dict, answered_by: str) -> None:
    rows = [("Symbol", p["symbol"]), ("Side", p["decision"].upper().replace("_", " "))]
    if p["quantity"]:
        rows += [
            ("Quantity", f"{p['quantity']:,} shares (about ${p['notional']:,.0f}, {p['weight']:.1%} of capital)"),
            ("Entry", f"{p['entry']:,.2f} (last price, {p['prices_as_of']})"),
            ("Stop loss", f"{p['stop']:,.2f} ({p['stop_pct']:.1%} away; ${p['risk_at_stop']:,.0f} lost there)"),
        ]
        if p["capped"]:
            rows.append(("Size set by", "the position cap, not the risk budget"))
    elif p["decision"] != "no_trade":
        rows.append(("Quantity", "0: the capital is too small for one share under the sizing rules"))
    rows += [("Horizon", p["horizon"]), ("Rationale", p["rationale"]), ("Invalidated if", p["invalidated_if"]),
             ("Answered by", answered_by), ("Status", "PROPOSAL ONLY, not placed")]
    _table("Trade proposal", rows)


def propose(
    ticker: str = typer.Argument(..., help="A US-listed stock or ETF, e.g. NVDA"),
    portfolio: str = PORTFOLIO,
    capital: float = typer.Option(1_000_000, "--capital", help="USD to size against"),
    idea: str = IDEA,
    research: str = RESEARCH,
    canned: str = CANNED,
):
    """The trader alone: direction, quantity, stop and reasons for one name."""
    from tradingagents.desk import trader

    with _plain_errors():
        book = load_portfolio(portfolio) if portfolio else None
        llm, label = desk_llm(DEFAULT_CONFIG, "quick", canned)
        result = trader.propose(
            llm, ticker, capital, DEFAULT_CONFIG["risk_limits"]["sizing"],
            holdings=book.render(ticker) if book else "", idea=idea,
            research=Path(research).read_text(encoding="utf-8") if research else "",
        )
    _show_proposal(result, label)


def register(app: typer.Typer) -> None:
    app.command()(propose)
