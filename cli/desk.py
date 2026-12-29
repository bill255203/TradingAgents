"""The trade desk's commands. Nothing here places an order."""

from __future__ import annotations

import json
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
THEME = typer.Option("", "--theme", help="Sector or theme tag of a name the book does not hold yet")
ETF = typer.Option(False, "--etf", help="The name is an ETF, not a single stock")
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


def _money(x) -> str:
    return "n/a" if x is None else f"{x:,.0f}"


def _share(x, nav) -> str:
    return "n/a" if x is None or not nav else f"{x / nav:.1%}"


def _show_risk(book) -> None:
    f, nav = book.figures, book.nav
    s, var = f["summary"], f["var"]
    rows = [(label, _money(x), _share(x, nav)) for label, x in (
        ("Gross exposure", s["gross_exposure"]), ("Net exposure", s["net_exposure"]),
        ("Beta-adjusted exposure", s["beta_adjusted_exposure"]),
        ("VaR 99%, 1 day", var["value"]), ("Expected shortfall 99%, 1 day", var["es"]))]
    rows += [(f"Stress: {x['name']}", _money(x["pnl"]), _share(x["pnl"], nav)) for x in f["stress"]]
    _table(f"Risk, PROVISIONAL 暫定 (prices {s['prices_as_of']}; NAV {_money(nav)}: {book.nav_source})",
           rows, "", "USD", "of NAV")
    _table("Holdings by size", [
        (h["key"], f"{h['quantity']:,.10g}", _money(h["exposure"]), _share(h["exposure"], nav),
         "n/a" if h["beta"] is None else f"{h['beta']:.2f}", h["price_source"] or "")
        for h in sorted(f["holdings"], key=lambda h: -abs(h["exposure"] or 0))[:15]],
        "", "Quantity", "Exposure", "of NAV", "Beta", "Priced from")
    if any(h["instrument_type"] == "option" for h in f["holdings"]):
        _table("Option Greeks, USD", [(k, _money(v)) for k, v in f["greeks"].items()])
    if f["factors"]:
        t = f["factors"]["t_stats"]
        _table(f"Factor betas on gross ({f['factors']['start']} to {f['factors']['end']}; |t| above 2 stands out)",
               [(k, f"{b:.2f}", "n/a" if t[k] is None else f"{t[k]:.1f}") for k, b in f["factors"]["betas"].items()],
               "", "Beta", "t")
    for line in [*book.notes, *(f"{g['symbol']}: {g['issue']}" for g in f["gaps"])]:
        console.print(f"[yellow]Note:[/yellow] {escape(line)}")


def risk(
    portfolio: str = typer.Option(..., "--portfolio", help="JSON file with holdings and cash"),
    as_json: bool = typer.Option(False, "--json", help="Print every figure as JSON"),
):
    """A portfolio's risk: exposure, VaR, stress scenarios, Greeks and factors. No model needed."""
    from tradingagents.risk.book import RiskBook

    with _plain_errors():
        book = RiskBook.load(load_portfolio(portfolio))
    if as_json:
        typer.echo(json.dumps({"nav": book.nav, "nav_source": book.nav_source, **book.figures}, ensure_ascii=False, indent=1))
    else:
        _show_risk(book)


def _show_change(before: dict, after: dict, title: str) -> None:
    _table(title, [(k, _money(before[k]), _money(after[k])) for k in before], "USD, provisional 暫定", "Before", "After")


def _show_trade_review(review, qty: int, problems: list[str], label: str) -> None:
    rows = [("Decision", review.decision.upper()), ("Quantity let through", f"{qty:,}")]
    rows += [("Reason", r) for r in review.reasons] + [("Warning", w) for w in review.warnings]
    rows += [("PROBLEM", p) for p in problems] + [("Answered by", label)]
    _table("Risk manager's review", rows)


def risk_review(
    portfolio: str = typer.Option(..., "--portfolio", help="JSON file with holdings and cash"),
    symbol: str = typer.Option(None, "--symbol", help="Review a trade in this symbol instead of the whole book"),
    quantity: int = typer.Option(0, "--quantity", help="The trade's shares, buy + sell -"),
    theme: str = THEME,
    etf: bool = ETF,
    canned: str = CANNED,
):
    """The risk manager alone: what matters in a book and what to change, or a review of one trade."""
    from tradingagents.desk import risk_manager as rm
    from tradingagents.desk.trader import tradable_symbol
    from tradingagents.risk.book import RiskBook

    with _plain_errors():
        if bool(symbol) != bool(quantity):
            raise ValueError("a trade needs both --symbol and --quantity")
        symbol = tradable_symbol(symbol) if symbol else None
        llm, label = desk_llm(DEFAULT_CONFIG, "deep", canned)
        book = RiskBook.load(load_portfolio(portfolio), (symbol,) if symbol else ())
        if symbol:
            after = book.after(symbol, quantity, instrument_type="etf" if etf else "equity", theme=theme)
            review = rm.review_trade(llm, book, {"symbol": symbol, "quantity": quantity}, after)
        else:
            review, changes = rm.review_book(llm, book)
    if symbol:
        _show_change(rm.headline_figures(book.figures), rm.headline_figures(after), f"{symbol} {quantity:+,}")
        qty, problems = rm.check_review(review, abs(quantity))
        _show_trade_review(review, qty, problems, label)
        if problems:
            raise typer.Exit(code=1)
        return
    _show_risk(book)
    _table("Risk manager's read", [("Headline", review.headline), *(("Concern", c) for c in review.concerns),
                                   ("Answered by", label)])
    for c in changes:
        title = f"Suggestion: {c['symbol']} {c['quantity_change']:+,} ({c['why']})"
        if "problem" in c:
            console.print(f"[yellow]{escape(title)}: {escape(c['problem'])}[/yellow]")
        else:
            _show_change(c["before"], c["after"], title)


def register(app: typer.Typer) -> None:
    app.command()(propose)
    app.command()(risk)
    app.command()(risk_review)
