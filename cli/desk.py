"""The trade desk's commands. Nothing here places an order."""

from __future__ import annotations

import getpass
import json
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import typer
from rich.markup import escape
from rich.table import Table

from cli.display import console
from tradingagents.dataflows.errors import VendorError
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.desk.llm import DeskError, desk_llm
from tradingagents.portfolio import load_portfolio
from tradingagents.risk.limits import effective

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
            llm, ticker, capital, effective(DEFAULT_CONFIG["risk_limits"], book.limits if book else None)["sizing"],
            holdings=book.render(ticker) if book else "", idea=idea,
            research=Path(research).read_text(encoding="utf-8") if research else "",
        )
    _show_proposal(result, label)


def _money(x) -> str:
    return "n/a" if x is None else f"{x:,.0f}"


def _share(x, nav) -> str:
    return "n/a" if x is None or not nav else f"{x / nav:.1%}"


def _show_limits(rows: list[dict], title: str, before: list[dict] | None = None) -> None:
    def pct(x):
        return "n/a" if x is None else f"{x:.1%}"

    was = {r["limit"]: r["value"] for r in before or []}
    colour = {"ok": "green", "warn": "yellow", "block": "red"}
    table = Table(title=title, title_justify="left")
    for h in ("Limit", *(["Before", "After"] if before else ["Now"]), "Warn", "Block", "Status", "On"):
        table.add_column(h)
    for r in rows:
        cells = [r["limit"], *([pct(was.get(r["limit"]))] if before else []), pct(r["value"]), pct(r["warn"]), pct(r["block"])]
        c = colour.get(r["status"], "dim")
        table.add_row(*cells, f"[{c}]{r['status']}[/{c}]", escape(r["on"] or ""))
    console.print(table)


def _show_verdict(checked: dict, allowed: int, quantity: int) -> None:
    rows = [("Verdict", checked["decision"].upper())]
    rows += [("Blocked by", r) for r in checked["reasons"]] + [("Warning", w) for w in checked["warnings"]]
    if allowed != quantity:
        rows.append(("Largest size allowed", f"{abs(allowed):,}"))
    _table("Limits check (program, not a model)", rows)


LIMITS_TITLE = "Risk limits, shares of NAV, PROVISIONAL 暫定"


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
        book = RiskBook.load(load_portfolio(portfolio), DEFAULT_CONFIG["risk_limits"])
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
        book = RiskBook.load(load_portfolio(portfolio), DEFAULT_CONFIG["risk_limits"], (symbol,) if symbol else ())
        if symbol:
            kw = {"instrument_type": "etf" if etf else "equity", "theme": theme}
            checked, allowed = book.check_trade(symbol, quantity, **kw), book.largest_allowed(symbol, quantity, **kw)
            review = rm.review_trade(llm, book, {"symbol": symbol, "quantity": quantity}, checked, allowed)
        else:
            review, changes = rm.review_book(llm, book)
    if symbol:
        _show_change(rm.headline_figures(book.figures), rm.headline_figures(checked["figures"]), f"{symbol} {quantity:+,}")
        _show_limits(checked["rows"], LIMITS_TITLE, book.limit_rows())
        _show_verdict(checked, allowed, quantity)
        qty, problems = rm.check_review(review, abs(quantity), abs(allowed))
        _show_trade_review(review, qty, problems, label)
        if problems:
            raise typer.Exit(code=1)
        return
    _show_risk(book)
    _show_limits(book.limit_rows(), LIMITS_TITLE)
    _table("Risk manager's read", [("Headline", review.headline), *(("Concern", c) for c in review.concerns),
                                   ("Answered by", label)])
    for c in changes:
        title = f"Suggestion: {c['symbol']} {c['quantity_change']:+,} ({c['why']})"
        if "problem" in c:
            console.print(f"[yellow]{escape(title)}: {escape(c['problem'])}[/yellow]")
        else:
            _show_change(c["before"], c["after"], title)


def limits(
    portfolio: str = typer.Option(..., "--portfolio", help="JSON file with holdings and cash"),
    symbol: str = typer.Option(None, "--symbol", help="Check a trade in this symbol too"),
    quantity: int = typer.Option(0, "--quantity", help="The trade's shares, buy + sell -"),
    theme: str = THEME,
    etf: bool = ETF,
):
    """A portfolio against its risk limits, and whether a trade may go through. No model needed.

    Exits with code 2 when the trade is blocked.
    """
    from tradingagents.desk.trader import tradable_symbol
    from tradingagents.risk.book import RiskBook

    with _plain_errors():
        if bool(symbol) != bool(quantity):
            raise ValueError("a trade needs both --symbol and --quantity")
        symbol = tradable_symbol(symbol) if symbol else None
        book = RiskBook.load(load_portfolio(portfolio), DEFAULT_CONFIG["risk_limits"], (symbol,) if symbol else (), factors=False)
        if symbol:
            kw = {"instrument_type": "etf" if etf else "equity", "theme": theme}
            checked, allowed = book.check_trade(symbol, quantity, **kw), book.largest_allowed(symbol, quantity, **kw)
    console.print(f"NAV {_money(book.nav)} ({escape(book.nav_source)})")
    if not symbol:
        _show_limits(book.limit_rows(), LIMITS_TITLE)
        return
    _show_limits(checked["rows"], f"{LIMITS_TITLE}: {symbol} {quantity:+,}", book.limit_rows())
    _show_verdict(checked, allowed, quantity)
    if checked["decision"] == "block":
        raise typer.Exit(code=2)


def _ask_person(order: dict) -> tuple[str, str]:
    """(status, what was typed). Only an exact phrase typed at a terminal approves; a pipe, a
    script's input, Enter, or Ctrl-C never does, and there is no flag that answers for a person."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        console.print("[yellow]Not at a terminal, so nobody can approve. Nothing was approved.[/yellow]")
        return "awaiting_approval", ""
    phrase = f"approve {order['symbol']} {order['quantity']}"
    console.print(f"\nA person decides. Type [bold]{escape(phrase)}[/bold] to approve; anything else declines.")
    try:
        typed = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        typed = ""
    return ("approved" if typed.lower() == phrase.lower() else "declined"), typed


def desk(
    ticker: str = typer.Argument(..., help="A US-listed stock or ETF, e.g. NVDA"),
    portfolio: str = typer.Option(..., "--portfolio", help="JSON file with holdings and cash"),
    idea: str = IDEA,
    research: str = RESEARCH,
    theme: str = THEME,
    etf: bool = ETF,
    canned: str = CANNED,
):
    """The whole desk: trader, limits, risk manager, checks, then your approval. Places no order."""
    from tradingagents.desk import chain

    with _plain_errors():
        context = load_portfolio(portfolio)
        text = Path(research).read_text(encoding="utf-8") if research else ""
        trader_llm, trader_label = desk_llm(DEFAULT_CONFIG, "quick", canned)
        risk_llm, risk_label = desk_llm(DEFAULT_CONFIG, "deep", canned)
        result = chain.run(trader_llm, risk_llm, context, ticker, DEFAULT_CONFIG, theme=theme, etf=etf, idea=idea,
                           research=text, step=lambda line: console.print(f"[dim]{line}...[/dim]"))
    result |= {"answered_by": {"trader": trader_label, "risk_manager": risk_label}, "demo": bool(canned)}

    _show_proposal(result["proposal"], trader_label)
    if cut := result.get("cut_by_limits"):
        console.print(f"[yellow]The limits cut the size from {cut['from']:,} to {cut['to']:,} shares.[/yellow]")
    if checked := result.get("checked"):
        _show_limits(checked["rows"], LIMITS_TITLE, result["limits_now"])
    if review := result.get("review"):
        rows = [("Decision", review["decision"].upper())]
        rows += [("Reason", r) for r in review["reasons"]] + [("Warning", w) for w in review["warnings"]]
        _table("Risk manager's review", [*rows, ("Answered by", risk_label)])
    lines = [("Blocked by", r) for r in (checked or {}).get("reasons", [])]
    lines += [("Warning", w) for w in (checked or {}).get("warnings", [])]
    lines += [("PROBLEM", p) for p in result.get("problems", [])] + [("Note", n) for n in result["notes"]]
    if lines:
        _table("Checks (program, not a model)", lines)
    if result["status"] == "awaiting_approval":
        o = result["order"]
        _table("For your decision", [
            ("Trade", f"{o['side'].upper()} {o['quantity']:,} {o['symbol']} at about {o['entry']:,.2f}, stop {o['stop']:,.2f}"),
            ("Size", f"${o['notional']:,.0f}, {o['weight']:.1%} of NAV; ${o['risk_at_stop']:,.0f} lost at the stop"),
            ("Position", f"{result['held_before']:,.10g} -> {o['held_after']:,.10g} shares"),
            ("Limits", f"{checked['decision']} (numbers PROVISIONAL 暫定)"),
            *([("DEMO", "canned answers, not a model's judgement")] if canned else [])])
        result["status"], typed = _ask_person(o)
        if result["status"] != "awaiting_approval":
            result["person"] = {"user": getpass.getuser(), "typed": typed,
                                "at": datetime.now().astimezone().isoformat(timespec="seconds")}
    with _plain_errors():
        path = chain.save(result, Path(DEFAULT_CONFIG["results_dir"]) / "desk")
    console.print(f"Status: [bold]{result['status']}[/bold]. No order was placed. Saved to {escape(str(path))}", soft_wrap=True)


def register(app: typer.Typer) -> None:
    app.command()(propose)
    app.command()(risk)
    app.command()(risk_review)
    app.command()(limits)
    app.command()(desk)
