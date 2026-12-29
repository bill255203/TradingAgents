"""Risk limits: what they are, how a book measures against them, and whether a
trade may go through.

Moved from LangAlpha's nyu_risk pack (``limits.py``, Apache-2.0). Changed: the numbers live in
``PROVISIONAL_RISK_LIMITS`` (``default_config.py``), a portfolio file may set its own under
``limits``, and the caller works out the NAV.

Every limit is a share of the book's NAV with two levels: ``warn`` (tell the person) and
``block`` (the trade is refused). The numbers are PROVISIONAL (暫定) until the fund sets its own.

A trade is blocked when, after it, a limit is past ``block`` and the trade
made that figure worse. A trade that reduces a breach goes through, so a PM
can always cut risk. Past the drawdown block no trade that adds gross
exposure goes through.

``limits.sizing`` holds how the trader sizes a proposal (risk per trade,
stop distance, window); its position cap is the single-name block level.
Every number here is a starting point to agree with the fund, not a rule.
"""

from __future__ import annotations

from typing import Any

from tradingagents.default_config import PROVISIONAL_RISK_LIMITS

#: name -> (warn, block, what it measures). Shares of NAV.
DEFAULTS: dict[str, dict[str, float]] = {k: dict(v) for k, v in PROVISIONAL_RISK_LIMITS.items() if k != "sizing"}
DESCRIPTIONS = {
    "var_99_1d": "1-day 99% historical VaR",
    "single_name": "largest net exposure to one name (a stock with its options)",
    "sector_net": "largest net exposure to one theme tag",
    "gross": "gross exposure",
    "net": "net exposure, either sign",
    "stress_loss": "worst loss of the fixed stress scenarios",
    "drawdown": "fall of cumulative recorded P&L from its peak (warn: reduce; block: no new risk)",
}
NAMES = tuple(DEFAULTS)
#: How a trade proposal is sized, under ``limits.sizing``: the share of NAV
#: lost if the stop is hit, the stop's distance in daily standard deviations,
#: and the window those are measured over. The position cap is the
#: single-name block level, so the two can never disagree.
SIZING: dict[str, float] = dict(PROVISIONAL_RISK_LIMITS["sizing"])
_SIZING_BOUNDS = {"risk_per_trade": (0.0, 0.1), "stop_vol_mult": (0.0, 10.0), "vol_window": (5, 260)}
#: Every limit is a share of NAV; nothing sensible lies past this.
_MAX = 20.0
_EPS = 1e-9


def parse_limits(value: Any, where: str) -> tuple[dict[str, dict[str, float]], list[tuple[str, str]]]:
    """A ``limits`` entry checked: ``{name: {"warn": x, "block": y}}``, either
    level may be left out (the default stands). Returns (limits, problems)."""
    if value is None:
        return {}, []
    if not isinstance(value, dict):
        return {}, [(where, 'limits is {"<name>": {"warn": <share of NAV>, "block": <share>}}')]
    out: dict[str, dict[str, float]] = {}
    problems: list[tuple[str, str]] = []
    for name, levels in value.items():
        at = f"{where}.{name}"
        if name == "sizing":
            got, found = _parse_sizing(levels, at)
            problems += found
            if got:
                out["sizing"] = got
            continue
        if name not in DEFAULTS:
            problems.append((at, f"unknown limit; the limits are {', '.join(NAMES)}, and sizing"))
            continue
        if not isinstance(levels, dict) or not levels or set(levels) - {"warn", "block"}:
            problems.append((at, 'each limit is {"warn": <share of NAV>, "block": <share>}'))
            continue
        got: dict[str, float] = {}
        for level, x in levels.items():
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x <= _MAX:
                problems.append((f"{at}.{level}", f"a share of NAV above 0 and at most {_MAX:g} (0.1 = 10%)"))
                continue
            got[level] = float(x)
        merged = {**DEFAULTS[name], **got}
        if len(got) == len(levels) and merged["warn"] > merged["block"]:
            problems.append((at, "warn must not be above block"))
            continue
        out[name] = got
    return out, problems


def _parse_sizing(value: Any, where: str) -> tuple[dict[str, float], list[tuple[str, str]]]:
    if not isinstance(value, dict):
        return {}, [(where, 'sizing is {"risk_per_trade": 0.005, "stop_vol_mult": 2, "vol_window": 20}')]
    out: dict[str, float] = {}
    problems = []
    for k, x in value.items():
        if k not in SIZING:
            problems.append((f"{where}.{k}", f"unknown; sizing has {', '.join(SIZING)}"))
            continue
        lo, hi = _SIZING_BOUNDS[k]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not lo < x <= hi:
            problems.append((f"{where}.{k}", f"a number above {lo:g} and at most {hi:g}"))
            continue
        if k == "vol_window" and float(x) != int(x):
            problems.append((f"{where}.{k}", "a whole number of days"))
            continue
        out[k] = int(x) if k == "vol_window" else float(x)
    return out, problems


def parse_nav(value: Any, where: str) -> tuple[float | None, list[tuple[str, str]]]:
    if value is None:
        return None, []
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None, [(where, "nav is the book's net asset value in USD, above 0")]
    return float(value), []


def effective(*layers: dict[str, dict[str, float]] | None) -> dict[str, dict[str, float]]:
    """The defaults, then each layer on top (the fund's, then the book's)."""
    out: dict[str, Any] = {k: dict(v) for k, v in DEFAULTS.items()}
    out["sizing"] = dict(SIZING)
    for layer in layers:
        for name, levels in (layer or {}).items():
            out[name].update(levels)
    for name in NAMES:  # a layer may lower block under the default warn
        out[name]["warn"] = min(out[name]["warn"], out[name]["block"])
    out["sizing"]["max_weight"] = out["single_name"]["block"]
    return out


def _name(h: dict[str, Any]) -> str:
    return (h.get("underlying") or h.get("symbol") or h.get("key") or "").upper()


def drawdown(pnl_rows: list[float] | None, nav: float) -> float | None:
    """Fall of cumulative P&L from its peak, as a share of NAV."""
    if not pnl_rows or not nav:
        return None
    cum = peak = 0.0
    for x in pnl_rows:
        cum += x or 0.0
        peak = max(peak, cum)
    return (peak - cum) / nav


def measure(
    figures: dict[str, Any], nav: float | None, nav_source: str, pnl_rows: list[float] | None = None
) -> dict[str, Any]:
    """The book's figure for each limit, as a share of NAV, from the risk
    engine's figures (``engine.compute_portfolio``)."""
    s = figures.get("summary", {})
    gross = s.get("gross_exposure") or 0.0
    out: dict[str, Any] = {"nav": nav, "nav_source": nav_source, "values": {}, "detail": {}}
    if not nav:
        return out
    by_name: dict[str, float] = {}
    for h in figures.get("holdings", []):
        if h.get("exposure") is None or h.get("instrument_type") not in ("equity", "option"):
            continue
        by_name[_name(h)] = by_name.get(_name(h), 0.0) + h["exposure"]
    top_name = max(by_name, key=lambda k: abs(by_name[k]), default=None)
    themes = {k: v for k, v in figures.get("by_theme", {}).items() if k != "(none)"}
    top_theme = max(themes, key=lambda k: abs(themes[k]), default=None)
    var = (figures.get("var") or {}).get("value")
    worst = min((x.get("pnl") for x in figures.get("stress", []) if x.get("pnl") is not None), default=None)
    v = out["values"]
    v["var_99_1d"] = var / nav if var is not None else None
    v["single_name"] = abs(by_name[top_name]) / nav if top_name else 0.0
    v["sector_net"] = abs(themes[top_theme]) / nav if top_theme else 0.0
    v["gross"] = gross / nav
    v["net"] = abs(s.get("net_exposure") or 0.0) / nav
    v["stress_loss"] = max(0.0, -worst) / nav if worst is not None else None
    v["drawdown"] = drawdown(pnl_rows, nav)
    out["detail"] = {"single_name": top_name, "sector_net": top_theme}
    return out


def check(measured: dict[str, Any], limits: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    """One row a limit: its value, levels and status (ok, warn, block, or
    unknown when the figure is missing)."""
    rows = []
    for name in NAMES:
        value = measured.get("values", {}).get(name)
        lv = limits[name]
        status = "unknown"
        if value is not None:
            status = "block" if value >= lv["block"] - _EPS else "warn" if value >= lv["warn"] - _EPS else "ok"
        rows.append(
            {
                "limit": name,
                "what": DESCRIPTIONS[name],
                "value": value,
                "warn": lv["warn"],
                "block": lv["block"],
                "status": status,
                "on": measured.get("detail", {}).get(name),
            }
        )
    return rows


def pre_trade(
    before: list[dict[str, Any]], after: list[dict[str, Any]], *, adds_risk: bool
) -> dict[str, Any]:
    """Whether a trade may go through, from the limit rows before and after it.

    ``decision`` is ``block`` when a limit past its block level got worse (or
    the drawdown is past block and the trade adds gross exposure), ``warn``
    when a limit past its warn level got worse, else ``ok``."""
    was = {r["limit"]: r for r in before}
    reasons: list[str] = []
    warnings: list[str] = []
    for r in after:
        b = was.get(r["limit"], {})
        if r["limit"] == "drawdown":
            if r["value"] is None and adds_risk:
                warnings.append(
                    "drawdown could not be measured (no recorded daily P&L for this book): check it by hand"
                )
            elif r["status"] == "block" and adds_risk:
                reasons.append(f"drawdown {r['value']:.1%} of NAV is past {r['block']:.0%}: no new risk")
            elif r["status"] == "warn" and adds_risk:
                warnings.append(f"drawdown {r['value']:.1%} of NAV is past {r['warn']:.0%}: reduce risk")
            continue
        if r["value"] is None:
            if adds_risk:
                warnings.append(f"{r['limit']} could not be measured: check it by hand")
            continue
        worse = b.get("value") is None or r["value"] > b["value"] + _EPS
        if not worse:
            continue
        line = f"{r['limit']} {r['value']:.1%} of NAV"
        if r.get("on"):
            line += f" ({r['on']})"
        if r["status"] == "block":
            reasons.append(f"{line} past block {r['block']:.1%}")
        elif r["status"] == "warn":
            warnings.append(f"{line} past warn {r['warn']:.1%}")
    decision = "block" if reasons else "warn" if warnings else "ok"
    return {"decision": decision, "reasons": reasons, "warnings": warnings}
