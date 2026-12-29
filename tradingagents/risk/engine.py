"""Portfolio risk: exposure, VaR and ES, Greeks, stress scenarios, factor betas.

Moved from LangAlpha's nyu_risk pack (``refresh.py``, Apache-2.0). Changed: the calculations
only; downloads are in ``dataflows`` (``market.py`` puts them together), Greeks always use the
closed form, and nothing is written to disk.

Every figure is PROVISIONAL (暫定): historical simulation, 99%, 1-day, two-year lookback,
today's holdings replayed over past returns. The parameters sit in ``PARAMS``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from .positions import Position

PARAMS: dict[str, Any] = {
    "var_method": "historical simulation (full revaluation for options)",
    "confidence": 0.99,
    "horizon_days": 1,
    "lookback": "2y",
    "benchmark": "SPY",
    "rates_series": "^TNX",  # 10Y Treasury yield, in percent
    "risk_free_series": "^IRX",  # 13-week T-bill yield, in percent
    "min_history_days": 60,
    "correlation_max_symbols": 15,
    "label": "暫定 / provisional",
    "factor_model": "Fama-French 5 + momentum (daily, Kenneth French data library)",
}

#: The fixed stress scenarios every skill reads. Historical windows replay the
#: close-to-close move of each instrument; a hypothetical shock is applied
#: through beta (equity) or duration (rates).
SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "gfc_2008",
        "name": "2008 Lehman / GFC",
        "kind": "historical",
        "start": "2008-09-12",
        "end": "2008-11-20",
    },
    {
        "id": "covid_2020",
        "name": "2020 COVID crash",
        "kind": "historical",
        "start": "2020-02-19",
        "end": "2020-03-23",
    },
    {
        "id": "rates_2022",
        "name": "2022 rates selloff",
        "kind": "historical",
        "start": "2022-01-03",
        "end": "2022-06-16",
    },
    {
        "id": "rates_up_100bp",
        "name": "Rates +100bp (hypothetical)",
        "kind": "rates_shock",
        "shock_bp": 100,
    },
    {
        "id": "equity_down_20",
        "name": "Equities -20% (hypothetical)",
        "kind": "equity_shock",
        "shock": -0.20,
    },
]

# ---------------------------------------------------------------------------
# Pure calculations
# ---------------------------------------------------------------------------


def _norm_cdf(x):
    from scipy.special import ndtr

    return ndtr(x)


def _norm_pdf(x):
    return np.exp(-0.5 * np.square(x)) / math.sqrt(2 * math.pi)


def bs_price(spot, strike, t, r, sigma, right, q=0.0):
    """Black-Scholes price; ``spot`` may be an array (for revaluation)."""
    spot = np.asarray(spot, dtype=float)
    if t <= 0 or sigma <= 0:
        intrinsic = (
            np.maximum(spot - strike, 0.0)
            if right == "C"
            else np.maximum(strike - spot, 0.0)
        )
        return intrinsic
    vol_t = sigma * math.sqrt(t)
    d1 = (np.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t) / vol_t
    d2 = d1 - vol_t
    if right == "C":
        return spot * math.exp(-q * t) * _norm_cdf(d1) - strike * math.exp(
            -r * t
        ) * _norm_cdf(d2)
    return strike * math.exp(-r * t) * _norm_cdf(-d2) - spot * math.exp(
        -q * t
    ) * _norm_cdf(-d1)


def bs_greeks(
    spot: float,
    strike: float,
    t: float,
    r: float,
    sigma: float,
    right: str,
    q: float = 0.0,
) -> dict[str, float]:
    """Price and Greeks per one unit of the underlying.

    vega is per 1.00 of volatility, theta per year (both raw, as in the model);
    ``option_greeks`` scales them to per vol point and per day.
    """
    if t <= 0 or sigma <= 0:
        price = float(bs_price(spot, strike, t, r, sigma, right))
        itm = (spot > strike) if right == "C" else (spot < strike)
        delta = (1.0 if right == "C" else -1.0) if itm else 0.0
        return {"price": price, "delta": delta, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    vol_t = sigma * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t) / vol_t
    d2 = d1 - vol_t
    nd1 = float(_norm_pdf(d1))
    disc_q, disc_r = math.exp(-q * t), math.exp(-r * t)
    gamma = disc_q * nd1 / (spot * vol_t)
    vega = spot * disc_q * nd1 * math.sqrt(t)
    if right == "C":
        delta = disc_q * float(_norm_cdf(d1))
        theta = (
            -spot * disc_q * nd1 * sigma / (2 * math.sqrt(t))
            - r * strike * disc_r * float(_norm_cdf(d2))
            + q * spot * disc_q * float(_norm_cdf(d1))
        )
    else:
        delta = -disc_q * float(_norm_cdf(-d1))
        theta = (
            -spot * disc_q * nd1 * sigma / (2 * math.sqrt(t))
            + r * strike * disc_r * float(_norm_cdf(-d2))
            - q * spot * disc_q * float(_norm_cdf(-d1))
        )
    price = float(bs_price(spot, strike, t, r, sigma, right, q))
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
    }


def option_greeks(
    spot: float,
    strike: float,
    t: float,
    r: float,
    sigma: float,
    right: str,
) -> dict[str, Any]:
    """Greeks for one contract unit, closed form.

    Returned vega is per vol point (0.01) and theta per calendar day.
    """
    g = bs_greeks(spot, strike, t, r, sigma, right)
    return {
        "price": g["price"],
        "delta": g["delta"],
        "gamma": g["gamma"],
        "vega": g["vega"] / 100.0,
        "theta": g["theta"] / 365.0,
        "engine": "closed-form Black-Scholes",
    }


def implied_vol(
    price: float, spot: float, strike: float, t: float, r: float, right: str
) -> float | None:
    """The Black-Scholes volatility that reproduces *price*, or None when no
    volatility in (0.01%, 500%) does (a stale or sub-intrinsic print)."""
    from scipy.optimize import brentq

    if not price or price <= 0 or t <= 0 or spot <= 0:
        return None

    def gap(sigma: float) -> float:
        return float(bs_price(spot, strike, t, r, sigma, right)) - price

    lo, hi = 1e-4, 5.0
    if gap(lo) > 0 or gap(hi) < 0:
        return None
    return float(brentq(gap, lo, hi, xtol=1e-6))


def historical_var_es(pnl: np.ndarray, confidence: float = 0.99) -> tuple[float, float]:
    """Loss-positive VaR and expected shortfall from a P&L sample."""
    pnl = np.asarray(pnl, dtype=float)
    pnl = pnl[np.isfinite(pnl)]
    if pnl.size == 0:
        return float("nan"), float("nan")
    cutoff = np.quantile(pnl, 1.0 - confidence)
    var = -float(cutoff)
    tail = pnl[pnl <= cutoff]
    es = -float(tail.mean()) if tail.size else var
    return var, es


def concentration(exposures: dict[str, float]) -> dict[str, float]:
    """Top-5 share and effective N on absolute exposure."""
    gross = sum(abs(v) for v in exposures.values())
    if gross == 0:
        return {"top5_weight": float("nan"), "effective_n": float("nan")}
    weights = sorted((abs(v) / gross for v in exposures.values()), reverse=True)
    return {
        "top5_weight": float(sum(weights[:5])),
        "effective_n": float(1.0 / sum(w * w for w in weights)),
    }


def regression_beta(y: pd.Series, x: pd.Series) -> float | None:
    joined = pd.concat([y, x], axis=1).dropna()
    if len(joined) < 20:
        return None
    var = joined.iloc[:, 1].var()
    if not var or not np.isfinite(var):
        return None
    return float(joined.iloc[:, 0].cov(joined.iloc[:, 1]) / var)


def factor_regression(
    y: pd.Series, factors: pd.DataFrame, min_obs: int = 60
) -> dict[str, Any] | None:
    """OLS of daily returns on factor returns, with an intercept: betas,
    t-stats, R² and the annualised alpha. None with too few common days."""
    df = pd.concat([y.rename("_y"), factors], axis=1, join="inner").dropna()
    if len(df) < min_obs:
        return None
    X = np.column_stack([np.ones(len(df)), df[factors.columns].values])
    yv = df["_y"].values
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ coef
    dof = max(len(df) - X.shape[1], 1)
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tss = float(((yv - yv.mean()) ** 2).sum())
    names = list(factors.columns)
    return {
        "betas": {n: float(b) for n, b in zip(names, coef[1:], strict=False)},
        "t_stats": {
            n: (float(b / e) if e > 0 else None)
            for n, b, e in zip(names, coef[1:], se[1:], strict=False)
        },
        "alpha_annual": float(coef[0] * 252),
        "alpha_t": float(coef[0] / se[0]) if se[0] > 0 else None,
        "r2": (1 - float(resid @ resid) / tss) if tss > 0 else None,
        "observations": int(len(df)),
        "start": df.index[0].date().isoformat(),
        "end": df.index[-1].date().isoformat(),
    }


def empirical_duration(returns: pd.Series, yield_pct: pd.Series) -> float | None:
    """-d(return)/d(yield), with yield changes in decimal (1bp = 0.0001)."""
    dy = yield_pct.diff() / 100.0
    beta = regression_beta(returns, dy)
    return None if beta is None else -beta


def window_return(closes: pd.Series | None) -> float | None:
    """Close-to-close return across a scenario window."""
    if closes is None:
        return None
    s = closes.dropna()
    if len(s) < 2 or s.iloc[0] <= 0:
        return None
    return float(s.iloc[-1] / s.iloc[0] - 1.0)


def year_fraction(expiry: date, as_of: date) -> float:
    return max((expiry - as_of).days, 0) / 365.0


# ---------------------------------------------------------------------------
# Market data container and the portfolio computation
# ---------------------------------------------------------------------------


@dataclass
class OptionQuote:
    last: float | None = None
    bid: float | None = None
    ask: float | None = None
    change: float | None = None
    iv: float | None = None

    @property
    def mid(self) -> float | None:
        if self.bid and self.ask and self.ask >= self.bid > 0:
            return (self.bid + self.ask) / 2.0
        return self.last if self.last and self.last > 0 else None


@dataclass
class MarketData:
    """Everything the computation reads. Built by ``fetch_market_data`` or a test."""

    as_of: date
    #: Daily closes over the lookback, one column per symbol, in each
    #: symbol's own currency (FX pairs as ``EURUSD=X``).
    closes: pd.DataFrame
    #: Per historical scenario id: closes over its window.
    windows: dict[str, pd.DataFrame] = field(default_factory=dict)
    #: Option quotes keyed by ``Position.key``.
    options: dict[str, OptionQuote] = field(default_factory=dict)
    #: Annualised risk-free rate (decimal), or None when unavailable.
    risk_free: float | None = None
    #: Daily factor returns (decimal), one column per ``FACTORS`` name, or None.
    factors: pd.DataFrame | None = None


def _fx_symbol(currency: str) -> str:
    return f"{currency}USD=X"


def _usd_series(md: MarketData, symbol: str, currency: str) -> pd.Series | None:
    if symbol not in md.closes:
        return None
    s = md.closes[symbol]
    if currency == "USD":
        return s
    fx = md.closes.get(_fx_symbol(currency))
    if fx is None:
        return None
    return s * fx.ffill()


def _last_two(s: pd.Series) -> tuple[float | None, float | None]:
    s = s.dropna()
    if s.empty:
        return None, None
    last = float(s.iloc[-1])
    prev = float(s.iloc[-2]) if len(s) > 1 else None
    return last, prev


def compute_portfolio(
    name: str,
    positions: list[Position],
    md: MarketData,
    params: dict[str, Any] = PARAMS,
    scenarios: list[dict[str, Any]] = SCENARIOS,
    samples: dict[str, pd.Series] | None = None,
) -> dict[str, Any]:
    """Every figure the dashboard and the review skills read, for one book.
    ``samples``, when given, receives the book's daily P&L replay under its
    name: the sample VaR and ES are read from, for risk contribution."""
    bench_sym = params["benchmark"]
    conf = params["confidence"]
    min_hist = params["min_history_days"]
    gaps: list[dict[str, str]] = []
    r = md.risk_free
    if r is None:
        r = 0.0
        if any(p.instrument_type == "option" for p in positions):
            gaps.append(
                {
                    "symbol": params["risk_free_series"],
                    "issue": "risk-free rate unavailable; options priced with r = 0",
                }
            )

    bench = md.closes.get(bench_sym)
    bench_ret = bench.pct_change() if bench is not None else None
    rates = md.closes.get(params["rates_series"])

    holdings: list[dict[str, Any]] = []
    # Correlation is between price series, not positions: an option and its
    # underlying, or two books' lines on one name, are one series.
    series_returns: dict[str, pd.Series] = {}  # price symbol -> USD returns
    series_exposure: dict[str, float] = {}  # price symbol -> summed |exposure|
    exposure_by_key: dict[str, float] = {}
    pnl_vectors: list[pd.Series] = []
    option_book: list[
        tuple[Position, dict[str, Any], float, float]
    ] = []  # pos, greeks, spot, sigma

    for p in positions:
        h: dict[str, Any] = {
            "key": p.key,
            "symbol": p.symbol,
            "instrument_type": p.instrument_type,
            "quantity": p.quantity,
            "multiplier": p.multiplier,
            "strategy": p.strategy,
            "theme": p.theme,
            "currency": p.currency,
            "price": None,
            "price_source": None,
            "market_value": None,
            "exposure": None,
            "pnl_1d": None,
            "beta": None,
        }
        series = _usd_series(md, p.price_symbol, p.currency) if p.price_symbol else None
        returns = series.pct_change() if series is not None else None
        n_hist = int(returns.notna().sum()) if returns is not None else 0

        if p.instrument_type == "option":
            spot, spot_prev = _last_two(series) if series is not None else (None, None)
            quote = md.options.get(p.key)
            t = year_fraction(p.expiry, md.as_of)
            sigma, iv_source = None, None
            # The chain's own IV is only meaningful with a live two-sided
            # market; outside hours Yahoo reports bid = ask = 0 and a
            # placeholder IV, so imply it from the last trade instead.
            two_sided = bool(
                quote and quote.bid and quote.ask and quote.ask >= quote.bid > 0
            )
            if two_sided and quote.iv and 0.03 <= quote.iv <= 5.0:
                sigma, iv_source = quote.iv, "yfinance chain IV"
            elif (
                quote
                and quote.last
                and spot
                and (iv := implied_vol(quote.last, spot, p.strike, t, r, p.right))
                is not None
            ):
                sigma, iv_source = iv, "implied from last trade (yfinance)"
            elif returns is not None and n_hist >= min_hist:
                sigma, iv_source = (
                    float(returns.tail(252).std() * math.sqrt(252)),
                    "realized 1y (no IV quote)",
                )
                gaps.append(
                    {
                        "symbol": p.key,
                        "issue": "no implied vol quote; realized vol used for Greeks",
                    }
                )
            if spot is None or sigma is None:
                gaps.append(
                    {
                        "symbol": p.key,
                        "issue": "underlying price or volatility missing; excluded",
                    }
                )
                h["price_source"] = "missing"
                holdings.append(h)
                continue
            g = option_greeks(spot, p.strike, t, r, sigma, p.right)
            if p.mark_price is not None:
                price, src = p.mark_price, "mark_price"
            elif quote and quote.mid:
                price, src = quote.mid, "yfinance chain"
            else:
                price, src = g["price"], "model (Black-Scholes)"
            units = p.quantity * p.multiplier
            h.update(
                {
                    "price": price,
                    "price_source": src,
                    "underlying_price": spot,
                    "market_value": units * price,
                    "exposure": g["delta"] * spot * units,
                    "iv": sigma,
                    "iv_source": iv_source,
                    "greeks_engine": g["engine"],
                    "delta": g["delta"],
                    "gamma": g["gamma"],
                    "vega": g["vega"],
                    "theta": g["theta"],
                    "delta_dollars": g["delta"] * spot * units,
                    "gamma_dollars_1pct": g["gamma"] * spot * spot * 0.01 * units,
                    "vega_per_vol_pt": g["vega"] * units,
                    "theta_per_day": g["theta"] * units,
                    "strike": p.strike,
                    "expiry": p.expiry.isoformat(),
                    "right": p.right,
                    "underlying": p.underlying,
                }
            )
            if two_sided and quote.change is not None and src == "yfinance chain":
                h["pnl_1d"] = units * quote.change
            elif spot_prev is not None:
                prev_val = float(
                    bs_price(spot_prev, p.strike, t + 1 / 365, r, sigma, p.right)
                )
                h["pnl_1d"] = units * (g["price"] - prev_val)
            beta_u = (
                regression_beta(returns, bench_ret) if bench_ret is not None else None
            )
            h["beta"] = beta_u
            if returns is not None and n_hist >= min_hist:
                rets = returns.dropna()
                shocked = bs_price(
                    spot * (1 + rets.values), p.strike, t, r, sigma, p.right
                )
                pnl_vectors.append(
                    pd.Series(units * (shocked - g["price"]), index=rets.index)
                )
                series_returns[p.price_symbol] = returns
                series_exposure[p.price_symbol] = series_exposure.get(
                    p.price_symbol, 0.0
                ) + abs(h["exposure"])
            else:
                gaps.append(
                    {"symbol": p.key, "issue": "under minimum history; out of VaR"}
                )
            exposure_by_key[p.key] = h["exposure"]
            option_book.append((p, g, spot, sigma))
            holdings.append(h)
            continue

        # Linear instruments.
        last, prev = _last_two(series) if series is not None else (None, None)
        units = p.quantity * p.multiplier
        if p.mark_price is not None:
            fx_last = 1.0
            if p.currency != "USD":
                fx = md.closes.get(_fx_symbol(p.currency))
                fx_last = _last_two(fx)[0] if fx is not None else None
            if fx_last is None:
                gaps.append(
                    {"symbol": p.key, "issue": f"no {p.currency}/USD rate; excluded"}
                )
                holdings.append(h)
                continue
            price, src = p.mark_price * fx_last, "mark_price"
        elif last is not None:
            price, src = last, ("proxy " + p.proxy) if p.proxy else "yfinance"
        else:
            gaps.append(
                {
                    "symbol": p.key,
                    "issue": "no price from yfinance and no proxy/mark_price; excluded",
                }
            )
            h["price_source"] = "missing"
            holdings.append(h)
            continue
        notional = units * price
        h["price"], h["price_source"] = price, src
        # A future is margined (no value of its own, its notional is exposure);
        # cash is value with no market exposure.
        h["market_value"] = 0.0 if p.instrument_type == "future" else notional
        h["exposure"] = 0.0 if p.instrument_type == "cash" else notional
        if p.instrument_type == "future":
            h["notional"] = notional
        if returns is not None and prev is not None and last:
            h["pnl_1d"] = notional * (last / prev - 1.0)
        elif p.instrument_type == "cash":
            h["pnl_1d"] = 0.0
        if returns is not None and bench_ret is not None:
            h["beta"] = regression_beta(returns, bench_ret)
        if p.instrument_type == "cash":
            h["beta"] = 0.0
        if returns is not None and n_hist >= min_hist:
            series_returns[p.price_symbol] = returns
            series_exposure[p.price_symbol] = series_exposure.get(
                p.price_symbol, 0.0
            ) + abs(notional)
            pnl_vectors.append(notional * returns.dropna())
        elif p.instrument_type != "cash":
            gaps.append(
                {
                    "symbol": p.key,
                    "issue": "no return history (mark only or short history); out of VaR, correlation and stress",
                }
            )
        exposure_by_key[p.key] = h["exposure"]
        holdings.append(h)

    # Weights, exposure, concentration.
    priced = [h for h in holdings if h["exposure"] is not None]
    gross = sum(abs(h["exposure"]) for h in priced)
    net = sum(h["exposure"] for h in priced)
    for h in holdings:
        h["weight"] = (
            (h["exposure"] / gross) if (gross and h["exposure"] is not None) else None
        )
    conc = concentration({k: v for k, v in exposure_by_key.items() if v})
    pnl_known = [h["pnl_1d"] for h in holdings if h["pnl_1d"] is not None]
    beta_adj = sum(h["exposure"] * h["beta"] for h in priced if h["beta"] is not None)

    # VaR / ES on the aligned P&L sample.
    var = es = float("nan")
    n_obs = 0
    factor_exposure = None
    if pnl_vectors:
        sample = pd.concat(pnl_vectors, axis=1).fillna(0.0).sum(axis=1)
        n_obs = int(len(sample))
        var, es = historical_var_es(sample.values, conf)
        if samples is not None:
            samples[name] = sample
        gross_now = sum(
            abs(h["exposure"]) for h in holdings if h["exposure"] is not None
        )
        if md.factors is not None and gross_now:
            # Today's book replayed, as a return on today's gross.
            fit = factor_regression(sample / gross_now, md.factors)
            if fit:
                fit["dollar_exposure"] = {
                    k: b * gross_now for k, b in fit["betas"].items()
                }
                fit["model"] = params["factor_model"]
                factor_exposure = fit

    # Correlation over the largest positions.
    top = sorted(series_returns, key=lambda k: -series_exposure[k])
    top = top[: params["correlation_max_symbols"]]
    corr = {"symbols": top, "matrix": []}
    if len(top) >= 2:
        m = pd.DataFrame({k: series_returns[k] for k in top}).corr(min_periods=min_hist)
        corr["matrix"] = [
            [None if not np.isfinite(v) else round(float(v), 3) for v in row]
            for row in m.values
        ]

    stress = [
        _scenario(s, positions, holdings, md, option_book, bench_sym, rates, r)
        for s in scenarios
    ]

    def _group(field_name: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for h in priced:
            out[h[field_name] or "(none)"] = (
                out.get(h[field_name] or "(none)", 0.0) + h["exposure"]
            )
        return out

    greeks = {
        "delta_dollars": sum(h.get("delta_dollars", 0.0) for h in holdings),
        "gamma_dollars_1pct": sum(h.get("gamma_dollars_1pct", 0.0) for h in holdings),
        "vega_per_vol_pt": sum(h.get("vega_per_vol_pt", 0.0) for h in holdings),
        "theta_per_day": sum(h.get("theta_per_day", 0.0) for h in holdings),
    }
    mv = sum(h["market_value"] for h in holdings if h["market_value"] is not None)
    summary = {
        "prices_as_of": md.closes.index[-1].date().isoformat()
        if len(md.closes.index)
        else None,
        "n_positions": len(positions),
        "n_priced": len(priced),
        "market_value": mv,
        "gross_exposure": gross,
        "net_exposure": net,
        "long_exposure": sum(h["exposure"] for h in priced if h["exposure"] > 0),
        "short_exposure": sum(h["exposure"] for h in priced if h["exposure"] < 0),
        "pnl_1d": sum(pnl_known) if pnl_known else None,
        "pnl_1d_complete": len(pnl_known) == len(positions),
        "top5_weight": conc["top5_weight"],
        "effective_n": conc["effective_n"],
        "beta_adjusted_exposure": beta_adj,
        "beta_to_gross": (beta_adj / gross) if gross else None,
        f"var_{int(conf * 100)}_1d": var,
        f"es_{int(conf * 100)}_1d": es,
    }
    return _clean(
        {
            "portfolio": name,
            "base_currency": "USD",
            "provisional": True,
            "label": params["label"],
            "params": {
                k: params[k]
                for k in (
                    "var_method",
                    "confidence",
                    "horizon_days",
                    "lookback",
                    "benchmark",
                )
            },
            "summary": summary,
            "holdings": holdings,
            "by_strategy": _group("strategy"),
            "by_theme": _group("theme"),
            "greeks": greeks,
            "var": {
                "value": var,
                "es": es,
                "confidence": conf,
                "horizon_days": 1,
                "observations": n_obs,
                "method": params["var_method"],
                "label": params["label"],
            },
            "correlation": corr,
            "factors": factor_exposure,
            "stress": stress,
            "gaps": gaps,
        }
    )


def _scenario(
    s: dict[str, Any],
    positions: list[Position],
    holdings: list[dict[str, Any]],
    md: MarketData,
    option_book,
    bench_sym: str,
    rates: pd.Series | None,
    r: float,
) -> dict[str, Any]:
    """P&L of today's book under one fixed scenario."""
    by_key = {h["key"]: h for h in holdings}
    options = {p.key: (g, spot, sigma) for p, g, spot, sigma in option_book}
    window = md.windows.get(s["id"]) if s["kind"] == "historical" else None
    bench_move = None
    if s["kind"] == "historical" and window is not None:
        bench_move = window_return(window.get(bench_sym))
    total = 0.0
    proxied, excluded, rows = [], [], []
    for p in positions:
        h = by_key.get(p.key)
        if h is None or h["exposure"] is None or p.instrument_type == "cash":
            continue
        move, how = None, None
        if s["kind"] == "historical":
            sym = p.price_symbol
            if window is not None and sym:
                move = window_return(window.get(sym))
                how = "replayed"
            if move is None and bench_move is not None and h["beta"] is not None:
                move, how = h["beta"] * bench_move, "beta x " + bench_sym
                proxied.append(p.key)
        elif s["kind"] == "equity_shock":
            if h["beta"] is not None:
                move, how = h["beta"] * s["shock"], "beta x shock"
        elif s["kind"] == "rates_shock":
            dy = s["shock_bp"] / 10000.0
            if p.duration is not None:
                move, how = -p.duration * dy, "duration column"
            elif rates is not None and p.price_symbol and p.price_symbol in md.closes:
                series = _usd_series(md, p.price_symbol, p.currency)
                d = (
                    empirical_duration(series.pct_change(), rates)
                    if series is not None
                    else None
                )
                if d is not None:
                    move, how = -d * dy, "empirical rate beta vs 10Y"
        if move is None:
            excluded.append(p.key)
            continue
        if p.instrument_type == "option" and p.key in options:
            g, spot, sigma = options[p.key]
            t = year_fraction(p.expiry, md.as_of)
            new = float(bs_price(spot * (1 + move), p.strike, t, r, sigma, p.right))
            pnl = p.quantity * p.multiplier * (new - g["price"])
        else:
            pnl = h["exposure"] * move
        total += pnl
        rows.append({"key": p.key, "move": move, "pnl": pnl, "method": how})
    rows.sort(key=lambda x: x["pnl"])
    out = dict(s.items())
    out.update(
        {
            "pnl": total,
            "worst_positions": rows[:5],
            "beta_proxied": proxied,
            "excluded": excluded,
        }
    )
    if bench_move is not None:
        out["benchmark_move"] = bench_move
    return out


def _clean(obj: Any) -> Any:
    """JSON-safe: NaN and inf become null, numpy scalars plain floats."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else round(f, 6)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    return obj
