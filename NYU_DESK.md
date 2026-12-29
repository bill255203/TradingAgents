# NYU trade desk (branch `nyu-trading`)

A terminal prototype on top of TradingAgents **v0.7.1** (tag `v0.7.1`, commit `c454491`). The original
analysis pipeline (`tradingagents`, `tradingagents backtest`) is unchanged; the desk is added beside it.

It never places an order and connects to no broker.

## Setup

```bash
uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -e ".[dev]"
.venv/bin/tradingagents --help
```

Baseline at v0.7.1: 1412 tests passed, 1 skipped (Amazon Bedrock support not installed).

## Licence

TradingAgents is Apache-2.0 (`LICENSE`, unchanged). Files moved from the NYU pack of LangAlpha, also
Apache-2.0, say so in their first lines, with what was changed.

## Trader (`propose`)

```bash
.venv/bin/tradingagents propose NVDA --canned examples/desk_canned.json   # no key: shows the flow only
.venv/bin/tradingagents propose NVDA --idea "earnings beat" --research path/to/complete_report.md
```

The model picks buy, sell or no trade and says why; the program sets quantity, entry and stop
(`tradingagents/risk/sizing.py`, moved from LangAlpha's `quantkit.trade_plan`). The sizing numbers
are provisional (暫定), in `PROVISIONAL_RISK_LIMITS` in `tradingagents/default_config.py`.

## Risk figures (`risk`)

```bash
.venv/bin/tradingagents risk --portfolio examples/desk_portfolio.json   # needs no model or key
```

Exposure, 99% 1-day VaR and expected shortfall, five stress scenarios, Greeks and Fama-French
factor betas, all provisional (暫定). Moved from LangAlpha's `refresh.py` and `positions.py` into
`tradingagents/risk/`; on the same positions and prices both engines give the same figures.

The portfolio file is TradingAgents' own, and old files still work. New optional fields: `nav` on
the file, and on a position `instrument_type`, `strike`, `expiry`, `right`, `multiplier`,
`strategy`, `theme`, `proxy`, `mark_price`, `currency`, `duration`. For an option, `ticker` is the
underlying. Mark ETFs `"instrument_type": "etf"`: anything unmarked counts as a single stock.

## Risk manager (`risk-review`)

```bash
.venv/bin/tradingagents risk-review --portfolio examples/desk_portfolio.json --canned examples/desk_canned.json
.venv/bin/tradingagents risk-review --portfolio examples/desk_portfolio.json --symbol NVDA --quantity 300 --theme ai_semis --canned examples/desk_canned.json
```

Without `--symbol` it reads the whole book; with it, it reviews one trade. The model gives the
judgement; the before and after figures of each suggestion are measured by the engine.

## Risk limits (`limits`)

```bash
.venv/bin/tradingagents limits --portfolio examples/desk_portfolio.json
.venv/bin/tradingagents limits --portfolio examples/desk_portfolio.json --symbol NVDA --quantity 2000 --theme ai_semis
```

The program checks these, not a model; `propose` and `risk-review` use the same numbers. The rules
are moved from LangAlpha's `limits.py`. **The numbers are provisional (暫定), not agreed with the fund.**
Change them for every book in `PROVISIONAL_RISK_LIMITS` (`tradingagents/default_config.py`), or for one
book in its portfolio file:

```json
{"nav": 1000000, "limits": {"single_name": {"warn": 0.05, "block": 0.08}}, "daily_pnl": [1200, -800], "positions": []}
```

`daily_pnl` is what the drawdown limit is measured on; without it the check says it could not be measured.
One rule was added here: the traded name and theme are also checked on their own, since the moved rules
only follow the largest one.
