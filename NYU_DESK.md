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
