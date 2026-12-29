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
