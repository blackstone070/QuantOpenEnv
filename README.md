---
title: QuantOpenEnv
emoji: 📈
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
license: mit
tags:
  - openenv
---

# QuantOpenEnv

Tests trading agents on any stock from Yahoo Finance, scores them, and records every decision so you can see why they traded. The first version was built for the Meta and Scaler OpenEnv competition.

**Live demo:** https://quantopenenv.onrender.com (free server, so the first visit can take about a minute)

## What it does

- **Works on any Yahoo Finance symbol.** US and Indian stocks, funds, indices and crypto, such as `AAPL`, `TCS.NS` or `BTC-USD`
- **Hides the stock and the dates.** An episode is 60 trading days with prices rescaled to start at 100, so an agent cannot use what it remembers
- **Keeps the test fair.** Orders fill at the next day's open, each trade costs 0.1%, and a test checks that no observation uses later prices
- **Compares every agent on the stock you pick**, over separate 60-day stretches, with the range the true score is likely to be in
- **Traces every decision.** Each run is an OpenTelemetry trace: what the agent saw, what it decided and why, the fill and the reward

## Results

Average score on 12 stocks the neural network never trained on (AMZN, NVDA, GOOGL, MCD, NKE, GS, HD, CVX, ICICIBANK, LT, HINDUNILVR, BHARTIARTL), over 384 separate 60-day stretches. A score of 0.5 equals keeping half in cash and half in the stock.

| Agent | Average | 2008 crisis | 2017 | 2020 crash | 2022 to 2026 |
|---|---|---|---|---|---|
| Trend with volatility limit | 0.51 | 0.50 | 0.55 | 0.50 | 0.49 |
| Buy and hold | 0.50 | 0.37 | 0.62 | 0.52 | 0.51 |
| Stay in cash | 0.50 | 0.63 | 0.38 | 0.49 | 0.50 |
| RSI and MACD rules | 0.48 | 0.55 | 0.44 | 0.47 | 0.46 |
| PPO neural network | 0.47 | 0.54 | 0.39 | 0.44 | 0.50 |

The neural network trained on 34 other stocks from 2009 to 2016. It was the best agent on 2018 to 2019, the years used to choose it, and the worst on new stocks and years. What it learned did not carry over, which is the usual fate of trading models and the reason this benchmark exists. All 12 companies are well known today, so buy and hold looks better here than it would on a random stock.

## How it works

```mermaid
flowchart LR
    Web[React dashboard] --> API[FastAPI]
    Agent[AI agent] -->|MCP| API
    Train[Training code] -->|OpenEnv or Gymnasium| Env
    API --> Env[Trading environment]
    Yahoo[Yahoo Finance] -->|weekly GitHub job| Saved[(Saved prices)]
    Saved --> Env
    Yahoo -->|other symbols, when asked| Env
    LLM[LangGraph agent: trader, risk check] --> Env
    PPO[PPO network] --> Env
    Env -->|OpenTelemetry spans| DB[(PostgreSQL or SQLite)]
```

**Prices:** Yahoo often limits cloud servers, so a GitHub job saves 67 popular symbols with yfinance every week on the `data` branch. Any other symbol is loaded with yfinance when someone asks for it. Prices are adjusted for splits and dividends and start in October 2006.

**Score:** the reward each day is the change in portfolio value minus a fifth of any new worst drop from a peak. The total is compared with half cash, half stock, and measured against how far that stock usually moves, so a calm and a wild stock are judged alike. The weight of a fifth was set on 2009 to 2019, which the benchmark does not use apart from 2017.

## Run it

```bash
docker build -t quantopenenv .
docker run -p 8000:8000 quantopenenv
```

Open http://localhost:8000. To work on the code:

```bash
pip install -r requirements-dev.txt
python -m pytest                     # tests
python -m quantenv.snapshot prices   # download prices with yfinance
python -m quantenv.train prices      # train the PPO agent again
python -m quantenv.benchmark prices  # score every agent again
```

| Setting | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL link. Without it, runs are kept in a temporary file |
| `LLM_API_KEY` | Turns on the language model agent. Any OpenAI-compatible API works |
| `LLM_BASE_URL`, `LLM_MODEL` | Change the provider or model. The default is gpt-oss-120b on Groq |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Also sends the traces to a collector such as Jaeger or Grafana |

## Connect an agent

**MCP:** add `https://quantopenenv.onrender.com/tools/mcp` as an MCP server. The tools are `search_stocks`, `compare_agents`, `start_episode` and `trade`.

**OpenEnv:**

```python
from openenv.core.generic_client import GenericEnvClient

with GenericEnvClient(base_url="https://quantopenenv.onrender.com").sync() as env:
    step = env.reset(seed=1, symbol="TCS.NS", period="2020")
    while not step.done:
        step = env.step({"target": 0.5})  # Share of the portfolio to hold in the stock
    print(step.observation["result"])
```

**Gymnasium:** `quantenv.gym_env.TradingEnv` takes a list of stocks and has three actions: hold 0%, 50% or 100% in the stock.

Prices come from Yahoo Finance and are for personal and educational use. This is a simulation on past prices, not investment advice.
