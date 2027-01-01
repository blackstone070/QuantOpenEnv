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

A market simulator that tests trading agents on real SPY prices, scores them, and records every decision so you can see why they traded. The first version was built for the Meta and Scaler OpenEnv competition.

**Live demo:** https://quantopenenv.onrender.com (free server, so the first visit can take about a minute)

## What it does

- **Runs agents on hidden markets.** An episode is 60 trading days. Dates are removed and prices are rescaled, so an agent cannot recognise 2008 and act on hindsight
- **Keeps the test fair.** Orders fill at the next day's open, each trade costs 0.1%, and a test checks that no observation uses later prices
- **Traces every decision.** Each run is an OpenTelemetry trace: what the agent saw, what it decided and why, the fill and the reward. Language model calls include the prompt, answer and token counts
- **Lets you compare.** Open any run day by day against buy and hold, or trade the same hidden market yourself

## Results

Average score over 100 random 60-day periods in each market. A score of 0.5 equals keeping half in cash and half in SPY.

| Agent | Average | 2017 bull market | 2020 crash | 2008 crisis | 2022 to 2026 |
|---|---|---|---|---|---|
| Trend with volatility limit | 0.55 | 0.57 | 0.40 | 0.67 | 0.55 |
| Stay in cash | 0.55 | 0.43 | 0.48 | 0.76 | 0.52 |
| RSI and MACD rules | 0.50 | 0.38 | 0.49 | 0.62 | 0.53 |
| PPO neural network | 0.48 | 0.43 | 0.65 | 0.32 | 0.53 |
| Buy and hold | 0.46 | 0.57 | 0.53 | 0.24 | 0.48 |

The neural network learned on 2009 to 2016 and was chosen on 2018 to 2019. It did best in 2020 and failed in 2008, because its training years were mostly rising. No agent wins in every market, and staying in cash ties for first place. Many of the periods overlap, so small gaps mean little.

## How it works

```mermaid
flowchart LR
    Web[React dashboard] --> API[FastAPI]
    Agent[AI agent] -->|MCP| API
    Train[Training code] -->|OpenEnv or Gymnasium| Env
    API --> Env[Trading environment]
    LLM[LangGraph agent: trader, risk check] --> Env
    PPO[PPO network] --> Env
    Env -->|OpenTelemetry spans| DB[(PostgreSQL or SQLite)]
```

The reward each day is the change in portfolio value minus half of any new worst drop from a peak. Rewards add up to exactly what the score is based on.

## Run it

```bash
docker build -t quantopenenv .
docker run -p 8000:8000 quantopenenv
```

Open http://localhost:8000. To work on the code:

```bash
pip install -r requirements-dev.txt
python -m pytest              # tests
python -m quantenv.benchmark  # score every agent again
python -m quantenv.train      # train the PPO agent again
```

| Setting | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL link. Without it, runs are kept in a temporary file |
| `LLM_API_KEY` | Turns on the language model agent. Any OpenAI-compatible API works |
| `LLM_BASE_URL`, `LLM_MODEL` | Change the provider or model. The default is gpt-oss-120b on Groq |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Also sends the traces to a collector such as Jaeger or Grafana |

## Connect an agent

**MCP:** add `https://quantopenenv.onrender.com/tools/mcp` as an MCP server. The tools are `list_markets`, `start_episode` and `trade`.

**OpenEnv:**

```python
from openenv.core.generic_client import GenericEnvClient

with GenericEnvClient(base_url="https://quantopenenv.onrender.com").sync() as env:
    step = env.reset(seed=1, task="crash_2020")
    while not step.done:
        step = env.step({"target": 0.5})  # Share of the portfolio to hold in SPY
    print(step.observation["result"])
```

**Gymnasium:** `quantenv.gym_env.TradingEnv` has three actions: hold 0%, 50% or 100% in SPY.

This is a simulation on past prices, not investment advice.
