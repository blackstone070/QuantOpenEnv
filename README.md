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

A trading environment for testing AI agents, built for the Meta and Scaler OpenEnv competition. An agent sees SPY prices and indicators, chooses to buy, sell or hold, and is scored on how it manages a $10,000 portfolio.

## Tasks

| Task | Market | Goal |
|---|---|---|
| `task_1` (easy) | 2017 bull market | Grow the portfolio |
| `task_2` (medium) | 2020 crash and recovery | Balance return and drawdown |
| `task_3` (hard) | 2008 financial crisis | Preserve capital |

Each episode lasts 10 trading days by default (`MAX_STEPS`). The reward is the step return, minus penalties for drawdowns above 5% and for each trade. The `lstm_signal` field is a rule based on RSI and MACD, not a trained model.

## API

| Endpoint | Purpose |
|---|---|
| `POST /reset?task_id=task_1` | Start an episode |
| `POST /step` | Buy, sell or hold |
| `GET /state` | Current episode |
| `GET /grade` | Task score |

## Run it

```bash
docker build -t quantopenenv .
docker run -p 8000:8000 quantopenenv
```

API docs open at http://localhost:8000/docs. `inference.py` runs a baseline agent through a language model and needs `HF_TOKEN`.
