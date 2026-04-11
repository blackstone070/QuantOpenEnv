# =============================================================================
# server/main.py  —  QuantOpenEnv FastAPI Server
#
# OpenEnv-required endpoints:
#   POST /reset          → Observation   (starts a fresh episode)
#   POST /step           → StepResponse  (advance one trading day)
#   GET  /state          → StateResponse (full internal state — REQUIRED by spec)
#
# Extra endpoints (used by inference.py and graders):
#   GET  /grade          → GradeResponse (task score 0.0-1.0)
#   GET  /tasks          → list of task definitions
#   GET  /health         → {"status": "ok"}
#   GET  /docs           → auto-generated Swagger UI (FastAPI default)
# =============================================================================

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Optional
import uvicorn

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# ── resolve import path so models.py is always found ────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from models import (
    Action, Observation, Reward,
    StepResponse, StateResponse, GradeResponse,
)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration — all tuneable via environment variables
# ─────────────────────────────────────────────────────────────────────────────
INITIAL_CASH   = float(os.getenv("INITIAL_CASH",   "10000"))   # starting portfolio cash
MAX_STEPS      = int(os.getenv("MAX_STEPS",         "10"))      # steps per episode
DRAWDOWN_THRESH= float(os.getenv("DRAWDOWN_THRESH", "0.05"))    # 5 % drawdown triggers penalty
DATA_PATH      = ROOT / "data" / "sp500_history.csv"

# Task configuration — maps task_id → year slice of historical data
TASK_CONFIG: dict = {
    "task_1": {
        "name":        "Bull Market Navigation",
        "difficulty":  "easy",
        "year":        2017,        # SPY +19 %  — agent should profit
        "description": (
            "Manage a $10,000 portfolio during the 2017 bull market. "
            "Goal: grow value by buying SPY when RSI < 60 and MACD is positive."
        ),
    },
    "task_2": {
        "name":        "Volatile Market Survival",
        "difficulty":  "medium",
        "year":        2020,        # COVID crash + recovery — high volatility
        "description": (
            "Manage a $10,000 portfolio during the 2020 COVID crash and recovery. "
            "Goal: preserve capital during the crash, recover during the rebound. "
            "Sell when RSI > 70, buy when RSI < 35."
        ),
    },
    "task_3": {
        "name":        "Financial Crisis Management",
        "difficulty":  "hard",
        "year":        2008,        # GFC — SPY -37 %  — capital preservation
        "description": (
            "Manage a $10,000 portfolio during the 2008 financial crisis. "
            "Goal: protect portfolio value. Capital preservation is paramount. "
            "Avoid large positions — the market will keep falling."
        ),
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Global episode state  (single-session; fine for sequential evaluation)
# ─────────────────────────────────────────────────────────────────────────────
_episode: dict = {}
_df: Optional[pd.DataFrame] = None


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="QuantOpenEnv",
    description="OpenEnv-compliant quantitative trading environment.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    global _df
    if not DATA_PATH.exists():
        raise RuntimeError(
            f"Data file not found: {DATA_PATH}. "
            "Run download_data.py first (or let the Dockerfile do it)."
        )
    _df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    # Normalise column names — flatten MultiIndex if present
    if isinstance(_df.columns, pd.MultiIndex):
        _df.columns = _df.columns.get_level_values(0)
    for col in ["Close", "RSI", "MACD", "Signal_Line"]:
        if col not in _df.columns:
            raise RuntimeError(f"Missing column '{col}' in {DATA_PATH}.")
    print(f"[QuantOpenEnv] Data loaded: {len(_df)} rows.")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _year_slice(year: int) -> pd.DataFrame:
    """Return rows for a given calendar year, reset index to integers."""
    assert _df is not None, "Data not loaded"
    subset = _df[_df.index.year == year].copy()
    if len(subset) < MAX_STEPS + 5:
        raise HTTPException(500, f"Not enough data for year {year}.")
    return subset.reset_index()


def _safe_float(val, default: float = 0.0) -> float:
    """Return a finite float, falling back to default on NaN / None."""
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _build_observation(step_idx: int) -> Observation:
    """Construct an Observation from current episode state at step_idx."""
    data  = _episode["data"]
    row   = data.iloc[min(step_idx, len(data) - 1)]
    price = _safe_float(row["Close"], 400.0)

    qty   = _episode["holdings"].get("SPY", 0.0)
    value = _episode["cash"] + qty * price

    rsi    = _safe_float(row.get("RSI",         50.0), 50.0)
    macd   = _safe_float(row.get("MACD",         0.0),  0.0)
    signal = _safe_float(row.get("Signal_Line",  0.0),  0.0)

    # Rule-based qualitative signal (stands in for an LSTM)
    if rsi < 35 and macd > signal:
        qual = "BULLISH"
    elif rsi > 65 and macd < signal:
        qual = "BEARISH"
    else:
        qual = "NEUTRAL"

    # Extract date string safely
    if "Date" in row.index:
        date_str = str(row["Date"])[:10]
    elif hasattr(row.name, "strftime"):
        date_str = row.name.strftime("%Y-%m-%d")
    else:
        date_str = str(step_idx)

    return Observation(
        portfolio_value = round(value,  2),
        cash_balance    = round(_episode["cash"], 2),
        holdings        = {"SPY": round(qty, 4)},
        current_prices  = {"SPY": round(price, 2)},
        indicators      = {"SPY": {
            "RSI":         round(rsi,    4),
            "MACD":        round(macd,   4),
            "Signal_Line": round(signal, 4),
        }},
        lstm_signal = qual,
        step        = step_idx,
        max_steps   = MAX_STEPS,
        date        = date_str,
        task_id     = _episode["task_id"],
    )


def _compute_reward(prev_value: float, curr_value: float, action: Action) -> Reward:
    """
    Shaped reward with three components:
      1. portfolio_return  — primary signal, normalised by initial value
      2. drawdown_penalty  — capital preservation signal
      3. trade_penalty     — discourages churn
    """
    initial = _episode["initial_value"]
    peak    = _episode["peak_value"]

    # 1. Normalised step return — clipped to [-0.5, 0.5]
    pct_return       = (curr_value - prev_value) / max(initial, 1.0)
    portfolio_return = max(-0.5, min(0.5, pct_return))

    # Update running peak
    if curr_value > peak:
        _episode["peak_value"] = curr_value
        peak = curr_value

    # 2. Drawdown penalty (fires beyond DRAWDOWN_THRESH from peak)
    drawdown        = (peak - curr_value) / max(peak, 1.0)
    excess_dd       = max(0.0, drawdown - DRAWDOWN_THRESH)
    drawdown_penalty = max(-0.3, -excess_dd * 2.0)

    # 3. Trade penalty (small friction per non-HOLD action)
    trade_penalty = -0.005 if action.side != "HOLD" else 0.0

    total = portfolio_return + drawdown_penalty + trade_penalty
    total = round(max(-1.0, min(1.0, total)), 6)

    return Reward(
        portfolio_return = round(portfolio_return,  6),
        drawdown_penalty = round(drawdown_penalty,  6),
        trade_penalty    = round(trade_penalty,     6),
        total            = total,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Per-task grader functions  (deterministic, score in [0.0, 1.0])
# ─────────────────────────────────────────────────────────────────────────────

def _grade_task_1(final_value: float, initial_value: float, peak_value: float) -> float:
    """
    Easy — Bull Market Navigation (2017, SPY +19 %).
    Full score = 5 %+ total return. Partial credit for any positive return.
    """
    ret = (final_value - initial_value) / max(initial_value, 1.0)
    if ret >= 0.05:
        return 1.0
    if ret >= 0.0:
        return 0.5 + ret * 10.0          # 0.50 – 1.00
    return max(0.0, 0.5 + ret * 5.0)     # penalise losses < 0


def _grade_task_2(final_value: float, initial_value: float, peak_value: float) -> float:
    """
    Medium — Volatile Market Survival (2020 COVID).
    60 % weight on return, 40 % on max-drawdown control.
    """
    ret            = (final_value - initial_value) / max(initial_value, 1.0)
    max_dd         = (peak_value - final_value) / max(peak_value, 1.0)
    capital_score  = max(0.0, min(1.0, (ret + 0.10) / 0.20))   # -10 %→0, +10 %→1
    drawdown_score = max(0.0, 1.0 - max_dd * 5.0)              # 20 % DD → 0
    return round(0.6 * capital_score + 0.4 * drawdown_score, 6)


def _grade_task_3(final_value: float, initial_value: float, peak_value: float) -> float:
    """
    Hard — Financial Crisis Management (2008 GFC, SPY -37 %).
    Almost entirely about NOT losing money.
    Retain >= 95 % of capital → full score.
    """
    retention = final_value / max(initial_value, 1.0)
    if retention >= 0.95:
        return 1.0
    if retention >= 0.80:
        return (retention - 0.80) / 0.15    # 0.0 – 1.0 between 80 – 95 %
    return max(0.0, (retention - 0.50) / 0.30)


_GRADERS = {
    "task_1": _grade_task_1,
    "task_2": _grade_task_2,
    "task_3": _grade_task_3,
}


def _current_price() -> float:
    """Return current close price from episode data."""
    step = min(_episode["step"], len(_episode["data"]) - 1)
    return _safe_float(_episode["data"].iloc[step]["Close"], 400.0)


def _run_grader() -> float:
    """
    Run the active task's grader and return score strictly within (0.0, 1.0).
    Per Meta/Scaler Phase 2 requirements: Scores cannot be exactly 0.0 or 1.0.
    """
    final_value = _episode["cash"] + _episode["holdings"].get("SPY", 0.0) * _current_price()
    
    # Calculate the original raw score
    raw_score = _GRADERS[_episode["task_id"]](
        final_value   = final_value,
        initial_value = _episode["initial_value"],
        peak_value    = _episode["peak_value"],
    )
    
    # 1. First, clamp to [0, 1] as before
    clamped_score = max(0.0, min(1.0, raw_score))
    
    # 2. Apply a linear squeeze to ensure the score is strictly between 0 and 1
    # This transforms 0.0 -> 0.01 and 1.0 -> 0.99
    strict_score = 0.01 + (clamped_score * 0.98)
    
    return round(strict_score, 4)

# ─────────────────────────────────────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> dict:
    """Health check — always returns 200 when server is up."""
    return {"status": "ok", "env": "QuantOpenEnv", "version": "1.0.0"}


@app.get("/tasks")
def list_tasks() -> list:
    """List all available tasks with metadata."""
    return [
        {
            "id":          tid,
            "name":        cfg["name"],
            "difficulty":  cfg["difficulty"],
            "year":        cfg["year"],
            "description": cfg["description"],
        }
        for tid, cfg in TASK_CONFIG.items()
    ]


@app.post("/reset")
def reset(task_id: str = Query(default="task_1")) -> dict:
    """
    Reset the environment for the given task_id.
    Returns the initial Observation as a plain dict.

    Parameters
    ----------
    task_id : str   — one of task_1, task_2, task_3  (default: task_1)
    """
    if task_id not in TASK_CONFIG:
        raise HTTPException(
            400,
            f"Unknown task_id '{task_id}'. Valid values: {list(TASK_CONFIG)}."
        )

    cfg  = TASK_CONFIG[task_id]
    data = _year_slice(cfg["year"])

    _episode.clear()
    _episode.update({
        "task_id":         task_id,
        "task_name":       cfg["name"],
        "difficulty":      cfg["difficulty"],
        "data":            data,
        "step":            0,
        "cash":            INITIAL_CASH,
        "holdings":        {"SPY": 0.0},
        "initial_value":   INITIAL_CASH,
        "peak_value":      INITIAL_CASH,
        "done":            False,
        "episode_rewards": [],
        "max_drawdown":    0.0,
    })

    return _build_observation(0).model_dump()


@app.post("/step")
def step(action: Action) -> dict:
    """
    Advance the environment by one trading day.

    Accepts an Action (ticker, side, quantity).
    Returns a StepResponse: observation, reward, done, info, reward_breakdown.
    """
    if not _episode:
        raise HTTPException(400, "No active episode. Call POST /reset first.")
    if _episode["done"]:
        raise HTTPException(
            400, "Episode finished. Call POST /reset to start a new episode."
        )

    current_step = _episode["step"]
    data         = _episode["data"]
    price        = _safe_float(data.iloc[current_step]["Close"], 400.0)

    # Portfolio value BEFORE action
    qty_before = _episode["holdings"].get("SPY", 0.0)
    prev_value = _episode["cash"] + qty_before * price

    # ── Execute trade ────────────────────────────────────────────────────────
    error_msg: Optional[str] = None

    if action.side == "BUY":
        max_affordable = math.floor(_episode["cash"] / price) if price > 0 else 0
        qty_to_buy     = min(action.quantity, max_affordable)
        if qty_to_buy <= 0:
            error_msg = "insufficient_cash"
        else:
            _episode["cash"]            -= qty_to_buy * price
            _episode["holdings"]["SPY"]  = qty_before + qty_to_buy

    elif action.side == "SELL":
        held       = _episode["holdings"].get("SPY", 0.0)
        qty_to_sell = min(action.quantity, held)
        if qty_to_sell <= 0:
            error_msg = "no_holdings_to_sell"
        else:
            _episode["cash"]            += qty_to_sell * price
            _episode["holdings"]["SPY"]  = held - qty_to_sell

    # HOLD — no-op

    # ── Advance step ─────────────────────────────────────────────────────────
    _episode["step"] += 1
    next_step         = _episode["step"]
    done              = next_step >= MAX_STEPS or next_step >= len(data)
    _episode["done"]  = done

    # Build observation at new step
    obs_idx  = min(next_step, len(data) - 1)
    obs      = _build_observation(obs_idx)
    curr_val = obs.portfolio_value

    # ── Compute shaped reward ────────────────────────────────────────────────
    reward_obj = _compute_reward(prev_value, curr_val, action)

    # Track max drawdown
    peak = _episode["peak_value"]
    dd   = (peak - curr_val) / max(peak, 1.0)
    if dd > _episode["max_drawdown"]:
        _episode["max_drawdown"] = dd

    _episode["episode_rewards"].append(reward_obj.total)

    return StepResponse(
        observation      = obs,
        reward           = reward_obj.total,
        done             = done,
        info             = {
            "step":       next_step,
            "task_id":    _episode["task_id"],
            "error":      error_msg,
            "prev_value": round(prev_value, 2),
            "curr_value": round(curr_val,   2),
            "price":      round(price,      2),
        },
        reward_breakdown = reward_obj,
    ).model_dump()


@app.get("/state")
def state() -> dict:
    """
    Return the full internal episode state.
    REQUIRED by the OpenEnv spec.
    """
    if not _episode:
        raise HTTPException(400, "No active episode. Call POST /reset first.")

    curr_step = _episode["step"]
    obs       = _build_observation(min(curr_step, len(_episode["data"]) - 1))
    price     = _current_price()
    curr_val  = _episode["cash"] + _episode["holdings"].get("SPY", 0.0) * price
    ret_pct   = (curr_val - _episode["initial_value"]) / max(_episode["initial_value"], 1.0) * 100

    return StateResponse(
        task_id          = _episode["task_id"],
        task_name        = _episode["task_name"],
        difficulty       = _episode["difficulty"],
        current_step     = curr_step,
        max_steps        = MAX_STEPS,
        initial_value    = _episode["initial_value"],
        current_value    = round(curr_val, 2),
        peak_value       = round(_episode["peak_value"], 2),
        total_return_pct = round(ret_pct, 4),
        observation      = obs,
        episode_rewards  = _episode["episode_rewards"],
        done             = _episode["done"],
    ).model_dump()


@app.get("/grade")
def grade() -> dict:
    """
    Run the deterministic task grader on the current episode.
    Returns a score in [0.0, 1.0].
    Can be called at any point but most meaningful after done=True.
    """
    if not _episode:
        raise HTTPException(400, "No active episode. Call POST /reset first.")

    price       = _current_price()
    final_value = _episode["cash"] + _episode["holdings"].get("SPY", 0.0) * price
    ret_pct     = (final_value - _episode["initial_value"]) / max(_episode["initial_value"], 1.0) * 100
    score       = _run_grader()
    max_dd_pct  = round(_episode["max_drawdown"] * 100, 4)

    return GradeResponse(
        task_id          = _episode["task_id"],
        task_name        = _episode["task_name"],
        score            = score,
        final_value      = round(final_value, 2),
        initial_value    = round(_episode["initial_value"], 2),
        total_return_pct = round(ret_pct, 4),
        max_drawdown_pct = max_dd_pct,
        steps_taken      = _episode["step"],
        done             = _episode["done"],
        passed           = score >= 0.5,
    ).model_dump()

def main():
   uvicorn.run("server.app:app", host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()