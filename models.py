# =============================================================================
# models.py  —  QuantOpenEnv
# OpenEnv spec requires THREE typed Pydantic models: Action, Observation, Reward
# =============================================================================

from __future__ import annotations
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# 1. ACTION  — what the agent sends each step
# ─────────────────────────────────────────────────────────────────────────────
class Action(BaseModel):
    """
    Trading action submitted by the agent.

    ticker   : Asset to trade. Only "SPY" is active in this environment.
    side     : BUY | SELL | HOLD
    quantity : Units to trade (must be > 0; ignored when side=HOLD).
    """
    ticker: str = Field(
        default="SPY",
        description="Ticker symbol to trade, e.g. 'SPY'."
    )
    side: Literal["BUY", "SELL", "HOLD"] = Field(
        ...,
        description="Trade direction: BUY, SELL, or HOLD."
    )
    quantity: float = Field(
        default=1.0,
        gt=0,
        description="Number of units. Ignored when side=HOLD."
    )

    model_config = {
        "json_schema_extra": {
            "example": {"ticker": "SPY", "side": "BUY", "quantity": 5}
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. OBSERVATION  — market + portfolio state returned by reset() and step()
# ─────────────────────────────────────────────────────────────────────────────
class Observation(BaseModel):
    """
    Full market and portfolio state visible to the agent.

    portfolio_value : Total liquidation value (cash + mark-to-market holdings).
    cash_balance    : Remaining liquid cash in USD.
    holdings        : Units held per ticker  {"SPY": 10.0}.
    current_prices  : Latest close price per ticker  {"SPY": 450.30}.
    indicators      : Technical indicators per ticker:
                        RSI (0-100, 14-period)
                        MACD (12/26 EMA difference)
                        Signal_Line (9-period EMA of MACD)
    lstm_signal     : Qualitative signal — BULLISH | BEARISH | NEUTRAL.
    step            : Current step index within the episode (0-based).
    max_steps       : Total number of steps in this episode.
    date            : Market date string YYYY-MM-DD.
    task_id         : Active task identifier, e.g. task_1.
    """
    portfolio_value: float = Field(..., description="Total portfolio liquidation value USD.")
    cash_balance:    float = Field(..., description="Liquid cash remaining USD.")
    holdings:        Dict[str, float] = Field(..., description="Units held per ticker.")
    current_prices:  Dict[str, float] = Field(..., description="Latest close price per ticker.")
    indicators:      Dict[str, Dict[str, float]] = Field(
        ..., description="Technical indicators: RSI, MACD, Signal_Line per ticker."
    )
    lstm_signal: str = Field(..., description="BULLISH | BEARISH | NEUTRAL.")
    step:        int = Field(..., description="Current step index (0-based).")
    max_steps:   int = Field(..., description="Total steps in this episode.")
    date:        str = Field(..., description="Market date YYYY-MM-DD.")
    task_id:     str = Field(..., description="Active task id.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "portfolio_value": 10250.50,
                "cash_balance": 5500.00,
                "holdings": {"SPY": 10.0},
                "current_prices": {"SPY": 475.05},
                "indicators": {"SPY": {"RSI": 58.4, "MACD": 1.23, "Signal_Line": 0.98}},
                "lstm_signal": "BULLISH",
                "step": 3,
                "max_steps": 10,
                "date": "2017-06-15",
                "task_id": "task_1"
            }
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. REWARD  — shaped reward signal (REQUIRED by OpenEnv spec)
# ─────────────────────────────────────────────────────────────────────────────
class Reward(BaseModel):
    """
    Shaped, multi-component reward returned at every step.
    Provides signal across the full trajectory (not just at episode end).

    Components
    ──────────
    portfolio_return : Normalised step-level Δportfolio / initial_value.
                       Range [-0.5, 0.5]. Primary learning signal.

    drawdown_penalty : Fires when drawdown from episode peak exceeds 5%.
                       Range [-0.3, 0.0]. Teaches capital preservation.

    trade_penalty    : Small cost per non-HOLD action.
                       Range [-0.01, 0.0]. Discourages noise trading.

    total            : Weighted sum, clipped to [-1.0, 1.0].
                       This is the scalar passed back in step().
    """
    portfolio_return: float = Field(
        ..., ge=-0.5, le=0.5,
        description="Normalised step return: Δvalue / initial_value."
    )
    drawdown_penalty: float = Field(
        ..., le=0.0,
        description="Drawdown penalty (<=0). Fires when drawdown > 5% from peak."
    )
    trade_penalty: float = Field(
        ..., le=0.0,
        description="Per-trade cost (<=0). Zero for HOLD."
    )
    total: float = Field(
        ..., ge=-1.0, le=1.0,
        description="Total reward in [-1.0, 1.0]."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "portfolio_return": 0.012,
                "drawdown_penalty": -0.05,
                "trade_penalty": -0.005,
                "total": -0.043
            }
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# COMPOSITE RESPONSE MODELS  (used by server/main.py)
# ─────────────────────────────────────────────────────────────────────────────
class StepResponse(BaseModel):
    """Response body for POST /step."""
    observation:      Observation
    reward:           float = Field(..., description="Scalar reward (= Reward.total).")
    done:             bool  = Field(..., description="True when episode has ended.")
    info:             Dict  = Field(default_factory=dict)
    reward_breakdown: Optional[Reward] = Field(None, description="Full reward breakdown.")


class StateResponse(BaseModel):
    """Response body for GET /state  (required by OpenEnv spec)."""
    task_id:          str
    task_name:        str
    difficulty:       str
    current_step:     int
    max_steps:        int
    initial_value:    float
    current_value:    float
    peak_value:       float
    total_return_pct: float
    observation:      Observation
    episode_rewards:  List[float]
    done:             bool


class GradeResponse(BaseModel):
    """Response body for GET /grade."""
    task_id:          str
    task_name:        str
    score:            float = Field(..., ge=0.0, le=1.0)
    final_value:      float
    initial_value:    float
    total_return_pct: float
    max_drawdown_pct: float
    steps_taken:      int
    done:             bool
    passed:           bool