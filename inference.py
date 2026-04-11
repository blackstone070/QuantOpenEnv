# =============================================================================
# inference.py  —  QuantOpenEnv  |  Baseline Inference Script
#
# MANDATORY stdout format (deviation = incorrect evaluation scoring):
#
#   [START] task=<task_name> env=<benchmark> model=<model_name>
#   [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
#   [END]   success=<true|false> steps=<n> score=<0.00> rewards=<r1,r2,...,rn>
#
# Rules:
#   - reward and rewards formatted to 2 decimal places
#   - done and success are lowercase: true / false
#   - error is the raw error string or null
#   - All fields on a SINGLE line — no newlines within a line
#   - score must be in [0, 1]
#   - One [START], one [STEP] per step, one [END] — always, even on exception
# =============================================================================

import json
import math
import os
import sys
import time
from typing import List, Optional

import requests
from openai import OpenAI

# ─────────────────────────────────────────────────────────────────────────────
# Competition-mandatory environment variables
# ─────────────────────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN     = os.getenv("HF_TOKEN",     "")
ENV_URL      = os.getenv("ENV_URL",      "http://localhost:8000")

BENCHMARK  = "QuantOpenEnv"
MAX_STEPS  = 10           # steps per episode (matches server MAX_STEPS)
TIMEOUT    = 30           # HTTP timeout per request (seconds)
PASS_SCORE = 0.5          # score threshold for success=true

# ─────────────────────────────────────────────────────────────────────────────
# OpenAI client — competition requires OpenAI client for ALL LLM calls
# ─────────────────────────────────────────────────────────────────────────────
client = OpenAI(
    base_url = API_BASE_URL,
    api_key  = HF_TOKEN or "placeholder",   # placeholder avoids SDK error if token missing
)

# ─────────────────────────────────────────────────────────────────────────────
# Task definitions  (must match openenv.yaml and server/main.py exactly)
# ─────────────────────────────────────────────────────────────────────────────
TASKS = [
    {
        "id":   "task_1",
        "name": "Bull Market Navigation",
        "goal": (
            "You are managing a $10,000 portfolio in the 2017 bull market. "
            "Goal: grow portfolio value. Buy SPY when RSI < 60 and MACD is positive. "
            "Maximize total return over the episode."
        ),
    },
    {
        "id":   "task_2",
        "name": "Volatile Market Survival",
        "goal": (
            "You are managing a $10,000 portfolio during the 2020 COVID crash and recovery. "
            "Goal: preserve capital during the crash and recover during the rebound. "
            "Sell when RSI > 70, buy aggressively when RSI < 35 and market is recovering."
        ),
    },
    {
        "id":   "task_3",
        "name": "Financial Crisis Management",
        "goal": (
            "You are managing a $10,000 portfolio during the 2008 financial crisis. "
            "Goal: PROTECT capital — the market will fall sharply. "
            "Prefer HOLD or SELL. Avoid buying large positions during a crash."
        ),
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Logging helpers — exact required format
# ─────────────────────────────────────────────────────────────────────────────

def log_start(task_name: str, env: str, model: str) -> None:
    print(f"[START] task={task_name} env={env} model={model}", flush=True)


def log_step(
    step: int,
    action_str: str,
    reward: float,
    done: bool,
    error: Optional[str],
) -> None:
    done_str  = "true" if done else "false"
    error_str = error if error else "null"
    print(
        f"[STEP] step={step} action={action_str} "
        f"reward={reward:.2f} done={done_str} error={error_str}",
        flush=True,
    )


def log_end(
    success: bool,
    steps: int,
    score: float,
    rewards: List[float],
) -> None:
    rewards_str  = ",".join(f"{r:.2f}" for r in rewards)
    success_str  = "true" if success else "false"
    print(
        f"[END] success={success_str} steps={steps} "
        f"score={score:.4f} rewards={rewards_str}",
        flush=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# LLM action selection
# ─────────────────────────────────────────────────────────────────────────────

def _ask_llm(observation: dict, goal: str, step_num: int) -> dict:
    """
    Call the LLM with current observation and return a parsed Action dict.
    Falls back to HOLD on any error so the episode never crashes.
    """
    prompt = (
        f"You are an expert quantitative trader.\n\n"
        f"Task Goal: {goal}\n\n"
        f"Current Portfolio State (step {step_num}):\n"
        f"{json.dumps(observation, indent=2)}\n\n"
        f"Decision Rules:\n"
        f"- RSI < 35  → strong buy signal\n"
        f"- RSI > 65  → strong sell signal\n"
        f"- MACD > Signal_Line → bullish momentum\n"
        f"- lstm_signal = BULLISH → consider buying\n"
        f"- lstm_signal = BEARISH → consider selling or holding\n\n"
        f"Respond ONLY with valid JSON — no explanation, no markdown fences.\n"
        f"Required fields: ticker (str), side (BUY|SELL|HOLD), quantity (positive number).\n"
        f"Example: {{\"ticker\": \"SPY\", \"side\": \"BUY\", \"quantity\": 5}}"
    )

    try:
        resp = client.chat.completions.create(
            model           = MODEL_NAME,
            messages        = [{"role": "user", "content": prompt}],
            response_format = {"type": "json_object"},
            max_tokens      = 80,
            temperature     = 0.2,
        )
        raw  = resp.choices[0].message.content or "{}"
        data = json.loads(raw)
        # Validate required fields
        side = str(data.get("side", "HOLD")).upper()
        if side not in ("BUY", "SELL", "HOLD"):
            side = "HOLD"
        qty = float(data.get("quantity", 1.0))
        if not math.isfinite(qty) or qty <= 0:
            qty = 1.0
        return {
            "ticker":   str(data.get("ticker", "SPY")),
            "side":     side,
            "quantity": qty,
        }
    except Exception as exc:
        print(f"[DEBUG] LLM error: {exc}", file=sys.stderr, flush=True)
        return {"ticker": "SPY", "side": "HOLD", "quantity": 1.0}


# ─────────────────────────────────────────────────────────────────────────────
# Score normalisation:  raw cumulative reward → [0, 1]
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_score(episode_rewards: List[float], grade_score: Optional[float]) -> float:
    """
    Prefer the /grade endpoint score. Apply a strict squeeze to ensure 
    the result is strictly within (0, 1) to satisfy Phase 2 validation.
    """
    # 1. Determine the raw score [0, 1]
    if grade_score is not None:
        raw_score = max(0.0, min(1.0, grade_score))
    else:
        # Fallback: map sum of rewards from [-MAX_STEPS, MAX_STEPS] → [0, 1]
        raw_val = sum(episode_rewards)
        raw_score = (raw_val + MAX_STEPS) / (2 * MAX_STEPS)
        raw_score = max(0.0, min(1.0, raw_score))

    # 2. Apply the strict squeeze: Transforms [0, 1] into [0.01, 0.99]
    # Formula: lower_bound + (raw * (upper_bound - lower_bound))
    strict_score = 0.01 + (raw_score * 0.98)
    
    return round(strict_score, 4)

# ─────────────────────────────────────────────────────────────────────────────
# Single task runner
# ─────────────────────────────────────────────────────────────────────────────

def run_task(task: dict) -> dict:
    """Run one full episode. Always emits [START]…[STEP]…[END]."""
    task_id   = task["id"]
    task_name = task["name"]
    goal      = task["goal"]

    log_start(task_name, BENCHMARK, MODEL_NAME)

    rewards:     List[float]  = []
    steps_taken: int          = 0
    observation: dict         = {}
    grade_score: Optional[float] = None

    try:
        # ── Reset environment ────────────────────────────────────────────────
        r = requests.post(
            f"{ENV_URL}/reset",
            params  = {"task_id": task_id},
            timeout = TIMEOUT,
        )
        r.raise_for_status()
        observation = r.json()

        # ── Episode loop ─────────────────────────────────────────────────────
        for step_num in range(1, MAX_STEPS + 1):
            steps_taken = step_num
            last_error: Optional[str] = None

            # Get action from LLM
            action = _ask_llm(observation, goal, step_num)
            action_str = f"{action['side']}_{action['ticker']}_{int(action['quantity'])}"

            # Send action to environment
            try:
                sr = requests.post(
                    f"{ENV_URL}/step",
                    json    = action,
                    timeout = TIMEOUT,
                )
                sr.raise_for_status()
                step_data   = sr.json()
                observation = step_data.get("observation", observation)
                reward      = float(step_data.get("reward", 0.0))
                done        = bool(step_data.get("done",   False))
                info        = step_data.get("info", {})
                last_error  = info.get("error") or None

            except Exception as exc:
                reward     = 0.0
                done       = False
                last_error = str(exc)[:120]

            rewards.append(reward)

            log_step(step_num, action_str, reward, done, last_error)

            if done:
                break

        # ── Get grader score ─────────────────────────────────────────────────
        try:
            gr = requests.get(f"{ENV_URL}/grade", timeout=TIMEOUT)
            if gr.status_code == 200:
                grade_score = float(gr.json().get("score", 0.0))
        except Exception:
            grade_score = None

    except Exception as exc:
        # Episode failed before any step — emit a synthetic step so [END] is valid
        last_error = str(exc)[:120]
        if not rewards:
            rewards     = [0.0]
            steps_taken = 1
            log_step(1, "HOLD_SPY_1", 0.0, False, last_error)

    # ── Compute final score ──────────────────────────────────────────────────
    score   = _normalise_score(rewards, grade_score)
    success = score >= PASS_SCORE

    log_end(success, steps_taken, score, rewards)

    return {
        "task_id":   task_id,
        "task_name": task_name,
        "score":     score,
        "steps":     steps_taken,
        "success":   success,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Entry point — runs all three tasks sequentially
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    results = []
    for task in TASKS:
        result = run_task(task)
        results.append(result)
        time.sleep(1)   # small pause between tasks

    # Print summary to stderr so it doesn't pollute the mandatory stdout format
    print("\n=== Baseline Summary ===", file=sys.stderr)
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        print(
            f"  [{status}] {r['task_name']}: score={r['score']:.2f}  steps={r['steps']}",
            file=sys.stderr,
        )
    print("========================", file=sys.stderr)


if __name__ == "__main__":
    main()