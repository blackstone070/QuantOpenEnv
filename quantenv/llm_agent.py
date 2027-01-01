"""A language model that trades, built as a LangGraph graph: trader > risk check > (try again or accept).

Works with any OpenAI-compatible API. Set LLM_API_KEY, and LLM_BASE_URL and LLM_MODEL to change the provider.
"""
import json
import os
import re
import time
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from .tracing import tracer

API_KEY = os.getenv("LLM_API_KEY", "").strip()
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
EVERY = 5  # Ask once a trading week, which keeps a run within free API limits
TRIES = 2

SYSTEM = """You manage a 10,000 dollar portfolio of cash and one stock index for 60 trading days.
Your score rises with return and falls with a fifth of the worst drawdown. Each trade costs 0.1% of the amount traded.
Prices are rescaled and the dates are hidden. Judge only from the numbers you are given.
Answer with JSON only: {"target": share of the portfolio in the index from 0 to 1, "reason": "one short sentence"}"""


class State(TypedDict, total=False):
    seen: dict
    history: list[str]
    answer: str
    problem: str
    target: float
    reason: str
    tries: int


def ask(messages: list[dict]) -> str:
    with tracer.start_as_current_span(f"chat {MODEL}") as span:
        span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.request.model": MODEL, "gen_ai.input.messages": json.dumps(messages)[:6000]})
        for attempt in range(4):
            reply = httpx.post(f"{BASE_URL}/chat/completions", headers={"Authorization": f"Bearer {API_KEY}"}, timeout=60,
                               json={"model": MODEL, "messages": messages, "temperature": 0.2, "max_tokens": 1500})
            if reply.status_code != 429 and reply.status_code < 500 or attempt == 3:
                break
            try:
                wait = float(reply.headers.get("retry-after", ""))
            except ValueError:
                wait = 2.0 * 2**attempt
            time.sleep(min(wait, 30))
        span.set_attribute("http.response.status_code", reply.status_code)
        reply.raise_for_status()
        data = reply.json()
        text = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        span.set_attributes({"gen_ai.usage.input_tokens": usage.get("prompt_tokens", 0), "gen_ai.usage.output_tokens": usage.get("completion_tokens", 0), "gen_ai.output.messages": text[:2000]})
        return text


def trader(state: State) -> State:
    prompt = "Market and portfolio now:\n" + json.dumps(state["seen"]) + "\n\nYour earlier decisions:\n" + ("\n".join(state["history"]) or "None yet.")
    if state.get("problem"):
        prompt += f"\n\nYour last answer was rejected: {state['problem']} Answer again."
    return {"answer": ask([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]), "tries": state.get("tries", 0) + 1}


def risk_check(state: State) -> State:
    """Plain code, so the model cannot talk its way past the limits."""
    with tracer.start_as_current_span("risk_check") as span:
        problem = ""
        try:
            answer = json.loads(re.search(r"\{.*\}", state["answer"], re.DOTALL).group())
            target, reason = float(answer["target"]), str(answer.get("reason", ""))
        except (AttributeError, KeyError, TypeError, ValueError):
            target, reason, problem = -1.0, "", "It was not the JSON that was asked for."
        if not problem and not 0 <= target <= 1:
            problem = "target must be between 0 and 1."
        elif not problem and state["seen"]["drawdown"] > 0.1 and target > 0.5:
            problem = "The portfolio is more than 10% below its peak, so target may not be above 0.5."
        span.set_attribute("result", problem or "Accepted")
        return {"problem": problem, "target": target, "reason": reason}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("trader", trader)
    graph.add_node("risk_check", risk_check)
    graph.add_edge(START, "trader")
    graph.add_edge("trader", "risk_check")
    graph.add_conditional_edges("risk_check", lambda s: "trader" if s["problem"] and s["tries"] < TRIES else END)
    return graph.compile()


GRAPH = build_graph()


class LanguageModel:
    name, label = "llm", f"Language model ({MODEL.split('/')[-1]})"

    def __init__(self):
        self.history: list[str] = []

    def decide(self, seen: dict) -> tuple[float | None, str]:
        if seen["day"] % EVERY:
            return None, f"Decides every {EVERY} days."
        state = GRAPH.invoke({"seen": seen, "history": self.history[-6:]})
        if state["problem"]:
            self.history.append(f"Day {seen['day']}: no change.")
            return None, f"Kept the position. The answer was rejected: {state['problem']}"
        self.history.append(f"Day {seen['day']}: target {state['target']:.0%}. {state['reason']}")
        return state["target"], state["reason"] or "No reason given."
