import json
import os
import socket
import tempfile
import threading
import time

import httpx
import pytest

os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/test.db")

import uvicorn
from openenv.core.generic_client import GenericEnvClient

from quantenv import llm_agent, market
from server import app as server
from tests.test_market import made_up


@pytest.fixture(scope="module")
def url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    running = uvicorn.Server(uvicorn.Config(server.app, port=port, log_level="warning"))
    threading.Thread(target=running.run, daemon=True).start()
    while not running.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    running.should_exit = True


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    def find(symbol):
        if symbol == "SPY":
            return market.bundled()
        if symbol == "MADE.NS":
            return made_up(symbol)
        raise market.MarketError(f"Yahoo Finance has no prices for {symbol}.")
    monkeypatch.setattr(market, "_find", find)
    server.calls.clear()


def test_run_saves_a_full_trace(url):
    run_id = httpx.post(f"{url}/api/runs", json={"agent": "trend", "symbol": "made.ns", "seed": 4}).json()["id"]
    run = httpx.get(f"{url}/api/runs/{run_id}").json()
    names = [s["name"] for s in run["spans"]]
    assert run["status"] == "done" and names.count("day") == names.count("decide") == names.count("fill") == 60
    assert len(run["dates"]) == len(run["buy_and_hold"]) == 61
    assert (run["symbol"], run["name"], run["currency"]) == ("MADE.NS", "Made Up Limited", "INR")
    days = {s["id"] for s in run["spans"] if s["name"] == "day"}
    assert all(s["parent"] in days for s in run["spans"] if s["name"] in ("decide", "fill"))


def test_person_can_play_and_dates_come_last(url):
    game = httpx.post(f"{url}/api/play", json={"seed": 9}).json()
    assert "dates" not in httpx.get(f"{url}/api/runs/{game['run_id']}").json()
    while not game["done"]:
        game = httpx.post(f"{url}/api/play/{game['run_id']}", json={"target": 0.5 if game["seen"]["day"] == 0 else None, "days": 5}).json()
    assert game["result"]["score"] == 0.5
    assert len(httpx.get(f"{url}/api/runs/{game['run_id']}").json()["dates"]) == 61
    assert httpx.post(f"{url}/api/play/{game['run_id']}", json={}).status_code == 404


def test_games_do_not_affect_each_other(url):
    a, b = (httpx.post(f"{url}/api/play", json={"seed": 1}).json()["run_id"] for _ in range(2))
    httpx.post(f"{url}/api/play/{a}", json={"target": 1})
    assert httpx.post(f"{url}/api/play/{b}", json={}).json()["seen"]["shares"] == 0


def test_limits_and_bad_input(url):
    assert httpx.post(f"{url}/api/runs", json={"agent": "nobody"}).status_code == 422
    assert httpx.post(f"{url}/api/runs", json={"agent": "cash", "period": "1850"}).status_code == 422
    missing = httpx.post(f"{url}/api/runs", json={"agent": "cash", "symbol": "NOPE"})
    assert missing.status_code == 422 and "NOPE" in missing.json()["detail"]
    early = httpx.post(f"{url}/api/runs", json={"agent": "cash", "symbol": "MADE.NS", "period": "2008"})
    assert early.status_code == 422 and "another" in early.json()["detail"]
    codes = [httpx.post(f"{url}/api/play", json={}).status_code for _ in range(25)]
    assert codes.count(429) >= 5


def test_stock_details_and_comparison(url):
    stock = httpx.get(f"{url}/api/stocks/MADE.NS").json()
    assert stock["currency"] == "INR" and "2008" not in stock["periods"] and "any" in stock["periods"]
    result = httpx.get(f"{url}/api/stocks/SPY/compare").json()
    assert result["windows"] > 20 and {a["agent"] for a in result["agents"]} == set(server.AGENTS)
    assert httpx.get(f"{url}/api/search", params={"q": "reliance"}).json()[0]["symbol"] == "RELIANCE.NS"


def test_mcp_agent_can_trade(url):
    def tool(name, **arguments):
        reply = httpx.post(f"{url}/tools/mcp", headers={"accept": "application/json, text/event-stream"},
                           json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}).json()
        return reply["result"]
    game = tool("start_episode", symbol="MADE.NS", seed=2)["structuredContent"]
    assert tool("trade", run_id=game["run_id"], target=2)["isError"]
    while not game["done"]:
        game = tool("trade", run_id=game["run_id"], target=1, reason="Test", days=5)["structuredContent"]
    assert game["result"]["trades"] >= 1


def test_openenv_client(url):
    with GenericEnvClient(base_url=url).sync() as env:
        env.reset(seed=3, symbol="SPY", period="2008")
        for day in range(60):
            step = env.step({"target": 0.5 if day == 0 else None})
        assert step.done and step.observation["result"]["score"] == 0.5


class Provider:
    """Stands in for the language model API: one rate limit, one bad answer, then good ones."""

    def __init__(self):
        self.count = 0

    def __call__(self, url, **kwargs):
        self.count += 1
        request = httpx.Request("POST", url)
        if self.count == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, request=request)
        text = "I would buy." if self.count == 2 else json.dumps({"target": 0.6, "reason": "Steady uptrend."})
        return httpx.Response(200, request=request, json={"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 400, "completion_tokens": 20}})


def wait_for(url, run_id):
    for _ in range(100):
        run = httpx.get(f"{url}/api/runs/{run_id}").json()
        if run["status"] != "running":
            return run
        time.sleep(0.1)


def test_language_model_run(url, monkeypatch):
    assert httpx.post(f"{url}/api/runs", json={"agent": "llm"}).status_code == 503
    monkeypatch.setattr(llm_agent, "API_KEY", "test")
    monkeypatch.setattr(llm_agent.httpx, "post", provider := Provider())
    client = httpx.Client()
    run = wait_for(url, client.post(f"{url}/api/runs", json={"agent": "llm", "seed": 1}).json()["id"])
    chats = [s for s in run["spans"] if s["name"].startswith("chat")]
    checks = [s["attributes"]["result"] for s in run["spans"] if s["name"] == "risk_check"]
    assert run["status"] == "done" and provider.count == 14 and len(chats) == 13
    assert checks[0] != "Accepted" and set(checks[1:]) == {"Accepted"}
    assert chats[0]["attributes"]["gen_ai.usage.input_tokens"] == 400


def test_language_model_failure_is_reported(url, monkeypatch):
    monkeypatch.setattr(llm_agent, "API_KEY", "test")
    monkeypatch.setattr(llm_agent.httpx, "post", lambda url, **k: httpx.Response(401, request=httpx.Request("POST", url)))
    client = httpx.Client()
    for _ in range(2):  # The second run proves the lock was released
        run = wait_for(url, client.post(f"{url}/api/runs", json={"agent": "llm"}).json()["id"])
        assert run["status"] == "failed" and run["result"] is None


def test_risk_check_limits_exposure_after_losses():
    state = {"seen": {"drawdown": 0.15}, "answer": '{"target": 0.9, "reason": "All in."}'}
    assert "0.5" in llm_agent.risk_check(state)["problem"]
