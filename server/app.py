"""QuantOpenEnv server: dashboard API, MCP tools for AI agents, and the OpenEnv interface."""
import ipaddress
import json
import random
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastmcp import FastMCP
from pydantic import BaseModel, Field
from sqlalchemy import select

from quantenv import llm_agent, market, store
from quantenv.agents import AGENTS
from quantenv.benchmark import RESULTS
from quantenv.env import CASH, TASKS, replay
from quantenv.tracing import TracedRun
from server.openenv_server import openenv

WEB = Path(__file__).parent.parent / "web" / "dist"
LLM_RUNS_A_DAY = 8  # Keeps within a free API plan
MAX_LIVE = 200
LIVE_SECONDS = 3600

live: dict[str, tuple[float, TracedRun]] = {}  # Unfinished episodes played by people or MCP agents
live_lock, llm_lock = threading.Lock(), threading.Lock()
calls: dict[str, deque] = defaultdict(deque)


def limit(key: str, most: int, seconds: int, message: str = "Too many requests. Wait a minute, then try again."):
    now = time.monotonic()
    with live_lock:
        if len(calls) > 5000:
            for old in [k for k, v in calls.items() if not v or v[-1] < now - 86400]:
                del calls[old]
        recent = calls[key]
        while recent and recent[0] < now - seconds:
            recent.popleft()
        if len(recent) >= most:
            raise HTTPException(429, message)
        recent.append(now)


def visitor(request: Request) -> str:
    address = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    try:
        return str(ipaddress.ip_address(address))
    except ValueError:
        return request.client.host if request.client else "unknown"


def begin(agent: str, label: str, task: str, seed: int | None) -> TracedRun:
    if task not in TASKS:
        raise HTTPException(422, f"Unknown market. Use one of: {', '.join(TASKS)}.")
    run = TracedRun(agent, label, task, random.randrange(1_000_000) if seed is None else seed)
    now = time.monotonic()
    with live_lock:
        expired = [k for k, (used, _) in live.items() if used < now - LIVE_SECONDS]
        if len(live) - len(expired) >= MAX_LIVE:
            expired.append(min(live, key=lambda k: live[k][0]))
        gone = [live.pop(k)[1] for k in expired]
        live[run.id] = (now, run)
    for old in gone:
        old.close("stopped")
    return run


def advance(run_id: str, target: float | None, reason: str, days: int = 1) -> dict:
    with live_lock:
        if run_id not in live:
            raise HTTPException(404, "This episode is over or has expired. Start a new one.")
        run = live[run_id][1]
        live[run_id] = (time.monotonic(), run)
    with run.lock:
        if run.episode.done:
            raise HTTPException(409, "This episode is over.")
        reward = 0.0
        for i in range(min(days, run.episode.days - run.episode.day)):
            reward += run.step(lambda seen, first=i == 0: (target, reason) if first else (None, "Keeps the position."))
    if run.episode.done:
        with live_lock:
            live.pop(run_id, None)
    return {"reward": round(reward, 6), **status(run)}


def status(run: TracedRun) -> dict:
    done = run.episode.done
    return {"run_id": run.id, "done": done, "seen": run.episode.observe(), "result": run.episode.result() if done else None}


mcp = FastMCP("QuantOpenEnv", instructions="Trade one stock index for 60 days. Start an episode, then call trade until done is true.")


@mcp.tool
def list_markets() -> dict:
    """The market periods an episode can use."""
    return {key: task["name"] for key, task in TASKS.items()}


@mcp.tool
def start_episode(market: str = "recent", seed: int | None = None) -> dict:
    """Start a 60-day episode with 10,000 dollars in cash. Returns a run_id and today's indicators."""
    limit("mcp", 60, 60)
    return status(begin("mcp", "MCP agent", market, seed))


@mcp.tool
def trade(run_id: str, target: float | None = None, reason: str = "", days: int = 1) -> dict:
    """Set the share of the portfolio held in the index (0 to 1, or leave out to hold) and move forward 1 to 5 days."""
    if target is not None and not 0 <= target <= 1:
        raise ValueError("target must be between 0 and 1.")
    return advance(run_id, target, reason or "No reason given.", min(max(days, 1), 5))


mcp_app = mcp.http_app(path="/mcp", stateless_http=True, json_response=True, host_origin_protection=False)


@asynccontextmanager
async def lifespan(app):
    store.start_up()
    if not recent_runs():  # Give a new database something to show
        for agent, task in (("trend", "crisis_2008"), ("rsi_macd", "recent"), ("ppo", "crash_2020")):
            play_to_end(TracedRun(agent, AGENTS[agent].label, task, 1), AGENTS[agent]())
    async with mcp_app.lifespan(app):
        yield


app = FastAPI(title="QuantOpenEnv", version="2.0.0", lifespan=lifespan)
openenv.register_routes(app)


class RunRequest(BaseModel):
    agent: str
    task: str = "recent"
    seed: int | None = Field(None, ge=0, le=10**9)


class PlayRequest(BaseModel):
    task: str = "recent"
    seed: int | None = Field(None, ge=0, le=10**9)


class TradeRequest(BaseModel):
    target: float | None = Field(None, ge=0, le=1)
    days: int = Field(1, ge=1, le=5)


@app.get("/api/info")
def info():
    agents = [{"name": a.name, "label": a.label, "ready": True} for a in AGENTS.values()]
    agents.append({"name": "llm", "label": llm_agent.LanguageModel.label, "ready": bool(llm_agent.API_KEY)})
    return {"agents": agents, "tasks": [{"name": k, "label": t["name"]} for k, t in TASKS.items()], "benchmark": json.loads(RESULTS.read_text())}


def play_to_end(run: TracedRun, agent):
    try:
        while not run.episode.done:
            run.step(agent.decide)
    except Exception as e:
        print(f"Run {run.id} failed: {type(e).__name__}: {str(e)[:200]}")
        run.close("failed")


def play_llm(run: TracedRun):
    try:
        play_to_end(run, llm_agent.LanguageModel())
    finally:
        with live_lock:
            live.pop(run.id, None)
        llm_lock.release()


@app.post("/api/runs")
def start_run(body: RunRequest, request: Request, background: BackgroundTasks):
    limit(f"run {visitor(request)}", 20, 60)
    if body.agent == "llm":
        if not llm_agent.API_KEY:
            raise HTTPException(503, "The language model is off because this server has no API key.")
        if not llm_lock.acquire(blocking=False):
            raise HTTPException(429, "The language model is busy with another run. Try again in a few minutes.")
        try:
            limit("llm", LLM_RUNS_A_DAY, 86400, "The language model has used its free runs for today. Try another agent.")
            run = begin("llm", llm_agent.LanguageModel.label, body.task, body.seed)
        except BaseException:
            llm_lock.release()
            raise
        background.add_task(play_llm, run)
        return {"id": run.id}
    if body.agent not in AGENTS:
        raise HTTPException(422, "Unknown agent.")
    run = begin(body.agent, AGENTS[body.agent].label, body.task, body.seed)
    play_to_end(run, AGENTS[body.agent]())
    with live_lock:
        live.pop(run.id, None)
    return {"id": run.id}


@app.get("/api/runs")
def recent_runs():
    with store.Session() as db:
        rows = db.scalars(select(store.Run).where(store.Run.status == "done").order_by(store.Run.created_at.desc()).limit(12))
        return [{"id": r.id, "label": r.label, "task": r.task, "score": r.score, "return": r.result["return"], "created": r.created_at.isoformat()} for r in rows]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    with store.Session() as db:
        run = db.get(store.Run, run_id)
        if not run:
            raise HTTPException(404, "This run does not exist, or it was removed to make room for newer ones.")
        body = {"id": run.id, "agent": run.agent, "label": run.label, "task": run.task, "seed": run.seed, "status": run.status, "result": run.result}
        if run.status == "running":
            entry = live.get(run_id)
            return {**body, "day": entry[1].episode.day if entry else 0}
        spans = db.scalars(select(store.Span).where(store.Span.run_id == run_id).order_by(store.Span.start_us)).all()
    days = sum(s.name == "day" for s in spans)
    return {
        **body, "dates": [str(d) for d in market.DATES[run.start:run.start + days + 1]],
        "prices": [round(float(p) * 100 / float(market.CLOSE[run.start]), 3) for p in market.CLOSE[run.start:run.start + days + 1]],
        "buy_and_hold": [round(v, 2) for v in replay(run.start, days, 1.0).values] if days else [CASH],
        "half": [round(v, 2) for v in replay(run.start, days, 0.5).values] if days else [CASH],
        "spans": [{"id": s.id, "parent": s.parent, "name": s.name, "start": s.start_us, "duration": s.duration_us, "attributes": s.attributes} for s in spans],
    }


@app.post("/api/play")
def play(body: PlayRequest, request: Request):
    limit(f"run {visitor(request)}", 20, 60)
    return status(begin("person", "Person", body.task, body.seed))


@app.post("/api/play/{run_id}")
def play_step(run_id: str, body: TradeRequest, request: Request):
    limit(f"step {visitor(request)}", 240, 60)
    return advance(run_id, body.target, "Chosen by a person.", body.days)


app.mount("/tools", mcp_app)
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


def main():
    import os

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
