"""Score every agent on the same market windows: python -m quantenv.benchmark

Writes data/benchmark.json. With --check it fails if the saved results no longer match the code.
"""
import json
import statistics
import sys
from pathlib import Path

from .agents import AGENTS
from .env import TASKS, Episode

RESULTS = Path(__file__).parent.parent / "data" / "benchmark.json"
SEEDS = 100


def run(agent, task: str, seed: int) -> dict:
    episode = Episode(task, seed)
    while not episode.done:
        episode.step(agent.decide(episode.observe())[0])
    return episode.result()


def benchmark() -> dict:
    rows = []
    for name, kind in AGENTS.items():
        agent, tasks = kind(), {}
        for task in TASKS:
            results = [run(agent, task, seed) for seed in range(SEEDS)]
            tasks[task] = {key: round(statistics.mean(r[key] for r in results), 4) for key in ("score", "return", "max_drawdown", "trades")}
        rows.append({"agent": name, "label": agent.label, "score": round(statistics.mean(t["score"] for t in tasks.values()), 4), "tasks": tasks})
    return {"seeds": SEEDS, "agents": sorted(rows, key=lambda row: -row["score"])}


if __name__ == "__main__":
    results = benchmark()
    if "--check" in sys.argv:
        if results != json.loads(RESULTS.read_text()):
            sys.exit("data/benchmark.json does not match the code. Run python -m quantenv.benchmark and commit the result.")
        print("Saved results match.")
    else:
        RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    for row in results["agents"]:
        print(f"{row['label']:30}{row['score']:.3f}  " + "  ".join(f"{t} {r['score']:.3f} ({r['return']:+.1%})" for t, r in row["tasks"].items()))
