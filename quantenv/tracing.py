"""Runs an episode and records every decision as an OpenTelemetry trace.

Each run is one trace: episode > day > decide and fill. The spans are saved in the database for the dashboard,
and also sent to any OpenTelemetry collector when OTEL_EXPORTER_OTLP_ENDPOINT is set.
"""
import json
import os
import threading
from collections import defaultdict

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from . import store
from .env import Episode


class SpanCollector(SpanProcessor):
    """Keeps the spans of a run in memory until the run is saved."""

    def __init__(self):
        self.spans, self.lock = defaultdict(list), threading.Lock()

    def on_end(self, span):
        run_id = f"{span.context.trace_id:032x}"
        with self.lock:
            self.spans[run_id].append({
                "run_id": run_id, "id": f"{span.context.span_id:016x}", "parent": f"{span.parent.span_id:016x}" if span.parent else None,
                "name": span.name, "start_us": span.start_time // 1000, "duration_us": (span.end_time - span.start_time) // 1000,
                "attributes": dict(span.attributes),
            })

    def take(self, run_id: str) -> list[dict]:
        with self.lock:
            return self.spans.pop(run_id, [])


collector = SpanCollector()
provider = TracerProvider(resource=Resource.create({"service.name": "quantopenenv"}))
provider.add_span_processor(collector)
if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
tracer = provider.get_tracer("quantopenenv")


class TracedRun:
    def __init__(self, agent: str, label: str, task: str, seed: int):
        self.episode = Episode(task, seed)
        self.root = tracer.start_span("episode", attributes={"agent": agent, "task": task, "seed": seed})
        self.id = f"{self.root.get_span_context().trace_id:032x}"
        self.saved, self.lock = False, threading.Lock()
        store.add_run(id=self.id, agent=agent, label=label, task=task, seed=seed, start=self.episode.start)

    def step(self, decide) -> float:
        """`decide` takes the observation and returns (target or None, reason)."""
        seen = self.episode.observe()
        with tracer.start_as_current_span("day", context=trace.set_span_in_context(self.root)) as day:
            day.set_attributes({"day": seen["day"], "seen": json.dumps(seen)})
            with tracer.start_as_current_span("decide") as span:
                target, reason = decide(seen)
                span.set_attributes({"target": -1.0 if target is None else float(target), "reason": reason[:500]})
            with tracer.start_as_current_span("fill") as span:
                reward, fill = self.episode.step(target)
                span.set_attributes({"shares": fill.shares, "price": fill.price, "cost": fill.cost})
            day.set_attributes({"reward": reward, "value": self.episode.value, "weight": self.episode.weight})
        if self.episode.done:
            self.close()
        return reward

    def close(self, status: str = "done"):
        if self.saved:
            return
        self.saved = True
        result = self.episode.result() if self.episode.done else None
        if result:
            self.root.set_attributes(result)
        self.root.end()
        store.finish_run(self.id, status if result or status != "done" else "stopped", result, collector.take(self.id))
