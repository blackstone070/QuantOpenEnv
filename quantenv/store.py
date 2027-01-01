"""Runs and their trace spans. Uses PostgreSQL when DATABASE_URL is set, otherwise a local SQLite file."""
import os
from datetime import UTC, datetime

from sqlalchemy import JSON, BigInteger, Column, DateTime, Float, ForeignKey, Integer, String, create_engine, delete, select, update
from sqlalchemy.orm import declarative_base, sessionmaker

KEEP_RUNS = 500

url = os.getenv("DATABASE_URL", "").strip() or "sqlite:////tmp/quantopenenv.db"
if url.startswith(("postgres://", "postgresql://")):
    url = "postgresql+psycopg://" + url.split("://", 1)[1]
engine = create_engine(url, pool_pre_ping=True, pool_recycle=300, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
Session = sessionmaker(engine, expire_on_commit=False)
Base = declarative_base()


class Run(Base):
    __tablename__ = "stock_runs"
    id = Column(String(32), primary_key=True)  # The OpenTelemetry trace ID
    agent = Column(String(40), nullable=False)
    label = Column(String(80), nullable=False)
    symbol = Column(String(20), nullable=False)
    name = Column(String(120), nullable=False)
    currency = Column(String(10), nullable=False)
    period = Column(String(20), nullable=False)
    seed = Column(Integer, nullable=False)
    status = Column(String(10), nullable=False, default="running")
    score = Column(Float)
    result = Column(JSON)
    chart = Column(JSON)  # Dates and the two portfolios to compare with, kept because Yahoo's adjusted prices change over time
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC), index=True)


class Span(Base):
    __tablename__ = "stock_spans"
    run_id = Column(String(32), ForeignKey("stock_runs.id", ondelete="CASCADE"), primary_key=True)
    id = Column(String(16), primary_key=True)
    parent = Column(String(16))
    name = Column(String(60), nullable=False)
    start_us = Column(BigInteger, nullable=False)
    duration_us = Column(BigInteger, nullable=False)
    attributes = Column(JSON, nullable=False)


def start_up():
    Base.metadata.create_all(engine)
    with Session() as db:  # A run cannot continue after a restart
        db.execute(update(Run).where(Run.status == "running").values(status="stopped"))
        db.commit()


def add_run(**fields):
    with Session() as db:
        db.add(Run(**fields))
        old = select(Run.id).order_by(Run.created_at.desc()).offset(KEEP_RUNS).limit(1000)
        ids = list(db.scalars(old))
        if ids:
            db.execute(delete(Span).where(Span.run_id.in_(ids)))
            db.execute(delete(Run).where(Run.id.in_(ids)))
        db.commit()


def finish_run(run_id: str, status: str, result: dict | None, chart: dict, spans: list[dict]):
    with Session() as db:
        db.execute(update(Run).where(Run.id == run_id).values(status=status, result=result, chart=chart, score=result and result["score"]))
        if spans:
            db.bulk_insert_mappings(Span, spans)
        db.commit()
