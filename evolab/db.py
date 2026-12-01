"""SQLite persistence. One file holds the whole experiment, so a run survives
restarts and the dashboard can read it while the orchestrator writes (WAL)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    generation INTEGER NOT NULL,
    parent_ids TEXT NOT NULL DEFAULT '[]',
    genome TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',      -- active | frozen | retired
    cash REAL NOT NULL DEFAULT 0,
    allocated REAL NOT NULL DEFAULT 0,          -- capital given by the pool
    born_tick INTEGER NOT NULL,
    retired_tick INTEGER,
    retire_reason TEXT,
    strikes INTEGER NOT NULL DEFAULT 0,
    fitness REAL,
    lessons TEXT NOT NULL DEFAULT '[]',         -- inherited + learned notes
    llm_cost REAL NOT NULL DEFAULT 0,
    turns INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    title TEXT NOT NULL,
    niche TEXT NOT NULL,
    description TEXT NOT NULL,
    price REAL NOT NULL,
    ad_budget_per_tick REAL NOT NULL DEFAULT 0,
    quality REAL NOT NULL,
    appeal REAL NOT NULL,
    fair_price REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',      -- active | paused | rejected
    created_tick INTEGER NOT NULL,
    units_sold INTEGER NOT NULL DEFAULT 0,
    revenue REAL NOT NULL DEFAULT 0,
    content_path TEXT,
    judge_notes TEXT,
    real_units INTEGER NOT NULL DEFAULT 0,      -- sales on real marketplaces
    real_revenue REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS positions (
    agent_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    qty REAL NOT NULL,
    avg_price REAL NOT NULL,
    PRIMARY KEY (agent_id, symbol)
);

CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tick INTEGER NOT NULL,
    agent_id TEXT,
    kind TEXT NOT NULL,
    amount REAL NOT NULL,                       -- + money in, - money out
    is_real INTEGER NOT NULL DEFAULT 0,         -- 1 = real money moved
    product_id INTEGER,
    memo TEXT
);

CREATE TABLE IF NOT EXISTS equity_history (
    tick INTEGER NOT NULL,
    agent_id TEXT NOT NULL,                     -- '__total__' for the experiment
    equity REAL NOT NULL,
    PRIMARY KEY (tick, agent_id)
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    tick INTEGER NOT NULL,
    level TEXT NOT NULL,                        -- info | warn | alert
    agent_id TEXT,
    kind TEXT NOT NULL,
    message TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ideas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tick INTEGER NOT NULL,
    agent_id TEXT NOT NULL,
    title TEXT NOT NULL,
    pitch TEXT NOT NULL,
    needed_tools TEXT NOT NULL,
    est_monthly_profit REAL,
    votes INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tick INTEGER NOT NULL,
    agent_id TEXT NOT NULL,
    entry TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prices (
    tick INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    price REAL NOT NULL,
    PRIMARY KEY (tick, symbol)
);

CREATE INDEX IF NOT EXISTS idx_ledger_agent ON ledger(agent_id);
CREATE INDEX IF NOT EXISTS idx_events_tick ON events(tick);
CREATE INDEX IF NOT EXISTS idx_products_agent ON products(agent_id);
CREATE INDEX IF NOT EXISTS idx_journal_agent ON journal(agent_id);
"""


class DB:
    """Thread-safe wrapper. All writes go through one connection under a lock."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)

    # -- generic helpers ---------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self.lock:
            return self.conn.execute(sql, tuple(params))

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def transaction(self):
        return _Tx(self)

    # -- meta --------------------------------------------------------------
    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.one("SELECT value FROM meta WHERE key=?", (key,))
        return json.loads(row["value"]) if row else default

    def set_meta(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )

    # -- logging -------------------------------------------------------------
    def event(self, tick: int, kind: str, message: str, agent_id: str | None = None,
              level: str = "info") -> None:
        self.execute(
            "INSERT INTO events(ts, tick, level, agent_id, kind, message) VALUES(?,?,?,?,?,?)",
            (time.time(), tick, level, agent_id, kind, message[:2000]),
        )

    def journal(self, tick: int, agent_id: str, entry: str) -> None:
        self.execute("INSERT INTO journal(tick, agent_id, entry) VALUES(?,?,?)",
                     (tick, agent_id, entry[:4000]))


class _Tx:
    """Reentrant transaction: nested `with db.transaction()` blocks join the
    outermost one, which commits (or rolls back) everything at the end."""

    _depth = threading.local()

    def __init__(self, db: DB):
        self.db = db

    def _get_depth(self) -> int:
        return getattr(self._depth, str(id(self.db)), 0)

    def _set_depth(self, value: int) -> None:
        setattr(self._depth, str(id(self.db)), value)

    def __enter__(self):
        self.db.lock.acquire()
        try:
            if self._get_depth() == 0:
                self.db.conn.execute("BEGIN IMMEDIATE")
        except BaseException:
            self.db.lock.release()
            raise
        self._set_depth(self._get_depth() + 1)
        return self.db

    def __exit__(self, exc_type, exc, tb):
        depth = self._get_depth() - 1
        self._set_depth(depth)
        try:
            if depth == 0:
                self.db.conn.execute("ROLLBACK" if exc_type else "COMMIT")
        finally:
            self.db.lock.release()
        return False
