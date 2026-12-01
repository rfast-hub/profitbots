"""The main loop. Runs unattended for as long as you like.

Each tick:  prices -> simulated sales -> agent turns -> safety checks ->
            equity snapshot -> (maybe) selection -> (maybe) report.

Control states (set from the dashboard or CLI, stored in the DB):
  running  normal operation
  paused   nothing happens until resumed
  halted   tripped automatically by the experiment drawdown limit
  stopped  the loop exits
"""

from __future__ import annotations

import json
import logging
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .agent import AgentRunner
from .brokers import AlpacaBroker, make_broker
from .config import Config
from .db import DB
from .evolution import Evolution
from .llm import Budget, make_llm
from .market import Market
from .report import write_report
from .tools import Toolbox
from .treasury import Treasury

log = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.db = DB(cfg.data_path / "evolab.db")
        self.budget = Budget(self.db, cfg.limits)
        self.llm = make_llm(cfg.llm, self.budget)
        self.treasury = Treasury(self.db, cfg.limits)
        self.market = Market(cfg, self.db, self.treasury)
        self.broker = make_broker(cfg, self.db, self.treasury, self.market)
        self.toolbox = Toolbox(cfg, self.db, self.treasury, self.market, self.broker, self.llm)
        self.runner = AgentRunner(cfg, self.db, self.llm, self.toolbox)
        self.evolution = Evolution(cfg, self.db, self.treasury, self.broker, self.llm)
        self._stop = threading.Event()

    # -- setup -------------------------------------------------------------------------
    def setup(self) -> None:
        if isinstance(self.broker, AlpacaBroker):
            acct = self.broker.account()
            cash = float(acct.get("cash", 0))
            if cash < self.cfg.limits.starting_pool_usd:
                raise RuntimeError(f"Alpaca account has ${cash:.2f}, less than starting_pool_usd.")
            mode = "LIVE (real money)" if self.broker.is_real else "paper"
            self.db.event(self.tick, "setup", f"Connected to Alpaca {mode}.", level="alert")
        self.treasury.init_pool(self.cfg.limits.starting_pool_usd)
        if self.db.get_meta("status") is None:
            self.db.set_meta("status", "running")
            self.db.set_meta("started_at", time.time())
            self.db.set_meta("config", json.loads(json.dumps(self.cfg, default=lambda o: o.__dict__)))
        if not self.db.one("SELECT id FROM agents LIMIT 1"):
            self.broker.refresh_prices(self.tick)
            self.evolution.seed_population(self.tick)
            self._snapshot(self.tick)
            self.db.event(self.tick, "setup", "Experiment started.", level="alert")

    @property
    def tick(self) -> int:
        return int(self.db.get_meta("tick", 0))

    # -- main loop -------------------------------------------------------------------------
    def run(self) -> None:
        self.setup()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: self._stop.set())
            except ValueError:  # not in main thread (e.g. tests)
                pass
        log.info("Running. Dashboard: `evolab dashboard`. Stop with Ctrl+C.")
        while not self._stop.is_set():
            status = self.db.get_meta("status", "running")
            if status == "stopped":
                break
            if status in ("paused", "halted"):
                self._stop.wait(5)
                continue
            started = time.time()
            self.step()
            if self.cfg.run.max_ticks and self.tick >= self.cfg.run.max_ticks:
                self.db.event(self.tick, "finished", "Reached max_ticks.", level="alert")
                self.db.set_meta("status", "stopped")
                break
            remaining = self.cfg.run.tick_seconds - (time.time() - started)
            if remaining > 0:
                self._stop.wait(remaining)
        write_report(self.cfg, self.db, self.treasury, self.broker)
        log.info("Stopped at tick %s.", self.tick)

    def step(self) -> None:
        tick = self.tick + 1
        self.db.set_meta("tick", tick)
        try:
            self.broker.refresh_prices(tick)
        except Exception as e:  # noqa: BLE001 - stale prices are better than a crash
            self.db.event(tick, "price_error", str(e), level="warn")
        self.market.simulate_sales(tick)

        if tick % self.cfg.run.agent_act_every_ticks == 0:
            active = [a["id"] for a in self.db.query("SELECT id FROM agents WHERE status='active'")]
            with ThreadPoolExecutor(max_workers=self.cfg.run.concurrency) as pool:
                list(pool.map(lambda aid: self._safe_turn(aid, tick), active))

        self._safety_checks(tick)
        self._snapshot(tick)

        gen_start = int(self.db.get_meta("generation_start_tick", 0))
        if tick - gen_start >= self.cfg.evolution.generation_length_ticks:
            summary = self.evolution.run_generation(tick)
            log.info("Generation complete: %s", summary)
        if tick % self.cfg.run.report_every_ticks == 0:
            write_report(self.cfg, self.db, self.treasury, self.broker)

    def _safe_turn(self, agent_id: str, tick: int) -> None:
        try:
            self.runner.run_turn(agent_id, tick)
        except Exception as e:  # noqa: BLE001
            log.exception("Turn failed for %s", agent_id)
            self.db.event(tick, "turn_error", f"{type(e).__name__}: {e}", agent_id, "warn")

    # -- safety ------------------------------------------------------------------------------
    def _safety_checks(self, tick: int) -> None:
        lim = self.cfg.limits
        prices = self.broker.prices()
        for a in self.db.query("SELECT * FROM agents WHERE status='active'"):
            equity = self.treasury.equity(a["id"], prices)
            if equity < a["allocated"] * (1 - lim.agent_drawdown_freeze_pct):
                self.db.execute("UPDATE agents SET status='frozen' WHERE id=?", (a["id"],))
                self.db.execute("UPDATE products SET ad_budget_per_tick=0 WHERE agent_id=?", (a["id"],))
                self.db.event(tick, "frozen", f"Equity ${equity:.2f} hit the drawdown limit.",
                              a["id"], "warn")
        start = float(self.db.get_meta("starting_capital", lim.starting_pool_usd))
        total = self.treasury.total_equity(prices)
        if total < start * (1 - lim.experiment_drawdown_halt_pct):
            self.db.execute("UPDATE products SET ad_budget_per_tick=0")
            self.db.set_meta("status", "halted")
            self.db.event(tick, "halted", f"Experiment equity ${total:.2f} fell below the "
                          f"{lim.experiment_drawdown_halt_pct:.0%} drawdown limit. All agents halted.",
                          level="alert")

    def _snapshot(self, tick: int) -> None:
        prices = self.broker.prices()
        for a in self.db.query("SELECT id FROM agents WHERE status != 'retired'"):
            self.db.execute("INSERT OR REPLACE INTO equity_history(tick, agent_id, equity) VALUES(?,?,?)",
                            (tick, a["id"], round(self.treasury.equity(a["id"], prices), 4)))
        self.db.execute("INSERT OR REPLACE INTO equity_history(tick, agent_id, equity) VALUES(?,?,?)",
                        (tick, "__total__", round(self.treasury.total_equity(prices), 4)))
