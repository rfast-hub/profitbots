"""Selection, reproduction and retirement.

The orchestrator (not the agents) runs this between generations:
  1. Score each agent by return on its capital over the generation.
  2. Retire the worst, any frozen agents, and repeat rule-breakers; their
     holdings are sold and their cash goes back to the pool.
  3. Give the best agents more capital (up to a cap).
  4. Refill the population with mutated clones / crossovers of the best, plus
     a few brand-new random agents to keep diversity.
"""

from __future__ import annotations

import json
import random
import uuid

from .brokers import Broker
from .config import Config
from .db import DB
from .genome import Genome, crossover, mutate, random_genome
from .llm import BaseLLM, BudgetExceeded
from .treasury import Treasury

NAMES = ["Ada", "Bram", "Cleo", "Dax", "Echo", "Fenn", "Gia", "Hux", "Iris", "Juno", "Kai", "Lux",
         "Milo", "Nova", "Orin", "Pax", "Quinn", "Rhea", "Sol", "Tess", "Uma", "Vex", "Wren", "Xan",
         "Yara", "Zed"]

MUTATION_SYSTEM = """You design strategy variations for AI agents in an evolutionary business \
experiment. Given a parent agent's strategy and its results, write ONE new strategy (2-3 \
sentences) that keeps what worked and makes one bold, creative, legal change. Output only the \
strategy text."""

LESSONS_SYSTEM = """Distil an AI business agent's journal and results into at most 4 short, \
concrete, reusable lessons for its offspring (one per line, no bullets or numbering)."""


class Evolution:
    def __init__(self, cfg: Config, db: DB, treasury: Treasury, broker: Broker, llm: BaseLLM):
        self.cfg = cfg
        self.db = db
        self.treasury = treasury
        self.broker = broker
        self.llm = llm
        self.rng = random.Random(cfg.market.seed * 7 + int(db.get_meta("generation", 0)))

    # -- lifecycle --------------------------------------------------------------------
    def spawn(self, genome: Genome, tick: int, parents: list[str] | None = None,
              lessons: list[str] | None = None) -> str | None:
        capital = self.cfg.limits.initial_capital_per_agent
        if self.treasury.pool_cash < capital:
            return None
        gen = int(self.db.get_meta("generation", 0))
        agent_id = uuid.uuid4().hex[:8]
        name = f"{self.rng.choice(NAMES)}-{gen}{agent_id[:3]}"
        self.db.execute(
            "INSERT INTO agents(id, name, generation, parent_ids, genome, born_tick, lessons) "
            "VALUES(?,?,?,?,?,?,?)",
            (agent_id, name, gen, json.dumps(parents or []), json.dumps(genome.to_dict()), tick,
             json.dumps(lessons or [])))
        self.treasury.allocate(agent_id, capital, tick)
        self.db.event(tick, "birth",
                      f"{name} born ({genome.archetype}) from {parents or 'scratch'}", agent_id)
        return agent_id

    def retire(self, agent_id: str, tick: int, reason: str) -> None:
        self.broker.liquidate(agent_id, tick)
        self.db.execute("UPDATE products SET status='paused' WHERE agent_id=? AND status='active'",
                        (agent_id,))
        returned = self.treasury.reclaim_all(agent_id, tick, f"retired: {reason}")
        self.db.execute("UPDATE agents SET status='retired', retired_tick=?, retire_reason=? WHERE id=?",
                        (tick, reason, agent_id))
        self.db.event(tick, "retired", f"Retired ({reason}); ${returned:.2f} returned to pool.",
                      agent_id, "warn" if reason != "culled" else "info")

    def seed_population(self, tick: int) -> None:
        for _ in range(self.cfg.evolution.population_size):
            self.spawn(random_genome(self.rng), tick)

    # -- scoring -----------------------------------------------------------------------
    def fitness(self, agent: dict, tick: int, prices: dict[str, float]) -> float:
        """Return on capital since the start of this generation (or birth)."""
        start_tick = max(agent["born_tick"], int(self.db.get_meta("generation_start_tick", 0)))
        row = self.db.one("SELECT equity FROM equity_history WHERE agent_id=? AND tick>=? "
                          "ORDER BY tick LIMIT 1", (agent["id"], start_tick))
        start = row["equity"] if row else agent["allocated"]
        now = self.treasury.equity(agent["id"], prices)
        return (now - start) / max(agent["allocated"], 1.0)

    # -- generation step -----------------------------------------------------------------
    def run_generation(self, tick: int) -> dict:
        evo, lim = self.cfg.evolution, self.cfg.limits
        prices = self.broker.prices()
        agents = self.db.query("SELECT * FROM agents WHERE status != 'retired'")
        for a in agents:
            a["fitness"] = self.fitness(a, tick, prices)
            self.db.execute("UPDATE agents SET fitness=? WHERE id=?", (a["fitness"], a["id"]))
        ranked = sorted(agents, key=lambda a: a["fitness"], reverse=True)

        # 1. retire rule-breakers, frozen agents, and the bottom of the ranking
        retired: list[str] = []
        for a in ranked:
            if a["strikes"] >= lim.max_compliance_strikes:
                self.retire(a["id"], tick, "compliance strikes"); retired.append(a["id"])
            elif a["status"] == "frozen":
                self.retire(a["id"], tick, "drawdown limit"); retired.append(a["id"])
        survivors = [a for a in ranked if a["id"] not in retired]
        eligible = [a for a in survivors if tick - a["born_tick"] >= evo.min_ticks_before_cull]
        n_cull = int(round(len(survivors) * evo.cull_fraction))
        for a in sorted(eligible, key=lambda a: a["fitness"])[:n_cull]:
            if len(survivors) <= 2:
                break
            self.retire(a["id"], tick, "culled"); retired.append(a["id"])
            survivors = [s for s in survivors if s["id"] != a["id"]]

        n_elite = max(1, int(round(len(survivors) * evo.elite_fraction))) if survivors else 0
        elites = survivors[:n_elite]

        # 2. sweep profits above the per-agent cap back into the pool, so
        #    successful agents fund the next generation
        for a in survivors:
            fresh = self.db.one("SELECT cash FROM agents WHERE id=?", (a["id"],))
            excess = fresh["cash"] - lim.max_capital_per_agent
            if excess > 0:
                self.treasury.sweep_to_pool(a["id"], excess, tick)

        # 3. reproduce (population first, then rewards)
        self.db.set_meta("generation", int(self.db.get_meta("generation", 0)) + 1)
        self.db.set_meta("generation_start_tick", tick)
        target = min(evo.max_population, max(evo.population_size, len(survivors)))
        n_immigrants = max(0, int(round(evo.population_size * evo.immigrant_fraction)))
        born: list[str] = []
        while len(survivors) + len(born) < target:
            if elites and len(born) >= n_immigrants:
                child_id = self._breed(elites, tick)
            else:
                child_id = self.spawn(random_genome(self.rng), tick)
            if child_id is None:
                break  # pool exhausted
            born.append(child_id)

        # 4. reward profitable elites with more capital from what is left
        for a in elites:
            if a["fitness"] > 0:
                self.treasury.allocate(a["id"], lim.initial_capital_per_agent * 0.5, tick)

        summary = {
            "tick": tick,
            "generation": self.db.get_meta("generation"),
            "best": [(a["name"], round(a["fitness"], 4)) for a in elites],
            "retired": len(retired),
            "born": len(born),
            "profitable_agents": sum(1 for a in ranked if a["fitness"] > 0),
        }
        self.db.event(tick, "generation", json.dumps(summary), level="info")
        return summary

    def _breed(self, elites: list[dict], tick: int) -> str | None:
        evo = self.cfg.evolution
        weights = [max(a["fitness"], 0) + 0.01 for a in elites]
        parent = self.rng.choices(elites, weights=weights)[0]
        g = Genome.from_dict(json.loads(parent["genome"]))
        parents = [parent["id"]]
        if len(elites) > 1 and self.rng.random() < evo.crossover_probability:
            other = self.rng.choice([e for e in elites if e["id"] != parent["id"]])
            g = crossover(g, Genome.from_dict(json.loads(other["genome"])), self.rng)
            parents.append(other["id"])
        g = mutate(g, self.rng)
        if evo.llm_mutation:
            g.strategy = self._llm_strategy(parent, g, tick) or g.strategy
        return self.spawn(g, tick, parents, self._lessons(parent, tick))

    def _parent_summary(self, parent: dict) -> str:
        products = self.db.query(
            "SELECT title, channel, niche, price, units_sold, ROUND(revenue,2) AS revenue "
            "FROM products WHERE agent_id=? AND status != 'rejected' ORDER BY revenue DESC LIMIT 6",
            (parent["id"],))
        journal = self.db.query("SELECT entry FROM journal WHERE agent_id=? ORDER BY id DESC LIMIT 10",
                                (parent["id"],))
        return (f"Return on capital this generation: {parent['fitness']:.1%}\n"
                f"Products: {json.dumps(products)}\n"
                f"Journal: {json.dumps([j['entry'] for j in journal])}")

    def _llm_strategy(self, parent: dict, g: Genome, tick: int) -> str | None:
        try:
            text, _ = self.llm.text(
                system=MUTATION_SYSTEM,
                prompt=f"Parent strategy: {g.strategy}\n\n{self._parent_summary(parent)}",
                context={"agent_id": parent["id"], "tick": tick, "round": 900, "strategy": g.strategy})
            return text[:600] or None
        except BudgetExceeded:
            return None
        except Exception as e:  # noqa: BLE001
            self.db.event(tick, "llm_error", f"mutation: {e}", parent["id"], "warn")
            return None

    def _lessons(self, parent: dict, tick: int) -> list[str]:
        inherited = json.loads(parent["lessons"])
        try:
            text, _ = self.llm.text(system=LESSONS_SYSTEM, prompt=self._parent_summary(parent),
                                    context={"agent_id": parent["id"], "tick": tick, "round": 901,
                                             "strategy": ""})
            new = [l.strip("-• ").strip() for l in text.splitlines() if l.strip()][:4]
        except Exception:  # noqa: BLE001 - lessons are optional
            new = []
        return (inherited + new)[-10:]
