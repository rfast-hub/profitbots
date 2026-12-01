"""The treasury: the only code path that moves money.

Safety properties enforced here (not in prompts):
  * There is no withdraw/transfer-out method. Money can only move between the
    experiment pool and agent sub-accounts, or out to pay for an action that a
    tool performs (ads, inventory, trades) within hard limits.
  * Every spend is checked against: agent status, available cash, the single
    action cap and the per-tick spend cap.
  * Every movement is written to an append-only ledger.
"""

from __future__ import annotations

from .config import LimitsConfig
from .db import DB

POOL = "__pool__"

# Ledger kinds that count toward an agent's per-tick spend cap.
SPEND_KINDS = {"ad_spend", "unit_cost", "trade_buy", "creation_cost", "service_cost"}


class LimitError(Exception):
    """An action was blocked by a hard limit. The message is shown to the agent."""


class Treasury:
    def __init__(self, db: DB, limits: LimitsConfig):
        self.db = db
        self.limits = limits

    # -- pool ------------------------------------------------------------------
    def init_pool(self, amount: float, tick: int = 0) -> None:
        with self.db.transaction():
            if self.db.get_meta("pool_initialized"):
                return
            self.db.set_meta("pool_cash", round(amount, 6))
            self.db.set_meta("pool_initialized", True)
            self.db.set_meta("starting_capital", round(amount, 6))
            self._log(tick, None, "pool_init", amount, "experiment capital")

    @property
    def pool_cash(self) -> float:
        return float(self.db.get_meta("pool_cash", 0.0))

    def _set_pool(self, value: float) -> None:
        self.db.set_meta("pool_cash", round(value, 6))

    # -- agent capital ------------------------------------------------------------
    def allocate(self, agent_id: str, amount: float, tick: int) -> float:
        """Move capital from the pool to an agent, respecting the per-agent cap."""
        with self.db.transaction():
            agent = self._agent(agent_id)
            room = max(0.0, self.limits.max_capital_per_agent - agent["allocated"])
            amount = round(min(amount, room, self.pool_cash), 6)
            if amount <= 0:
                return 0.0
            self._set_pool(self.pool_cash - amount)
            self.db.execute(
                "UPDATE agents SET cash = cash + ?, allocated = allocated + ? WHERE id=?",
                (amount, amount, agent_id),
            )
            self._log(tick, agent_id, "allocation", amount, "capital from pool")
            return amount

    def reclaim_all(self, agent_id: str, tick: int, reason: str) -> float:
        """Return all of an agent's cash to the pool (positions must be closed first)."""
        with self.db.transaction():
            agent = self._agent(agent_id)
            cash = agent["cash"]
            self._set_pool(self.pool_cash + cash)
            self.db.execute("UPDATE agents SET cash = 0 WHERE id=?", (agent_id,))
            self._log(tick, agent_id, "return_to_pool", -cash, reason)
            return cash

    def sweep_to_pool(self, agent_id: str, amount: float, tick: int) -> None:
        """Move surplus profit from an agent to the pool (does not change its allocation)."""
        with self.db.transaction():
            agent = self._agent(agent_id)
            amount = round(min(amount, agent["cash"]), 6)
            if amount <= 0:
                return
            self.db.execute("UPDATE agents SET cash = cash - ? WHERE id=?", (amount, agent_id))
            self._set_pool(self.pool_cash + amount)
            self._log(tick, agent_id, "profit_sweep", -amount, "surplus above capital cap to pool")

    def credit_pool(self, amount: float, kind: str, tick: int, memo: str,
                    product_id: int | None = None) -> None:
        """Real income whose agent no longer exists goes straight to the pool."""
        if amount <= 0:
            return
        with self.db.transaction():
            self._set_pool(self.pool_cash + amount)
            self._log(tick, None, kind, amount, memo, True, product_id)

    # -- spending and income -------------------------------------------------------
    def spent_this_tick(self, agent_id: str, tick: int) -> float:
        placeholders = ",".join("?" * len(SPEND_KINDS))
        row = self.db.one(
            f"SELECT COALESCE(SUM(-amount), 0) AS s FROM ledger "
            f"WHERE agent_id=? AND tick=? AND kind IN ({placeholders})",
            (agent_id, tick, *SPEND_KINDS),
        )
        return float(row["s"])

    def check_spend(self, agent_id: str, amount: float, tick: int) -> None:
        if amount < 0:
            raise LimitError("Amount must be positive.")
        agent = self._agent(agent_id)
        if agent["status"] != "active":
            raise LimitError(f"Agent is {agent['status']}; spending is disabled.")
        if amount > self.limits.max_single_action_usd + 1e-9:
            raise LimitError(
                f"${amount:.2f} exceeds the single-action cap of "
                f"${self.limits.max_single_action_usd:.2f}.")
        spent = self.spent_this_tick(agent_id, tick)
        if spent + amount > self.limits.max_spend_per_agent_per_tick + 1e-9:
            raise LimitError(
                f"Per-tick spend cap reached: spent ${spent:.2f} of "
                f"${self.limits.max_spend_per_agent_per_tick:.2f} this tick.")
        if amount > agent["cash"] + 1e-9:
            raise LimitError(f"Insufficient cash: have ${agent['cash']:.2f}, need ${amount:.2f}.")

    def spend(self, agent_id: str, amount: float, kind: str, tick: int, memo: str = "",
              real: bool = False) -> None:
        with self.db.transaction():
            self.check_spend(agent_id, amount, tick)
            self.db.execute("UPDATE agents SET cash = cash - ? WHERE id=?", (amount, agent_id))
            self._log(tick, agent_id, kind, -amount, memo, real)

    def charge(self, agent_id: str, amount: float, kind: str, tick: int, memo: str = "",
               real: bool = False) -> None:
        """Unconditional deduction for costs the agent already incurred
        (platform fees, unit costs of sales, its own API usage)."""
        if amount <= 0:
            return
        with self.db.transaction():
            self.db.execute("UPDATE agents SET cash = cash - ? WHERE id=?", (amount, agent_id))
            self._log(tick, agent_id, kind, -amount, memo, real)

    def credit(self, agent_id: str, amount: float, kind: str, tick: int, memo: str = "",
               real: bool = False, product_id: int | None = None) -> None:
        if amount <= 0:
            return
        with self.db.transaction():
            self.db.execute("UPDATE agents SET cash = cash + ? WHERE id=?", (amount, agent_id))
            self._log(tick, agent_id, kind, amount, memo, real, product_id)

    # -- valuation -----------------------------------------------------------------
    def positions(self, agent_id: str) -> list[dict]:
        return self.db.query("SELECT * FROM positions WHERE agent_id=? AND qty > 0", (agent_id,))

    def equity(self, agent_id: str, prices: dict[str, float]) -> float:
        agent = self._agent(agent_id)
        value = agent["cash"]
        for p in self.positions(agent_id):
            value += p["qty"] * prices.get(p["symbol"], p["avg_price"])
        return value

    def total_equity(self, prices: dict[str, float]) -> float:
        total = self.pool_cash
        for a in self.db.query("SELECT id FROM agents WHERE status != 'retired'"):
            total += self.equity(a["id"], prices)
        return total

    # -- internals -------------------------------------------------------------------
    def _agent(self, agent_id: str) -> dict:
        agent = self.db.one("SELECT * FROM agents WHERE id=?", (agent_id,))
        if agent is None:
            raise LimitError(f"Unknown agent {agent_id}")
        return agent

    def _log(self, tick: int, agent_id: str | None, kind: str, amount: float, memo: str,
             real: bool = False, product_id: int | None = None) -> None:
        self.db.execute(
            "INSERT INTO ledger(tick, agent_id, kind, amount, is_real, product_id, memo) "
            "VALUES(?,?,?,?,?,?,?)",
            (tick, agent_id, kind, round(amount, 6), int(real), product_id, memo[:500]),
        )
