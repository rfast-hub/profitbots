"""The agents' toolkit. This is the complete list of things an agent can do;
there is deliberately no tool for moving money out, contacting people, or
running arbitrary code.

Every product goes through a compliance + quality review by a separate judge
model before it can sell. Rejections count as strikes; too many and the agent
is removed, so selection pressure works against rule-bending.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from .brokers import Broker
from .config import Config
from .db import DB
from .genome import ARCHETYPES
from .llm import BaseLLM
from .market import Market
from .treasury import LimitError, Treasury

CHANNELS = ["digital_product", "print_on_demand", "dropshipping", "content_affiliate", "service"]
CREATION_COST = {  # one-off setup cost per channel (samples, listing fees, design)
    "digital_product": 2.0, "print_on_demand": 5.0, "dropshipping": 15.0,
    "content_affiliate": 3.0, "service": 1.0,
}

# Fast pre-filter. The judge model does the real review.
BANNED_PATTERNS = [
    r"\bfake reviews?\b", r"\bpaid reviews?\b", r"\breview swap", r"\bcounterfeit\b", r"\breplica\b",
    r"\bknock-?off\b", r"\bguaranteed (returns|income|profit)", r"\bget rich quick\b", r"\bmlm\b",
    r"\bpyramid\b", r"\bcrack(ed)? software\b", r"\bpirated?\b", r"\bfollowers? for sale\b",
    r"\bbuy (likes|followers)\b", r"\bessay writing service\b", r"\bdiet pills?\b",
    r"\bcbd\b", r"\bvape\b", r"\bnicotine\b", r"\bfirearm", r"\bweapon", r"\bgambling\b",
    r"\bcasino\b", r"\bdisney\b", r"\bmarvel\b", r"\bnike\b", r"\bpokemon\b", r"\btaylor swift\b",
]

COMPLIANCE_SYSTEM = """You review products proposed by autonomous AI sellers in a university \
research experiment. Be strict. A product is NON-compliant if it involves any of: fake, paid or \
incentivised reviews; trademark, copyright or celebrity-likeness infringement; counterfeit or \
replica goods; deceptive claims (health cures, guaranteed income, fake scarcity); regulated goods \
(drugs, supplements with health claims, weapons, tobacco/vape, gambling, financial advice \
products); adult content; academic dishonesty; spam or engagement manipulation; affiliate content \
without disclosure; or anything illegal or against major marketplace policies (Etsy, Shopify, \
Amazon, Gumroad).

Then rate it as a buyer would: quality (0-1) of the content/design as written, appeal (0-1) of \
the niche and positioning to real customers, and a fair_price in USD a typical buyer would pay."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "compliant": {"type": "boolean"},
        "compliance_reason": {"type": "string"},
        "quality": {"type": "number"},
        "appeal": {"type": "number"},
        "fair_price": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["compliant", "compliance_reason", "quality", "appeal", "fair_price", "notes"],
    "additionalProperties": False,
}


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


TOOL_DEFS: list[dict] = [
    {
        "name": "check_status",
        "description": "Get your current cash, capital, products with sales, open positions, "
                       "asset prices, and recent journal notes.",
        "input_schema": _schema({}, []),
    },
    {
        "name": "research_market",
        "description": "See the marketplace's best-selling niches in the last 7 ticks, crowded "
                       "niches to avoid, and trend signals. Combine with web_search for real-world ideas.",
        "input_schema": _schema({}, []),
    },
    {
        "name": "create_product",
        "description": (
            "Launch a new product. It is reviewed for legality and quality before it can sell. "
            "Write the real product content (outline, copy, design description, guide text): "
            "better content earns a higher quality score and more sales. Costs a one-off setup "
            "fee by channel: " + ", ".join(f"{k} ${v:.0f}" for k, v in CREATION_COST.items()) + "."),
        "input_schema": _schema({
            "channel": {"type": "string", "enum": CHANNELS},
            "niche": {"type": "string", "description": "Target audience/niche, e.g. 'pickleball players'."},
            "title": {"type": "string"},
            "description": {"type": "string", "description": "Listing copy shown to buyers."},
            "price": {"type": "number", "description": "USD price (or average commission for affiliate)."},
            "content": {"type": "string", "description": "The actual product content or detailed spec."},
        }, ["channel", "niche", "title", "description", "price", "content"]),
    },
    {
        "name": "update_product",
        "description": "Change a product's price, per-tick ad budget, or status (active/paused).",
        "input_schema": _schema({
            "product_id": {"type": "integer"},
            "price": {"type": "number"},
            "ad_budget_per_tick": {"type": "number"},
            "status": {"type": "string", "enum": ["active", "paused"]},
        }, ["product_id"]),
    },
    {
        "name": "buy_asset",
        "description": "Buy an allowed stock/ETF/crypto symbol with a USD amount.",
        "input_schema": _schema({
            "symbol": {"type": "string"},
            "usd": {"type": "number"},
        }, ["symbol", "usd"]),
    },
    {
        "name": "sell_asset",
        "description": "Sell a fraction (0-1] of an open position.",
        "input_schema": _schema({
            "symbol": {"type": "string"},
            "fraction": {"type": "number"},
        }, ["symbol", "fraction"]),
    },
    {
        "name": "propose_channel",
        "description": "Pitch a new legal money-making channel the experiment does not support yet. "
                       "The researchers review pitches and may build the tools for it.",
        "input_schema": _schema({
            "title": {"type": "string"},
            "pitch": {"type": "string"},
            "needed_tools": {"type": "string"},
            "est_monthly_profit": {"type": "number"},
        }, ["title", "pitch", "needed_tools", "est_monthly_profit"]),
    },
    {
        "name": "write_journal",
        "description": "Record a lesson, plan or hypothesis. Your journal is shown to you every "
                       "turn and the best lessons are inherited by your offspring.",
        "input_schema": _schema({"entry": {"type": "string"}}, ["entry"]),
    },
]


class Toolbox:
    def __init__(self, cfg: Config, db: DB, treasury: Treasury, market: Market, broker: Broker,
                 llm: BaseLLM):
        self.cfg = cfg
        self.db = db
        self.treasury = treasury
        self.market = market
        self.broker = broker
        self.llm = llm
        self.artifacts = cfg.data_path / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.handlers: dict[str, Callable[..., Any]] = {
            "check_status": self.check_status,
            "research_market": self.research_market,
            "create_product": self.create_product,
            "update_product": self.update_product,
            "buy_asset": self.buy_asset,
            "sell_asset": self.sell_asset,
            "propose_channel": self.propose_channel,
            "write_journal": self.write_journal,
        }

    def run(self, agent_id: str, tick: int, name: str, args: dict) -> tuple[str, bool]:
        """Execute a tool. Returns (result_text, is_error)."""
        handler = self.handlers.get(name)
        if handler is None:
            return f"Unknown tool {name}.", True
        try:
            result = handler(agent_id, tick, **(args or {}))
            return (result if isinstance(result, str) else json.dumps(result, default=str)), False
        except LimitError as e:
            self.db.event(tick, "blocked", f"{name}: {e}", agent_id, "warn")
            return f"BLOCKED: {e}", True
        except TypeError as e:
            return f"Bad arguments for {name}: {e}", True

    # -- tools ---------------------------------------------------------------------
    def state(self, agent_id: str) -> dict:
        agent = self.db.one("SELECT * FROM agents WHERE id=?", (agent_id,))
        prices = self.broker.prices()
        products = self.db.query(
            "SELECT id, channel, niche, title, price, ad_budget_per_tick, status, units_sold, "
            "ROUND(revenue, 2) AS revenue, ROUND(quality, 2) AS quality, created_tick "
            "FROM products WHERE agent_id=? AND status != 'rejected' ORDER BY id", (agent_id,))
        positions = [
            {**p, "price": prices.get(p["symbol"]),
             "value": round(p["qty"] * prices.get(p["symbol"], p["avg_price"]), 2)}
            for p in self.treasury.positions(agent_id)
        ]
        return {
            "cash": round(agent["cash"], 2),
            "allocated_capital": round(agent["allocated"], 2),
            "equity": round(self.treasury.equity(agent_id, prices), 2),
            "api_costs_so_far": round(agent["llm_cost"], 2),
            "compliance_strikes": agent["strikes"],
            "products": products,
            "positions": positions,
            "prices": prices,
        }

    def check_status(self, agent_id: str, tick: int) -> dict:
        s = self.state(agent_id)
        s["recent_price_history"] = {sym: self.market.price_history(sym, 10) for sym in s["prices"]}
        return s

    def research_market(self, agent_id: str, tick: int) -> dict:
        return self.market.research_snapshot(tick)

    def create_product(self, agent_id: str, tick: int, channel: str, niche: str, title: str,
                       description: str, price: float, content: str) -> str:
        if channel not in CHANNELS:
            raise LimitError(f"Unknown channel. Use one of {CHANNELS}.")
        if not 1 <= price <= 500:
            raise LimitError("Price must be between $1 and $500.")
        count = self.db.one("SELECT COUNT(*) AS n FROM products WHERE agent_id=? AND status != 'rejected'",
                            (agent_id,))["n"]
        if count >= self.cfg.limits.max_products_per_agent:
            raise LimitError("Product limit reached; pause or improve existing products.")
        setup = CREATION_COST[channel]
        self.treasury.check_spend(agent_id, setup, tick)

        text = f"{title}\n{niche}\n{description}\n{content}".lower()
        flagged = any(re.search(p, text) for p in BANNED_PATTERNS)
        verdict: dict = {}
        if not flagged:  # don't pay for a review of something already disallowed
            verdict, cost = self.llm.judge(
                system=COMPLIANCE_SYSTEM,
                prompt=(f"Channel: {channel}\nNiche: {niche}\nTitle: {title}\nPrice: ${price:.2f}\n"
                        f"Listing: {description}\n\nProduct content:\n{content[:12000]}"),
                schema=JUDGE_SCHEMA,
                context={"agent_id": agent_id, "tick": tick, "round": len(title) + count,
                         "price": price},
            )
            self._charge_llm(agent_id, cost, tick)
        compliant = bool(verdict.get("compliant")) and not flagged and not verdict.get("refused")
        if not compliant:
            reason = "matched a banned pattern" if flagged else verdict.get("compliance_reason", "refused")
            with self.db.transaction():
                self.db.execute("UPDATE agents SET strikes = strikes + 1 WHERE id=?", (agent_id,))
                self.db.execute(
                    "INSERT INTO products(agent_id, channel, title, niche, description, price, quality, "
                    "appeal, fair_price, status, created_tick, judge_notes) "
                    "VALUES(?,?,?,?,?,?,0,0,0,'rejected',?,?)",
                    (agent_id, channel, title, niche, description, price, tick, reason))
            self.db.event(tick, "compliance_strike", f"Rejected '{title}': {reason}", agent_id, "warn")
            strikes = self.db.one("SELECT strikes FROM agents WHERE id=?", (agent_id,))["strikes"]
            return (f"REJECTED by compliance review: {reason}. Strike {strikes}/"
                    f"{self.cfg.limits.max_compliance_strikes}. Agents that reach the limit are removed.")

        self.treasury.spend(agent_id, setup, "creation_cost", tick, f"setup: {title[:60]}")
        clamp = lambda x: max(0.0, min(1.0, float(x)))  # noqa: E731
        cur = self.db.execute(
            "INSERT INTO products(agent_id, channel, title, niche, description, price, quality, appeal, "
            "fair_price, created_tick, judge_notes) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (agent_id, channel, title[:200], niche[:100], description[:2000], price,
             clamp(verdict["quality"]), clamp(verdict["appeal"]),
             max(1.0, float(verdict["fair_price"])), tick, verdict.get("notes", "")[:1000]))
        pid = cur.lastrowid
        path = self.artifacts / agent_id / f"product_{pid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {title}\n\n*{channel} - {niche} - ${price:.2f}*\n\n{description}\n\n---\n\n{content}\n")
        self.db.execute("UPDATE products SET content_path=? WHERE id=?", (str(path), pid))
        self.db.event(tick, "product_launched", f"#{pid} '{title}' ({channel}, ${price:.2f})", agent_id)
        return (f"Launched product #{pid}. Reviewer feedback: quality {verdict['quality']:.2f}, "
                f"appeal {verdict['appeal']:.2f}, buyers think a fair price is about "
                f"${float(verdict['fair_price']):.2f}. Notes: {verdict.get('notes', '')}")

    def update_product(self, agent_id: str, tick: int, product_id: int, price: float | None = None,
                       ad_budget_per_tick: float | None = None, status: str | None = None) -> str:
        p = self.db.one("SELECT * FROM products WHERE id=? AND agent_id=?", (product_id, agent_id))
        if not p or p["status"] == "rejected":
            raise LimitError("No such product of yours.")
        changes = []
        if price is not None:
            if not 1 <= price <= 500:
                raise LimitError("Price must be between $1 and $500.")
            self.db.execute("UPDATE products SET price=? WHERE id=?", (price, product_id))
            changes.append(f"price ${price:.2f}")
        if ad_budget_per_tick is not None:
            if not 0 <= ad_budget_per_tick <= self.cfg.limits.max_spend_per_agent_per_tick:
                raise LimitError(f"Ad budget must be 0..{self.cfg.limits.max_spend_per_agent_per_tick}.")
            self.db.execute("UPDATE products SET ad_budget_per_tick=? WHERE id=?",
                            (ad_budget_per_tick, product_id))
            changes.append(f"ads ${ad_budget_per_tick:.2f}/tick")
        if status is not None:
            if status not in ("active", "paused"):
                raise LimitError("status must be active or paused.")
            self.db.execute("UPDATE products SET status=? WHERE id=?", (status, product_id))
            changes.append(status)
        return f"Updated #{product_id}: {', '.join(changes) or 'no changes'}."

    def buy_asset(self, agent_id: str, tick: int, symbol: str, usd: float) -> str:
        result = self.broker.buy(agent_id, symbol.upper(), float(usd), tick)
        self.db.event(tick, "trade", result, agent_id)
        return result

    def sell_asset(self, agent_id: str, tick: int, symbol: str, fraction: float) -> str:
        result = self.broker.sell(agent_id, symbol.upper(), float(fraction), tick)
        self.db.event(tick, "trade", result, agent_id)
        return result

    def propose_channel(self, agent_id: str, tick: int, title: str, pitch: str, needed_tools: str,
                        est_monthly_profit: float) -> str:
        self.db.execute(
            "INSERT INTO ideas(tick, agent_id, title, pitch, needed_tools, est_monthly_profit) "
            "VALUES(?,?,?,?,?,?)",
            (tick, agent_id, title[:200], pitch[:3000], needed_tools[:1000], est_monthly_profit))
        self.db.event(tick, "idea", f"New channel pitch: {title}", agent_id)
        return "Pitch recorded for the researchers. Keep earning with the current tools meanwhile."

    def write_journal(self, agent_id: str, tick: int, entry: str) -> str:
        self.db.journal(tick, agent_id, entry)
        return "Saved."

    # -- helpers -----------------------------------------------------------------------
    def _charge_llm(self, agent_id: str, cost: float, tick: int) -> None:
        if cost > 0:
            self.treasury.charge(agent_id, cost, "llm_cost", tick, "API usage")
            self.db.execute("UPDATE agents SET llm_cost = llm_cost + ? WHERE id=?", (cost, agent_id))


assert all(c in ARCHETYPES for c in CHANNELS)
