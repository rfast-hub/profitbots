"""LLM access: the real Claude API or an offline mock, behind one interface.

Every real call is metered. Calls are refused before they are made once the
daily or total API budget is spent, so a months-long run cannot run up an
unbounded bill.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import random
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from .config import LLMConfig, LimitsConfig
from .db import DB

log = logging.getLogger(__name__)


class BudgetExceeded(Exception):
    pass


@dataclass
class CallResult:
    response: Any          # SDK message (or mock equivalent)
    cost: float


class Budget:
    """Tracks API spend in the DB so it survives restarts."""

    def __init__(self, db: DB, limits: LimitsConfig):
        self.db = db
        self.limits = limits
        self._lock = threading.Lock()

    def _today(self) -> str:
        return dt.date.today().isoformat()

    def spent_today(self) -> float:
        if self.db.get_meta("llm_day") != self._today():
            return 0.0
        return float(self.db.get_meta("llm_spent_day", 0.0))

    def spent_total(self) -> float:
        return float(self.db.get_meta("llm_spent_total", 0.0))

    def check(self) -> None:
        if self.spent_total() >= self.limits.total_llm_budget_usd:
            raise BudgetExceeded("Total API budget exhausted.")
        if self.spent_today() >= self.limits.daily_llm_budget_usd:
            raise BudgetExceeded("Daily API budget exhausted; resumes tomorrow.")

    def add(self, cost: float) -> None:
        with self._lock:
            today = self._today()
            day_total = self.spent_today() + cost
            self.db.set_meta("llm_day", today)
            self.db.set_meta("llm_spent_day", round(day_total, 6))
            self.db.set_meta("llm_spent_total", round(self.spent_total() + cost, 6))


class BaseLLM:
    def __init__(self, cfg: LLMConfig, budget: Budget):
        self.cfg = cfg
        self.budget = budget

    def agent_step(self, *, system: str, messages: list, tools: list,
                   context: dict) -> CallResult:
        raise NotImplementedError

    def judge(self, *, system: str, prompt: str, schema: dict, context: dict) -> tuple[dict, float]:
        raise NotImplementedError

    def text(self, *, system: str, prompt: str, context: dict) -> tuple[str, float]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Real Claude API
# ---------------------------------------------------------------------------

class AnthropicLLM(BaseLLM):
    def __init__(self, cfg: LLMConfig, budget: Budget):
        super().__init__(cfg, budget)
        import anthropic  # imported lazily so mock mode needs no key

        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=4, timeout=600.0)

    def _cost(self, usage: Any) -> float:
        c = self.cfg
        cost = (
            (getattr(usage, "input_tokens", 0) or 0) * c.price_input_per_mtok
            + (getattr(usage, "output_tokens", 0) or 0) * c.price_output_per_mtok
            + (getattr(usage, "cache_read_input_tokens", 0) or 0) * c.price_cache_read_per_mtok
            + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * c.price_cache_write_per_mtok
        ) / 1_000_000
        server = getattr(usage, "server_tool_use", None)
        searches = (getattr(server, "web_search_requests", 0) or 0) if server else 0
        return cost + searches * c.price_per_web_search

    def _call(self, *, model: str, system: str, messages: list, tools: list | None = None,
              output_format: dict | None = None) -> CallResult:
        self.budget.check()
        output_config: dict = {"effort": self.cfg.effort}
        if output_format:
            output_config["format"] = output_format
        kwargs: dict = dict(
            model=model,
            max_tokens=self.cfg.max_tokens,
            system=system,
            messages=messages,
            output_config=output_config,
            cache_control={"type": "ephemeral"},
        )
        if tools:
            kwargs["tools"] = tools
        if self.cfg.use_fallbacks:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        try:
            # Streaming avoids HTTP timeouts on long agent turns.
            with self.client.beta.messages.stream(**kwargs) as stream:
                response = stream.get_final_message()
        except self.anthropic.BadRequestError as e:
            log.error("Bad request to Claude API: %s", e.message)
            raise
        cost = self._cost(response.usage)
        self.budget.add(cost)
        return CallResult(response, cost)

    def agent_step(self, *, system, messages, tools, context) -> CallResult:
        all_tools = list(tools)
        if self.cfg.enable_web_search:
            all_tools.append({
                "type": "web_search_20260209",
                "name": "web_search",
                "max_uses": self.cfg.max_web_searches_per_turn,
            })
        return self._call(model=self.cfg.model, system=system, messages=messages, tools=all_tools)

    def judge(self, *, system, prompt, schema, context) -> tuple[dict, float]:
        result = self._call(
            model=self.cfg.judge_model, system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format={"type": "json_schema", "schema": schema},
        )
        resp = result.response
        if resp.stop_reason == "refusal":
            return {"refused": True}, result.cost
        text = next((b.text for b in resp.content if b.type == "text"), "{}")
        return json.loads(text), result.cost

    def text(self, *, system, prompt, context) -> tuple[str, float]:
        result = self._call(model=self.cfg.model, system=system,
                            messages=[{"role": "user", "content": prompt}])
        resp = result.response
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return text, result.cost


# ---------------------------------------------------------------------------
# Offline mock: scripted but genome-driven behaviour, so the whole pipeline
# (market, treasury, evolution, dashboard) can be tested for free.
# ---------------------------------------------------------------------------

MOCK_NICHES = [
    "sourdough baking", "budget travel", "ADHD productivity", "indoor plants", "home workouts",
    "wedding planning", "small business bookkeeping", "dog training", "watercolor art",
    "language learning", "retro gaming", "minimalist living", "nurse humor", "coding interviews",
    "camping gear", "pickleball", "teacher planners", "meal prep",
]


def _block(**kw) -> SimpleNamespace:
    return SimpleNamespace(**kw)


class MockLLM(BaseLLM):
    COST_PER_CALL = 0.0

    def __init__(self, cfg: LLMConfig, budget: Budget):
        super().__init__(cfg, budget)
        self._counter = 0
        self._lock = threading.Lock()

    def _id(self) -> str:
        with self._lock:
            self._counter += 1
            return f"toolu_mock_{self._counter}"

    def _rng(self, context: dict) -> random.Random:
        seed = f"{context.get('agent_id')}-{context.get('tick')}-{context.get('round')}"
        return random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16))

    def agent_step(self, *, system, messages, tools, context) -> CallResult:
        self.budget.check()
        rng = self._rng(context)
        if context.get("round", 0) > 0:
            resp = _block(stop_reason="end_turn", usage=None,
                          content=[_block(type="text", text="Done for this tick.")])
            return CallResult(resp, 0.0)

        g = context["genome"]
        state = context["state"]
        calls: list[tuple[str, dict]] = []
        products = state["products"]

        if g["archetype"] in ("trader", "hybrid") and state["prices"]:
            symbol = rng.choice(list(state["prices"]))
            held = {p["symbol"]: p for p in state["positions"]}
            if symbol in held and rng.random() < 0.5:
                calls.append(("sell_asset", {"symbol": symbol, "fraction": 1.0}))
            elif state["cash"] > 10:
                usd = round(min(state["cash"] * (0.1 + 0.3 * g["risk"]), 40), 2)
                calls.append(("buy_asset", {"symbol": symbol, "usd": usd}))

        if g["archetype"] != "trader":
            channel = g["archetype"] if g["archetype"] != "hybrid" else rng.choice(
                ["digital_product", "print_on_demand", "content_affiliate"])
            active = [p for p in products if p["status"] == "active"]
            if not active or (rng.random() < g["exploration"] * 0.4 and len(products) < 8):
                niche = rng.choice(MOCK_NICHES)
                base = {"budget": 9, "mid": 19, "premium": 39}[g["price_positioning"]]
                calls.append(("create_product", {
                    "channel": channel,
                    "niche": niche,
                    "title": f"The {niche.title()} {rng.choice(['Kit', 'Planner', 'Guide', 'Bundle', 'Tee'])}",
                    "description": f"A practical {channel.replace('_', ' ')} for {niche} fans.",
                    "price": round(base * rng.uniform(0.7, 1.4), 2),
                    "content": f"Outline for a {niche} product.\n1. Intro\n2. Core\n3. Extras",
                }))
            elif active:
                best = max(active, key=lambda p: p["revenue"])
                worst = min(active, key=lambda p: p["revenue"])
                if worst["id"] != best["id"] and worst["units_sold"] == 0 and rng.random() < 0.5:
                    calls.append(("update_product", {"product_id": worst["id"], "status": "paused"}))
                selling = best["units_sold"] >= 3
                calls.append(("update_product", {
                    "product_id": best["id"],
                    # advertise only what already sells; cut ads otherwise
                    "ad_budget_per_tick": round(8 * g["marketing_intensity"], 2) if selling else 0.0,
                    "price": round(best["price"] * rng.uniform(0.9, 1.1), 2),
                }))

        if rng.random() < 0.05:
            calls.append(("propose_channel", {
                "title": "Newsletter sponsorships",
                "pitch": "Grow a niche newsletter and sell sponsor slots.",
                "needed_tools": "email platform API, sponsor marketplace",
                "est_monthly_profit": 150,
            }))
        calls.append(("write_journal", {"entry": f"Tick {context['tick']}: executed {len(calls)} actions."}))

        content = [_block(type="tool_use", id=self._id(), name=n, input=i) for n, i in calls]
        return CallResult(_block(stop_reason="tool_use", usage=None, content=content), 0.0)

    def judge(self, *, system, prompt, schema, context) -> tuple[dict, float]:
        rng = self._rng(context)
        price = float(context.get("price", 20))
        return {
            "compliant": not context.get("flagged", False),
            "compliance_reason": "ok",
            "quality": round(rng.uniform(0.3, 0.95), 3),
            "appeal": round(rng.uniform(0.2, 0.95), 3),
            "fair_price": round(price * rng.uniform(0.6, 1.4), 2),
            "notes": "mock judge",
        }, 0.0

    def text(self, *, system, prompt, context) -> tuple[str, float]:
        rng = self._rng(context)
        base = context.get("strategy", "")
        twist = rng.choice([
            "Focus on a narrower audience.", "Raise prices and add a premium tier.",
            "Bundle products together.", "Test cheaper ads in a new niche.",
        ])
        return f"{base} {twist}".strip(), 0.0


def make_llm(cfg: LLMConfig, budget: Budget) -> BaseLLM:
    if cfg.provider == "anthropic":
        return AnthropicLLM(cfg, budget)
    return MockLLM(cfg, budget)
