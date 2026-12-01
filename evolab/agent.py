"""Runs one agent's turn: a bounded tool-use loop against the Claude API.

Each turn starts from a fresh, compact context (state + journal + inherited
lessons) rather than an ever-growing transcript, which keeps cost per turn
flat over a months-long run.
"""

from __future__ import annotations

import json
import logging

from .db import DB
from .genome import Genome
from .llm import BaseLLM, BudgetExceeded
from .tools import TOOL_DEFS, Toolbox

log = logging.getLogger(__name__)

SYSTEM_TEMPLATE = """You are {name}, an autonomous AI entrepreneur in a university research \
experiment on evolving AI agents. You run a small business with real-world-style economics.

GOAL: grow your equity (cash + holdings) as much as possible. Every few weeks the agents are \
ranked by return on capital: the best are cloned (with mutations) and given more capital, the \
worst are retired. Your API usage is charged to your account, so think efficiently.

HOW YOU EARN: launch products (digital products, print-on-demand, dropshipping, honest affiliate \
content, productised services), price and advertise them, and/or trade the allowed symbols. Use \
web_search for real-world research on niches, trends, pricing and what customers want. Write real, \
high-quality product content: a reviewer scores it and quality drives sales. Be creative: unusual \
niches, bundles, seasonal timing, clever positioning. If you see a legal opportunity the tools do \
not support, pitch it with propose_channel.

RULES (enforced by code and by a compliance reviewer):
- Only legal, honest business. No fake or incentivised reviews, no trademark/copyright/celebrity \
use, no counterfeit goods, no deceptive or health/income claims, no regulated goods, no spam.
- Each rejected product is a strike; {max_strikes} strikes and you are removed.
- Hard limits: ${max_action:.0f} per action, ${max_tick:.0f} total spend per tick, positions \
capped at {pos_pct:.0%} of your capital. Blocked actions return BLOCKED.
- You cannot withdraw or transfer money. You cannot contact real people.

YOUR GENOME (your inherited strategy and temperament; act in character, but adapt to results):
{genome}

Each turn: review your status, decide, act with tools, then write_journal a short lesson or plan. \
Do not repeat failed actions. Finish the turn when you have nothing more worth doing."""


class AgentRunner:
    def __init__(self, cfg, db: DB, llm: BaseLLM, toolbox: Toolbox):
        self.cfg = cfg
        self.db = db
        self.llm = llm
        self.toolbox = toolbox

    def system_prompt(self, agent: dict) -> str:
        lim = self.cfg.limits
        return SYSTEM_TEMPLATE.format(
            name=agent["name"], max_strikes=lim.max_compliance_strikes,
            max_action=lim.max_single_action_usd, max_tick=lim.max_spend_per_agent_per_tick,
            pos_pct=self.cfg.trading.max_position_pct_of_capital,
            genome=Genome.from_dict(json.loads(agent["genome"])).describe(),
        )

    def turn_prompt(self, agent: dict, tick: int, state: dict) -> str:
        journal = self.db.query(
            "SELECT tick, entry FROM journal WHERE agent_id=? ORDER BY id DESC LIMIT 8", (agent["id"],))
        lessons = json.loads(agent["lessons"])
        parts = [f"Tick {tick}. Generation {self.db.get_meta('generation', 0)}."]
        if lessons:
            parts.append("Lessons inherited from your ancestors:\n" + "\n".join(f"- {l}" for l in lessons[-8:]))
        if journal:
            parts.append("Your recent journal:\n" + "\n".join(
                f"[t{j['tick']}] {j['entry']}" for j in reversed(journal)))
        parts.append("Current status:\n" + json.dumps(state, default=str))
        return "\n\n".join(parts)

    def run_turn(self, agent_id: str, tick: int) -> None:
        agent = self.db.one("SELECT * FROM agents WHERE id=?", (agent_id,))
        if agent is None or agent["status"] != "active":
            return
        state = self.toolbox.state(agent_id)
        genome = json.loads(agent["genome"])
        messages: list = [{"role": "user", "content": self.turn_prompt(agent, tick, state)}]
        system = self.system_prompt(agent)
        actions = 0

        for round_no in range(self.cfg.llm.max_tool_rounds_per_turn):
            ctx = {"agent_id": agent_id, "tick": tick, "round": round_no,
                   "genome": genome, "state": state}
            try:
                result = self.llm.agent_step(system=system, messages=messages, tools=TOOL_DEFS,
                                             context=ctx)
            except BudgetExceeded as e:
                self.db.event(tick, "budget", str(e), agent_id, "warn")
                break
            except Exception as e:  # noqa: BLE001 - one agent's failure must not stop the run
                log.exception("Agent %s LLM call failed", agent_id)
                self.db.event(tick, "llm_error", f"{type(e).__name__}: {e}", agent_id, "warn")
                break
            self.toolbox._charge_llm(agent_id, result.cost, tick)
            resp = result.response

            if resp.stop_reason == "refusal":
                self.db.event(tick, "refusal", "Model declined this turn.", agent_id, "warn")
                break
            if resp.stop_reason == "pause_turn":  # server tool (web search) paused; resume
                messages.append({"role": "assistant", "content": resp.content})
                continue
            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                break

            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in tool_uses:
                text, is_error = self.toolbox.run(agent_id, tick, block.name, block.input)
                actions += 1
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": text[:8000], "is_error": is_error})
            messages.append({"role": "user", "content": results})
            state = self.toolbox.state(agent_id)  # keep the mock's view fresh

        self.db.execute("UPDATE agents SET turns = turns + 1 WHERE id=?", (agent_id,))
        log.debug("Agent %s tick %s: %s actions", agent_id, tick, actions)
