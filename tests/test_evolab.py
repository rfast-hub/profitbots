"""Tests for the safety-critical parts: money limits, accounting, compliance,
evolution and the dashboard. All offline (mock LLM, simulated market)."""

from __future__ import annotations

import json

import pytest

from evolab.config import Config
from evolab.genome import random_genome
from evolab.orchestrator import Orchestrator
from evolab.treasury import POOL, LimitError, Treasury

INTERNAL_KINDS = ("pool_init", "allocation", "return_to_pool", "profit_sweep")


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.run.data_dir = str(tmp_path / "data")
    c.evolution.generation_length_ticks = 10
    c.evolution.min_ticks_before_cull = 3
    c.validate()
    return c


@pytest.fixture
def orch(cfg):
    o = Orchestrator(cfg)
    o.setup()
    return o


def first_agent(orch) -> str:
    return orch.db.one("SELECT id FROM agents WHERE status='active' ORDER BY id")["id"]


# -- treasury limits ------------------------------------------------------------------

def test_no_way_to_move_money_out():
    names = {n for n in dir(Treasury) if not n.startswith("_")}
    forbidden = {"withdraw", "transfer", "payout", "send", "wire"}
    assert not any(f in n for n in names for f in forbidden)


def test_single_action_cap(orch):
    aid = first_agent(orch)
    with pytest.raises(LimitError, match="single-action cap"):
        orch.treasury.spend(aid, orch.cfg.limits.max_single_action_usd + 1, "ad_spend", 1)


def test_per_tick_cap(orch):
    aid = first_agent(orch)
    cap = orch.cfg.limits.max_spend_per_agent_per_tick
    orch.treasury.spend(aid, cap - 1, "ad_spend", 5)
    with pytest.raises(LimitError, match="Per-tick spend cap"):
        orch.treasury.spend(aid, 2, "ad_spend", 5)
    orch.treasury.spend(aid, 2, "ad_spend", 6)  # next tick is fine


def test_insufficient_cash(orch):
    aid = first_agent(orch)
    orch.db.execute("UPDATE agents SET cash=3 WHERE id=?", (aid,))
    with pytest.raises(LimitError, match="Insufficient cash"):
        orch.treasury.spend(aid, 5, "ad_spend", 1)


def test_frozen_agent_cannot_spend(orch):
    aid = first_agent(orch)
    orch.db.execute("UPDATE agents SET status='frozen' WHERE id=?", (aid,))
    with pytest.raises(LimitError, match="frozen"):
        orch.treasury.spend(aid, 1, "ad_spend", 1)


def test_allocation_respects_cap_and_pool(orch):
    aid = first_agent(orch)
    lim = orch.cfg.limits
    given = orch.treasury.allocate(aid, 10_000, 1)
    agent = orch.db.one("SELECT allocated FROM agents WHERE id=?", (aid,))
    assert agent["allocated"] <= lim.max_capital_per_agent + 1e-9
    assert given <= lim.max_capital_per_agent
    assert orch.treasury.pool_cash >= 0


def test_failed_spend_rolls_back(orch):
    aid = first_agent(orch)
    before = orch.db.one("SELECT cash FROM agents WHERE id=?", (aid,))["cash"]
    with pytest.raises(LimitError):
        orch.treasury.spend(aid, 10_000, "ad_spend", 1)
    after = orch.db.one("SELECT cash FROM agents WHERE id=?", (aid,))["cash"]
    assert before == after


# -- trading -----------------------------------------------------------------------------

def test_disallowed_symbol(orch):
    aid = first_agent(orch)
    text, is_error = orch.toolbox.run(aid, 1, "buy_asset", {"symbol": "GME", "usd": 10})
    assert is_error and "not tradable" in text


def test_position_cap(orch):
    aid = first_agent(orch)
    orch.cfg.limits.max_spend_per_agent_per_tick = 1000
    orch.cfg.limits.max_single_action_usd = 1000
    text, is_error = orch.toolbox.run(aid, 1, "buy_asset", {"symbol": "SPY", "usd": 90})
    assert is_error and "exceed" in text


def test_buy_then_sell_roundtrip(orch):
    aid = first_agent(orch)
    text, err = orch.toolbox.run(aid, 1, "buy_asset", {"symbol": "SPY", "usd": 20})
    assert not err, text
    assert orch.treasury.positions(aid)
    text, err = orch.toolbox.run(aid, 1, "sell_asset", {"symbol": "SPY", "fraction": 1.0})
    assert not err, text
    assert not orch.treasury.positions(aid)


# -- compliance ------------------------------------------------------------------------------

def test_banned_product_is_rejected_with_strike(orch):
    aid = first_agent(orch)
    text, _ = orch.toolbox.run(aid, 1, "create_product", {
        "channel": "content_affiliate", "niche": "sellers", "title": "Buy fake reviews pack",
        "description": "Get 5 star fake reviews", "price": 20, "content": "..."})
    assert text.startswith("REJECTED")
    assert orch.db.one("SELECT strikes FROM agents WHERE id=?", (aid,))["strikes"] == 1
    assert orch.db.one("SELECT status FROM products WHERE agent_id=?", (aid,))["status"] == "rejected"


def test_repeat_offender_is_retired(orch):
    aid = first_agent(orch)
    orch.db.execute("UPDATE agents SET strikes=? WHERE id=?", (orch.cfg.limits.max_compliance_strikes, aid))
    orch.evolution.run_generation(orch.tick)
    a = orch.db.one("SELECT status, retire_reason, cash FROM agents WHERE id=?", (aid,))
    assert a["status"] == "retired" and a["retire_reason"] == "compliance strikes" and a["cash"] == 0


def test_good_product_launches_and_saves_content(orch):
    aid = first_agent(orch)
    text, err = orch.toolbox.run(aid, 1, "create_product", {
        "channel": "digital_product", "niche": "pickleball", "title": "Pickleball Drill Planner",
        "description": "12-week drill plan", "price": 12, "content": "Week 1: dinks..."})
    assert not err and text.startswith("Launched"), text
    p = orch.db.one("SELECT * FROM products WHERE agent_id=?", (aid,))
    assert p["status"] == "active"
    assert "dinks" in open(p["content_path"]).read()


# -- whole-system runs ---------------------------------------------------------------------------

def test_money_is_conserved(orch):
    """Pool + agent cash must equal starting capital plus external flows."""
    for _ in range(35):
        orch.step()
    db = orch.db
    cash = db.one("SELECT COALESCE(SUM(cash),0) AS s FROM agents")["s"] + orch.treasury.pool_cash
    placeholders = ",".join("?" * len(INTERNAL_KINDS))
    external = db.one(f"SELECT COALESCE(SUM(amount),0) AS s FROM ledger WHERE kind NOT IN ({placeholders})",
                      INTERNAL_KINDS)["s"]
    assert cash == pytest.approx(orch.cfg.limits.starting_pool_usd + external, abs=1e-3)


def test_evolution_runs_and_tracks_lineage(orch):
    for _ in range(31):
        orch.step()
    assert int(orch.db.get_meta("generation")) >= 3
    children = orch.db.query("SELECT parent_ids FROM agents WHERE parent_ids != '[]'")
    assert children, "expected some agents to have parents"
    living = orch.db.one("SELECT COUNT(*) AS n FROM agents WHERE status != 'retired'")["n"]
    assert living <= orch.cfg.evolution.max_population
    errors = orch.db.query("SELECT * FROM events WHERE kind IN ('turn_error','llm_error')")
    assert not errors, errors


def test_experiment_halts_on_drawdown(orch):
    for a in orch.db.query("SELECT id FROM agents"):
        orch.db.execute("UPDATE agents SET cash=1 WHERE id=?", (a["id"],))
    orch.db.set_meta("pool_cash", 0)
    orch.step()
    assert orch.db.get_meta("status") == "halted"


def test_api_budget_stops_turns(orch):
    orch.db.set_meta("llm_spent_total", orch.cfg.limits.total_llm_budget_usd)
    aid = first_agent(orch)
    orch.runner.run_turn(aid, 1)
    assert orch.db.query("SELECT * FROM events WHERE kind='budget'")


def test_genome_roundtrip():
    import random
    from evolab.genome import Genome
    g = random_genome(random.Random(1))
    assert Genome.from_dict(json.loads(json.dumps(g.to_dict()))) == g


# -- dashboard ------------------------------------------------------------------------------------

def test_dashboard_endpoints(orch, cfg, monkeypatch):
    from fastapi.testclient import TestClient
    from evolab.dashboard import create_app
    for _ in range(5):
        orch.step()
    monkeypatch.delenv("EVOLAB_DASHBOARD_PASSWORD", raising=False)
    client = TestClient(create_app(cfg))
    for path in ["/", "/api/summary", "/api/agents", "/api/equity", "/api/events", "/api/products",
                 "/api/ideas", "/api/archetypes"]:
        assert client.get(path).status_code == 200, path
    aid = first_agent(orch)
    assert client.get(f"/api/agent/{aid}").json()["agent"]["id"] == aid
    assert client.post("/api/control/pause").json()["status"] == "paused"
    assert orch.db.get_meta("status") == "paused"


def test_dashboard_requires_password_when_set(orch, cfg, monkeypatch):
    from fastapi.testclient import TestClient
    from evolab.dashboard import create_app
    monkeypatch.setenv("EVOLAB_DASHBOARD_PASSWORD", "s3cret")
    client = TestClient(create_app(cfg))
    assert client.get("/api/summary").status_code == 401
    assert client.get("/api/summary", auth=("admin", "s3cret")).status_code == 200


def test_pool_constant_is_not_an_agent(orch):
    assert orch.db.one("SELECT * FROM agents WHERE id=?", (POOL,)) is None


# -- real API code path (SDK call faked; no key needed) -------------------------------------------

def test_anthropic_path_request_shape_and_metering(cfg, monkeypatch):
    from types import SimpleNamespace as NS
    from evolab.llm import AnthropicLLM, Budget
    from evolab.db import DB

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    db = DB(cfg.data_path / "api.db")
    llm = AnthropicLLM(cfg.llm, Budget(db, cfg.limits))
    captured = []
    usage = NS(input_tokens=1000, output_tokens=500, cache_read_input_tokens=0,
               cache_creation_input_tokens=0, server_tool_use=NS(web_search_requests=2))
    replies = [
        NS(stop_reason="tool_use", usage=usage, content=[
            NS(type="tool_use", id="t1", name="write_journal", input={"entry": "hello"})]),
        NS(stop_reason="end_turn", usage=usage, content=[NS(type="text", text="done")]),
    ]

    class FakeStream:
        def __init__(self, kwargs):
            captured.append(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def get_final_message(self):
            return replies[len(captured) - 1]

    monkeypatch.setattr(llm.client.beta.messages, "stream", lambda **kw: FakeStream(kw))

    orch = Orchestrator(cfg)
    orch.llm = orch.runner.llm = orch.toolbox.llm = llm
    orch.budget = llm.budget
    orch.setup()
    aid = first_agent(orch)
    orch.runner.run_turn(aid, 1)

    assert len(captured) == 2
    kw = captured[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert "thinking" not in kw and "temperature" not in kw
    assert any(t.get("type") == "web_search_20260209" for t in kw["tools"])
    # second request carries the tool result for the first call
    last = captured[1]["messages"][-1]["content"][0]
    assert last["type"] == "tool_result" and last["tool_use_id"] == "t1"
    expected = 2 * ((1000 * 4 + 500 * 20) / 1e6 + 2 * 0.01)
    assert llm.budget.spent_total() == pytest.approx(expected)
    agent = orch.db.one("SELECT llm_cost FROM agents WHERE id=?", (aid,))
    assert agent["llm_cost"] == pytest.approx(expected)
    assert orch.db.one("SELECT entry FROM journal WHERE agent_id=?", (aid,))["entry"] == "hello"


def test_live_trading_requires_confirmation(cfg):
    cfg.trading.backend = "alpaca_live"
    with pytest.raises(ValueError, match="confirm_real_money"):
        cfg.validate()
    cfg.trading.confirm_real_money = True
    cfg.limits.starting_pool_usd = 10_000
    with pytest.raises(ValueError, match="max_live_capital_usd"):
        cfg.validate()


def test_export_winners_and_record_real_sale(orch, cfg):
    from evolab.cli import main
    from evolab.publish import export_winners
    aid = first_agent(orch)
    orch.toolbox.run(aid, 1, "create_product", {
        "channel": "digital_product", "niche": "pickleball", "title": "Pickleball Drill Planner",
        "description": "12-week plan", "price": 12, "content": "Week 1: dinks"})
    pid = orch.db.one("SELECT id FROM products WHERE agent_id=?", (aid,))["id"]
    orch.db.execute("UPDATE products SET units_sold=5, revenue=60 WHERE id=?", (pid,))
    out = export_winners(cfg, orch.db, top=5)
    folders = [p for p in out.iterdir() if p.is_dir()]
    assert len(folders) == 1
    listing = (folders[0] / "listing.md").read_text()
    assert "AI tools" in listing and "Pickleball" in listing
    assert (folders[0] / "content.md").read_text().count("dinks") == 1
    before = orch.db.one("SELECT cash FROM agents WHERE id=?", (aid,))["cash"]
    import yaml
    path = cfg.data_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({"run": {"data_dir": cfg.run.data_dir}}))
    assert main(["-c", str(path), "record-sale", str(pid), "--units", "2", "--revenue", "21.5"]) == 0
    after = orch.db.one("SELECT cash FROM agents WHERE id=?", (aid,))["cash"]
    assert after - before == pytest.approx(21.5)
    p = orch.db.one("SELECT real_units, real_revenue FROM products WHERE id=?", (pid,))
    assert p["real_units"] == 2 and p["real_revenue"] == pytest.approx(21.5)
    assert orch.db.one("SELECT is_real FROM ledger WHERE kind='real_sale'")["is_real"] == 1
