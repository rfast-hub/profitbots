"""Web dashboard for checking on the experiment from anywhere.

Run with `evolab dashboard`. Set EVOLAB_DASHBOARD_PASSWORD to require a login
(strongly recommended on a public server).
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from types import SimpleNamespace

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from .config import Config
from .db import DB
from .market import Market
from .report import summary
from .treasury import Treasury

STATIC = Path(__file__).parent / "static"


def create_app(cfg: Config) -> FastAPI:
    db = DB(cfg.data_path / "evolab.db")
    treasury = Treasury(db, cfg.limits)
    market = Market(cfg, db, treasury)
    broker = SimpleNamespace(prices=market.latest_prices)
    security = HTTPBasic(auto_error=False)
    password = os.environ.get("EVOLAB_DASHBOARD_PASSWORD")

    def auth(creds: HTTPBasicCredentials | None = Depends(security)) -> None:
        if not password:
            return
        ok = creds is not None and secrets.compare_digest(creds.username, cfg.dashboard.username) \
            and secrets.compare_digest(creds.password, password)
        if not ok:
            raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Basic"})

    app = FastAPI(title="EvoLab", dependencies=[Depends(auth)])

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text()

    @app.get("/static/chart.umd.min.js")
    def chartjs() -> FileResponse:
        return FileResponse(STATIC / "chart.umd.min.js", media_type="application/javascript")

    @app.get("/api/summary")
    def api_summary() -> dict:
        s = summary(db, treasury, broker)
        s["limits"] = cfg.limits.__dict__
        s["trading_backend"] = cfg.trading.backend
        s["llm_provider"] = cfg.llm.provider
        return s

    @app.get("/api/agents")
    def api_agents(include_retired: bool = True) -> list[dict]:
        prices = market.latest_prices()
        sql = "SELECT * FROM agents" + ("" if include_retired else " WHERE status != 'retired'")
        out = []
        for a in db.query(sql):
            g = json.loads(a["genome"])
            equity = treasury.equity(a["id"], prices) if a["status"] != "retired" else None
            rev = db.one("SELECT COALESCE(SUM(revenue),0) AS r, COUNT(*) AS n FROM products "
                         "WHERE agent_id=? AND status!='rejected'", (a["id"],))
            out.append({
                "id": a["id"], "name": a["name"], "generation": a["generation"],
                "status": a["status"], "archetype": g["archetype"], "strategy": g["strategy"],
                "genome": g, "parents": json.loads(a["parent_ids"]),
                "equity": round(equity, 2) if equity is not None else None,
                "allocated": round(a["allocated"], 2),
                "pnl": round(equity - a["allocated"], 2) if equity is not None else None,
                "fitness": a["fitness"], "strikes": a["strikes"], "llm_cost": round(a["llm_cost"], 3),
                "revenue": round(rev["r"], 2), "products": rev["n"], "turns": a["turns"],
                "born_tick": a["born_tick"], "retired_tick": a["retired_tick"],
                "retire_reason": a["retire_reason"],
            })
        return out

    @app.get("/api/agent/{agent_id}")
    def api_agent(agent_id: str) -> dict:
        a = db.one("SELECT * FROM agents WHERE id=?", (agent_id,))
        if not a:
            raise HTTPException(404, "No such agent")
        a["genome"] = json.loads(a["genome"])
        a["lessons"] = json.loads(a["lessons"])
        return {
            "agent": a,
            "products": db.query("SELECT * FROM products WHERE agent_id=? ORDER BY revenue DESC", (agent_id,)),
            "positions": treasury.positions(agent_id),
            "journal": db.query("SELECT tick, entry FROM journal WHERE agent_id=? ORDER BY id DESC LIMIT 40",
                                (agent_id,)),
            "ledger": db.query("SELECT tick, kind, amount, is_real, memo FROM ledger WHERE agent_id=? "
                               "ORDER BY id DESC LIMIT 60", (agent_id,)),
            "equity": db.query("SELECT tick, equity FROM equity_history WHERE agent_id=? ORDER BY tick",
                               (agent_id,)),
            "events": db.query("SELECT tick, level, kind, message FROM events WHERE agent_id=? "
                               "ORDER BY id DESC LIMIT 40", (agent_id,)),
        }

    @app.get("/api/product/{product_id}/content")
    def api_product_content(product_id: int) -> dict:
        p = db.one("SELECT content_path FROM products WHERE id=?", (product_id,))
        if not p or not p["content_path"]:
            raise HTTPException(404, "No content")
        path = Path(p["content_path"]).resolve()
        if cfg.data_path.resolve() not in path.parents:
            raise HTTPException(403, "Forbidden")
        return {"content": path.read_text()[:50000]}

    @app.get("/api/equity")
    def api_equity(max_points: int = 400) -> dict:
        total = db.query("SELECT tick, equity FROM equity_history WHERE agent_id='__total__' ORDER BY tick")
        step = max(1, len(total) // max_points)
        return {"total": total[::step]}

    @app.get("/api/archetypes")
    def api_archetypes() -> list[dict]:
        """Population share by archetype per generation: shows what selection favours."""
        rows = db.query("SELECT generation, genome FROM agents")
        counts: dict[int, dict[str, int]] = {}
        for r in rows:
            arch = json.loads(r["genome"])["archetype"]
            counts.setdefault(r["generation"], {}).setdefault(arch, 0)
            counts[r["generation"]][arch] += 1
        return [{"generation": g, **c} for g, c in sorted(counts.items())]

    @app.get("/api/events")
    def api_events(limit: int = 100, level: str | None = None) -> list[dict]:
        if level:
            return db.query("SELECT e.*, a.name FROM events e LEFT JOIN agents a ON a.id=e.agent_id "
                            "WHERE e.level=? ORDER BY e.id DESC LIMIT ?", (level, limit))
        return db.query("SELECT e.*, a.name FROM events e LEFT JOIN agents a ON a.id=e.agent_id "
                        "ORDER BY e.id DESC LIMIT ?", (limit,))

    @app.get("/api/products")
    def api_products(limit: int = 50) -> list[dict]:
        return db.query("SELECT p.id, p.title, p.channel, p.niche, p.price, p.units_sold, p.revenue, "
                        "p.quality, p.appeal, p.status, p.judge_notes, a.name FROM products p "
                        "JOIN agents a ON a.id=p.agent_id ORDER BY p.revenue DESC LIMIT ?", (limit,))

    @app.get("/api/ideas")
    def api_ideas() -> list[dict]:
        return db.query("SELECT i.*, a.name FROM ideas i JOIN agents a ON a.id=i.agent_id "
                        "ORDER BY i.id DESC LIMIT 100")

    @app.get("/api/report", response_class=HTMLResponse)
    def api_report() -> str:
        path = cfg.data_path / "reports" / "latest.md"
        return path.read_text() if path.exists() else "No report yet."

    @app.post("/api/control/{action}")
    def api_control(action: str) -> dict:
        mapping = {"pause": "paused", "resume": "running", "stop": "stopped"}
        if action not in mapping:
            raise HTTPException(400, "Use pause, resume or stop.")
        db.set_meta("status", mapping[action])
        db.event(int(db.get_meta("tick", 0)), "control", f"Operator set status to {mapping[action]}.",
                 level="alert")
        return {"status": mapping[action]}

    return app
