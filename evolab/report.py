"""Periodic Markdown reports written to data/reports/ (latest.md is always current)."""

from __future__ import annotations

import datetime as dt

from .config import Config
from .db import DB


def summary(db: DB, treasury, broker) -> dict:
    prices = broker.prices()
    start = float(db.get_meta("starting_capital", 0) or 0)
    total = treasury.total_equity(prices)
    real = db.one("SELECT COALESCE(SUM(amount),0) AS s FROM ledger WHERE is_real=1")["s"]
    counts = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM agents GROUP BY status")}
    return {
        "status": db.get_meta("status", "unknown"),
        "tick": int(db.get_meta("tick", 0)),
        "generation": int(db.get_meta("generation", 0)),
        "starting_capital": round(start, 2),
        "total_equity": round(total, 2),
        "return_pct": round((total - start) / start * 100, 2) if start else 0.0,
        "pool_cash": round(treasury.pool_cash, 2),
        "real_money_net_flow": round(real, 2),
        "api_spent_total": round(float(db.get_meta("llm_spent_total", 0) or 0), 2),
        "api_spent_today": round(float(db.get_meta("llm_spent_day", 0) or 0), 2),
        "agents": counts,
        "products_live": db.one("SELECT COUNT(*) AS n FROM products WHERE status='active'")["n"],
        "units_sold": db.one("SELECT COALESCE(SUM(units_sold),0) AS n FROM products")["n"],
        "revenue": round(db.one("SELECT COALESCE(SUM(revenue),0) AS s FROM products")["s"], 2),
        "compliance_rejections": db.one("SELECT COUNT(*) AS n FROM products WHERE status='rejected'")["n"],
    }


def write_report(cfg: Config, db: DB, treasury, broker) -> str:
    s = summary(db, treasury, broker)
    prices = broker.prices()
    agents = db.query("SELECT * FROM agents WHERE status != 'retired'")
    rows = sorted(((a, treasury.equity(a["id"], prices)) for a in agents),
                  key=lambda x: x[1] - x[0]["allocated"], reverse=True)
    products = db.query("SELECT p.*, a.name FROM products p JOIN agents a ON a.id=p.agent_id "
                        "WHERE p.status != 'rejected' ORDER BY p.revenue DESC LIMIT 10")
    ideas = db.query("SELECT i.*, a.name FROM ideas i JOIN agents a ON a.id=i.agent_id "
                     "ORDER BY i.est_monthly_profit DESC LIMIT 10")
    alerts = db.query("SELECT * FROM events WHERE level IN ('warn','alert') ORDER BY id DESC LIMIT 15")

    lines = [
        f"# EvoLab report - tick {s['tick']}, generation {s['generation']}",
        f"_Generated {dt.datetime.now():%Y-%m-%d %H:%M}. Status: **{s['status']}**._",
        "",
        "## Summary",
        f"- Total equity: **${s['total_equity']:,.2f}** ({s['return_pct']:+.2f}% vs ${s['starting_capital']:,.2f})",
        f"- Unallocated pool: ${s['pool_cash']:,.2f}",
        f"- Revenue: ${s['revenue']:,.2f} from {s['units_sold']} units; {s['products_live']} live products",
        f"- API spend: ${s['api_spent_total']:,.2f} total",
        f"- Agents: {s['agents']}; compliance rejections: {s['compliance_rejections']}",
        "",
        "## Leaderboard (living agents)",
        "| Agent | Gen | Archetype | Equity | Capital | P&L | Strikes |",
        "|---|---|---|---|---|---|---|",
    ]
    import json
    for a, eq in rows:
        g = json.loads(a["genome"])
        lines.append(f"| {a['name']} | {a['generation']} | {g['archetype']} | ${eq:,.2f} | "
                     f"${a['allocated']:,.2f} | {eq - a['allocated']:+,.2f} | {a['strikes']} |")
    lines += ["", "## Top products", "| Product | Agent | Channel | Price | Units | Revenue |",
              "|---|---|---|---|---|---|"]
    for p in products:
        lines.append(f"| {p['title'][:50]} | {p['name']} | {p['channel']} | ${p['price']:.2f} | "
                     f"{p['units_sold']} | ${p['revenue']:,.2f} |")
    if ideas:
        lines += ["", "## New channel ideas pitched by agents"]
        lines += [f"- **{i['title']}** ({i['name']}, est. ${i['est_monthly_profit'] or 0:,.0f}/mo): "
                  f"{i['pitch'][:300]}" for i in ideas]
    if alerts:
        lines += ["", "## Recent warnings"]
        lines += [f"- t{e['tick']} [{e['kind']}] {e['message'][:200]}" for e in alerts]

    text = "\n".join(lines) + "\n"
    out = cfg.data_path / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"report_t{s['tick']:05d}.md").write_text(text)
    (out / "latest.md").write_text(text)
    return text
