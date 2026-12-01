"""Command line: evolab run | dashboard | status | pause | resume | stop | report | liquidate"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolab", description="Evolving money-making AI agents.")
    parser.add_argument("-c", "--config", default=None, help="YAML config file")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the experiment loop")
    run.add_argument("--ticks", type=int, default=None, help="override run.max_ticks")
    sub.add_parser("dashboard", help="serve the web dashboard")
    sub.add_parser("status", help="print a JSON summary")
    sub.add_parser("report", help="write and print a Markdown report")
    for name in ("pause", "resume", "stop"):
        sub.add_parser(name, help=f"{name} the running experiment")
    sub.add_parser("liquidate", help="sell every open position (end of experiment)")
    ex = sub.add_parser("export-winners", help="package the best products for real storefronts")
    ex.add_argument("--top", type=int, default=10)
    ex.add_argument("--min-units", type=int, default=3)
    rs = sub.add_parser("record-sale", help="feed a REAL sale of an exported product back into the experiment")
    rs.add_argument("product_id", type=int)
    rs.add_argument("--units", type=int, required=True)
    rs.add_argument("--revenue", type=float, required=True, help="net revenue after platform fees, USD")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)

    if args.cmd == "run":
        from .orchestrator import Orchestrator
        if args.ticks is not None:
            cfg.run.max_ticks = args.ticks
        orch = Orchestrator(cfg)
        if orch.db.get_meta("status") == "stopped":
            orch.db.set_meta("status", "running")  # restarting a stopped run resumes it
        orch.run()
        return 0

    if args.cmd == "dashboard":
        import uvicorn
        import os
        from .dashboard import create_app
        if not os.environ.get("EVOLAB_DASHBOARD_PASSWORD") and cfg.dashboard.host not in ("127.0.0.1", "localhost"):
            print("WARNING: EVOLAB_DASHBOARD_PASSWORD is not set; the dashboard is open to anyone "
                  "who can reach this host.", file=sys.stderr)
        uvicorn.run(create_app(cfg), host=cfg.dashboard.host, port=cfg.dashboard.port, log_level="warning")
        return 0

    from .orchestrator import Orchestrator
    orch = Orchestrator(cfg)
    if args.cmd == "status":
        from .report import summary
        print(json.dumps(summary(orch.db, orch.treasury, orch.broker), indent=2))
    elif args.cmd == "report":
        from .report import write_report
        print(write_report(cfg, orch.db, orch.treasury, orch.broker))
    elif args.cmd in ("pause", "resume", "stop"):
        status = {"pause": "paused", "resume": "running", "stop": "stopped"}[args.cmd]
        orch.db.set_meta("status", status)
        orch.db.event(orch.tick, "control", f"Operator set status to {status} (CLI).", level="alert")
        print(f"Status set to {status}.")
    elif args.cmd == "export-winners":
        from .publish import export_winners
        out = export_winners(cfg, orch.db, args.top, args.min_units)
        print(f"Publish kit written to {out}")
    elif args.cmd == "record-sale":
        p = orch.db.one("SELECT * FROM products WHERE id=?", (args.product_id,))
        if not p:
            print("No such product.", file=sys.stderr)
            return 1
        tick = orch.tick
        # Real sales count toward the creating agent's fitness (if still alive) and
        # are flagged is_real so analysis can separate them from simulated sales.
        agent = orch.db.one("SELECT status FROM agents WHERE id=?", (p["agent_id"],))
        if agent["status"] != "retired":
            orch.treasury.credit(p["agent_id"], args.revenue, "real_sale", tick,
                                 f"{args.units}x #{p['id']} (real marketplace)", real=True,
                                 product_id=p["id"])
        else:
            # The creator is gone: the revenue goes to the pool for future agents.
            orch.treasury.credit_pool(args.revenue, "real_sale_to_pool", tick,
                                      f"{args.units}x #{p['id']} (creator retired)", product_id=p["id"])
        orch.db.execute("UPDATE products SET real_units = real_units + ?, real_revenue = real_revenue + ? "
                        "WHERE id=?", (args.units, args.revenue, p["id"]))
        orch.db.event(tick, "real_sale", f"REAL sale: {args.units}x '{p['title']}' for ${args.revenue:.2f}",
                      p["agent_id"], "alert")
        print("Recorded.")
    elif args.cmd == "liquidate":
        for a in orch.db.query("SELECT id FROM agents WHERE status != 'retired'"):
            orch.broker.liquidate(a["id"], orch.tick)
        print("All positions sold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
