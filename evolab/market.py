"""Simulated economy: buyers for products and price feeds for assets.

The demand model is deliberately simple but has the properties that make
selection interesting: quality and fit matter, overpricing kills sales,
ads help with diminishing returns, crowded niches split demand, products age,
and hidden trends reward agents that research.
"""

from __future__ import annotations

import math
import random

from .config import Config
from .db import DB
from .llm import MOCK_NICHES
from .treasury import LimitError, Treasury

SYMBOL_PARAMS = {  # annualised drift, annualised volatility, starting price
    "SPY": (0.07, 0.16, 520.0), "QQQ": (0.09, 0.22, 450.0), "AAPL": (0.08, 0.28, 210.0),
    "MSFT": (0.09, 0.26, 420.0), "NVDA": (0.15, 0.50, 120.0),
    "BTC/USD": (0.10, 0.65, 65000.0), "ETH/USD": (0.08, 0.75, 3200.0),
}
DEFAULT_SYMBOL = (0.06, 0.30, 100.0)
TICKS_PER_YEAR = 365  # one simulated tick = one day


def poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    if lam > 30:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    threshold, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= threshold:
            return k
        k += 1


class Market:
    def __init__(self, cfg: Config, db: DB, treasury: Treasury):
        self.cfg = cfg
        self.db = db
        self.treasury = treasury
        self.rng = random.Random(cfg.market.seed + int(db.get_meta("tick", 0)))

    # -- trends ------------------------------------------------------------------
    def trends(self) -> dict[str, float]:
        return self.db.get_meta("trends", {})

    def _update_trends(self, tick: int) -> None:
        trends = {k: v for k, v in self.trends().items() if self.rng.random() > 0.08}
        if self.rng.random() < 0.15:
            niches = {r["niche"].lower() for r in self.db.query("SELECT DISTINCT niche FROM products")}
            niches |= {n.lower() for n in MOCK_NICHES}
            niche = self.rng.choice(sorted(niches))
            trends[niche] = round(self.rng.uniform(1.5, 3.0), 2)
            self.db.event(tick, "market", f"A hidden trend started in '{niche}'.")
        self.db.set_meta("trends", trends)

    # -- products ------------------------------------------------------------------
    def simulate_sales(self, tick: int) -> None:
        self._update_trends(tick)
        trends = self.trends()
        m = self.cfg.market
        products = self.db.query(
            "SELECT p.* FROM products p JOIN agents a ON a.id = p.agent_id "
            "WHERE p.status='active' AND a.status='active'")
        niche_counts: dict[str, int] = {}
        for p in products:
            niche_counts[p["niche"].lower()] = niche_counts.get(p["niche"].lower(), 0) + 1

        for p in products:
            upkeep = m.upkeep_per_tick.get(p["channel"], 0.0)
            self.treasury.charge(p["agent_id"], upkeep, "upkeep", tick, f"listing/store #{p['id']}")
            ad = p["ad_budget_per_tick"]
            if ad > 0:
                try:
                    self.treasury.spend(p["agent_id"], ad, "ad_spend", tick, f"ads for #{p['id']}")
                except LimitError:
                    ad = 0.0
            lam = self.expected_units(p, ad, niche_counts, trends, tick)
            units = poisson(self.rng, lam)
            if units == 0:
                continue
            revenue = units * p["price"]
            fee = revenue * m.platform_fee_pct
            unit_cost = revenue * m.unit_cost_share.get(p["channel"], 0.0)
            self.treasury.credit(p["agent_id"], revenue, "sale", tick,
                                 f"{units}x #{p['id']} {p['title'][:60]}", product_id=p["id"])
            self.treasury.charge(p["agent_id"], fee, "platform_fee", tick, f"#{p['id']}")
            self.treasury.charge(p["agent_id"], unit_cost, "unit_cost", tick, f"#{p['id']}")
            self.db.execute(
                "UPDATE products SET units_sold = units_sold + ?, revenue = revenue + ? WHERE id=?",
                (units, revenue, p["id"]))

    def expected_units(self, p: dict, ad: float, niche_counts: dict[str, int],
                       trends: dict[str, float], tick: int) -> float:
        """Expected sales this tick = organic demand + ad-driven demand.

        Ads buy clicks; how many clicks convert depends on how good and well
        priced the product is. Ads therefore amplify strong products and burn
        money on weak ones, with diminishing returns on large budgets.
        """
        m = self.cfg.market
        base = m.base_demand.get(p["channel"], 0.3)
        ratio = p["price"] / max(p["fair_price"], 0.5)
        price_factor = math.exp(-1.6 * (ratio - 1)) if ratio > 1 else 1 + 0.4 * (1 - ratio)
        fit = (p["appeal"] * p["quality"]) ** 1.2 * price_factor
        crowd = math.sqrt(niche_counts.get(p["niche"].lower(), 1))
        age = tick - p["created_tick"]
        age_factor = max(0.4, 1 - age * (0.02 * (1.1 - p["quality"])))
        trend = trends.get(p["niche"].lower(), 1.0)
        noise = self.rng.lognormvariate(0, 0.25)
        organic = 2.0 * base * fit
        paid = (ad ** 0.85) * fit / m.ad_cost_per_sale_at_perfect_fit if ad > 0 else 0.0
        return (organic + paid) * age_factor * trend * noise / crowd

    def research_snapshot(self, tick: int) -> dict:
        """What an agent can learn by doing market research in simulation:
        best-selling niches over the last 7 ticks, and trends seen through noise."""
        rows = self.db.query(
            "SELECT p.niche, p.channel, COUNT(*) AS n, AVG(p.price) AS avg_price, "
            "ROUND(SUM(l.amount), 2) AS revenue FROM ledger l JOIN products p "
            "ON l.product_id = p.id "
            "WHERE l.kind='sale' AND l.tick >= ? GROUP BY p.niche, p.channel "
            "ORDER BY revenue DESC LIMIT 8", (tick - 7,))
        hints = []
        for niche, mult in self.trends().items():
            if self.rng.random() < 0.6:
                hints.append(f"Search interest in '{niche}' looks {'strong' if mult > 2 else 'rising'}.")
        crowded = self.db.query(
            "SELECT niche, COUNT(*) AS sellers FROM products WHERE status='active' "
            "GROUP BY lower(niche) ORDER BY sellers DESC LIMIT 5")
        return {"top_sellers_last_7_ticks": rows, "trend_signals": hints, "crowded_niches": crowded}

    # -- asset prices -------------------------------------------------------------------
    def update_sim_prices(self, tick: int) -> dict[str, float]:
        last = self.latest_prices()
        prices = {}
        for sym in self.cfg.trading.allowed_symbols:
            mu, sigma, start = SYMBOL_PARAMS.get(sym, DEFAULT_SYMBOL)
            prev = last.get(sym, start)
            dt = 1 / TICKS_PER_YEAR
            shock = self.rng.gauss(0, 1)
            prices[sym] = round(prev * math.exp((mu - 0.5 * sigma ** 2) * dt
                                                + sigma * math.sqrt(dt) * shock), 4)
        self.store_prices(tick, prices)
        return prices

    def store_prices(self, tick: int, prices: dict[str, float]) -> None:
        for sym, price in prices.items():
            self.db.execute("INSERT OR REPLACE INTO prices(tick, symbol, price) VALUES(?,?,?)",
                            (tick, sym, price))

    def latest_prices(self) -> dict[str, float]:
        rows = self.db.query(
            "SELECT symbol, price FROM prices WHERE (symbol, tick) IN "
            "(SELECT symbol, MAX(tick) FROM prices GROUP BY symbol)")
        return {r["symbol"]: r["price"] for r in rows}

    def price_history(self, symbol: str, n: int = 30) -> list[float]:
        rows = self.db.query("SELECT price FROM prices WHERE symbol=? ORDER BY tick DESC LIMIT ?",
                             (symbol, n))
        return [r["price"] for r in reversed(rows)]
