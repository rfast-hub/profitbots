"""Trading backends. Agents never see API keys or accounts: they call
buy_asset / sell_asset tools, which come here after the treasury's limits pass.

  sim           simulated prices (free, instant)
  alpaca_paper  Alpaca paper trading (real market prices, fake money)
  alpaca_live   Alpaca live trading (REAL money)

Alpaca holds one account; each agent's share of it is tracked in the
`positions` table and the treasury. Nothing here can withdraw or transfer
money out of the brokerage account: only order endpoints are called.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .config import Config
from .db import DB
from .market import Market
from .treasury import LimitError, Treasury

SLIPPAGE = 0.001


class Broker:
    is_real = False

    def __init__(self, cfg: Config, db: DB, treasury: Treasury, market: Market):
        self.cfg = cfg
        self.db = db
        self.treasury = treasury
        self.market = market

    # -- shared checks -------------------------------------------------------------
    def _check_buy(self, agent_id: str, symbol: str, usd: float, tick: int) -> None:
        if symbol not in self.cfg.trading.allowed_symbols:
            raise LimitError(f"{symbol} is not tradable. Allowed: {self.cfg.trading.allowed_symbols}")
        if usd < 1:
            raise LimitError("Minimum order is $1.")
        self.treasury.check_spend(agent_id, usd, tick)
        agent = self.db.one("SELECT allocated FROM agents WHERE id=?", (agent_id,))
        prices = self.prices()
        held = {p["symbol"]: p for p in self.treasury.positions(agent_id)}
        current = held[symbol]["qty"] * prices.get(symbol, 0) if symbol in held else 0.0
        cap = self.cfg.trading.max_position_pct_of_capital * agent["allocated"]
        if current + usd > cap + 1e-9:
            raise LimitError(f"Position in {symbol} would exceed ${cap:.2f} "
                             f"({self.cfg.trading.max_position_pct_of_capital:.0%} of capital).")
        if symbol not in held and len(held) >= self.cfg.limits.max_positions_per_agent:
            raise LimitError("Too many open positions; sell something first.")

    def _record_buy(self, agent_id: str, symbol: str, qty: float, cost: float, tick: int) -> None:
        with self.db.transaction():
            self.treasury.spend(agent_id, cost, "trade_buy", tick, f"buy {qty:.6g} {symbol}",
                                real=self.is_real)
            row = self.db.one("SELECT qty, avg_price FROM positions WHERE agent_id=? AND symbol=?",
                              (agent_id, symbol))
            if row:
                new_qty = row["qty"] + qty
                avg = (row["qty"] * row["avg_price"] + cost) / new_qty
                self.db.execute("UPDATE positions SET qty=?, avg_price=? WHERE agent_id=? AND symbol=?",
                                (new_qty, avg, agent_id, symbol))
            else:
                self.db.execute("INSERT INTO positions(agent_id, symbol, qty, avg_price) VALUES(?,?,?,?)",
                                (agent_id, symbol, qty, cost / qty))

    def _record_sell(self, agent_id: str, symbol: str, qty: float, proceeds: float, tick: int) -> None:
        with self.db.transaction():
            row = self.db.one("SELECT qty FROM positions WHERE agent_id=? AND symbol=?",
                              (agent_id, symbol))
            remaining = row["qty"] - qty
            if remaining <= 1e-9:
                self.db.execute("DELETE FROM positions WHERE agent_id=? AND symbol=?", (agent_id, symbol))
            else:
                self.db.execute("UPDATE positions SET qty=? WHERE agent_id=? AND symbol=?",
                                (remaining, agent_id, symbol))
            self.treasury.credit(agent_id, proceeds, "trade_sell", tick, f"sell {qty:.6g} {symbol}",
                                 real=self.is_real)

    def _position_qty(self, agent_id: str, symbol: str, fraction: float) -> float:
        if not 0 < fraction <= 1:
            raise LimitError("fraction must be in (0, 1].")
        row = self.db.one("SELECT qty FROM positions WHERE agent_id=? AND symbol=?", (agent_id, symbol))
        if not row or row["qty"] <= 0:
            raise LimitError(f"No position in {symbol}.")
        return row["qty"] * fraction

    # -- interface -------------------------------------------------------------------
    def refresh_prices(self, tick: int) -> dict[str, float]:
        raise NotImplementedError

    def prices(self) -> dict[str, float]:
        return self.market.latest_prices()

    def buy(self, agent_id: str, symbol: str, usd: float, tick: int) -> str:
        raise NotImplementedError

    def sell(self, agent_id: str, symbol: str, fraction: float, tick: int) -> str:
        raise NotImplementedError

    def liquidate(self, agent_id: str, tick: int) -> None:
        for p in self.treasury.positions(agent_id):
            try:
                self.sell(agent_id, p["symbol"], 1.0, tick)
            except Exception as e:  # noqa: BLE001 - keep liquidating the rest
                self.db.event(tick, "liquidation_error", f"{p['symbol']}: {e}", agent_id, "warn")


class SimBroker(Broker):
    def refresh_prices(self, tick: int) -> dict[str, float]:
        return self.market.update_sim_prices(tick)

    def buy(self, agent_id, symbol, usd, tick) -> str:
        self._check_buy(agent_id, symbol, usd, tick)
        price = self.prices()[symbol] * (1 + SLIPPAGE)
        qty = usd / price
        self._record_buy(agent_id, symbol, qty, usd, tick)
        return f"Bought {qty:.6g} {symbol} at ${price:,.2f} for ${usd:.2f}."

    def sell(self, agent_id, symbol, fraction, tick) -> str:
        qty = self._position_qty(agent_id, symbol, fraction)
        price = self.prices()[symbol] * (1 - SLIPPAGE)
        proceeds = qty * price
        self._record_sell(agent_id, symbol, qty, proceeds, tick)
        return f"Sold {qty:.6g} {symbol} at ${price:,.2f} for ${proceeds:.2f}."


class AlpacaBroker(Broker):
    """Minimal Alpaca REST client using only order and market-data endpoints."""

    def __init__(self, cfg, db, treasury, market):
        super().__init__(cfg, db, treasury, market)
        live = cfg.trading.backend == "alpaca_live"
        self.is_real = live
        self.base = "https://api.alpaca.markets" if live else "https://paper-api.alpaca.markets"
        self.data = "https://data.alpaca.markets"
        key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("Set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY to use Alpaca.")
        self.headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
                        "Content-Type": "application/json"}

    def _req(self, method: str, url: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise LimitError(f"Broker rejected request ({e.code}): {e.read()[:300]!r}") from e

    @staticmethod
    def _is_crypto(symbol: str) -> bool:
        return "/" in symbol

    def account(self) -> dict:
        return self._req("GET", f"{self.base}/v2/account")

    def refresh_prices(self, tick: int) -> dict[str, float]:
        prices: dict[str, float] = {}
        stocks = [s for s in self.cfg.trading.allowed_symbols if not self._is_crypto(s)]
        crypto = [s for s in self.cfg.trading.allowed_symbols if self._is_crypto(s)]
        if stocks:
            r = self._req("GET", f"{self.data}/v2/stocks/trades/latest?symbols={','.join(stocks)}")
            prices.update({s: float(t["p"]) for s, t in r.get("trades", {}).items()})
        if crypto:
            syms = ",".join(crypto).replace("/", "%2F")
            r = self._req("GET", f"{self.data}/v1beta3/crypto/us/latest/trades?symbols={syms}")
            prices.update({s: float(t["p"]) for s, t in r.get("trades", {}).items()})
        self.market.store_prices(tick, prices)
        return prices

    def _submit_and_wait(self, order: dict) -> dict:
        placed = self._req("POST", f"{self.base}/v2/orders", order)
        for _ in range(20):
            o = self._req("GET", f"{self.base}/v2/orders/{placed['id']}")
            if o["status"] == "filled":
                return o
            if o["status"] in ("canceled", "expired", "rejected"):
                raise LimitError(f"Order {o['status']}.")
            time.sleep(1.5)
        self._req("DELETE", f"{self.base}/v2/orders/{placed['id']}")
        raise LimitError("Order did not fill (market may be closed); cancelled.")

    def buy(self, agent_id, symbol, usd, tick) -> str:
        self._check_buy(agent_id, symbol, usd, tick)
        o = self._submit_and_wait({
            "symbol": symbol, "notional": f"{usd:.2f}", "side": "buy", "type": "market",
            "time_in_force": "gtc" if self._is_crypto(symbol) else "day",
        })
        qty, price = float(o["filled_qty"]), float(o["filled_avg_price"])
        self._record_buy(agent_id, symbol, qty, min(usd, qty * price), tick)
        return f"Bought {qty:.6g} {symbol} at ${price:,.2f}."

    def sell(self, agent_id, symbol, fraction, tick) -> str:
        qty = self._position_qty(agent_id, symbol, fraction)
        o = self._submit_and_wait({
            "symbol": symbol, "qty": f"{qty:.9f}".rstrip("0").rstrip("."), "side": "sell",
            "type": "market", "time_in_force": "gtc" if self._is_crypto(symbol) else "day",
        })
        filled, price = float(o["filled_qty"]), float(o["filled_avg_price"])
        self._record_sell(agent_id, symbol, filled, filled * price, tick)
        return f"Sold {filled:.6g} {symbol} at ${price:,.2f}."


def make_broker(cfg: Config, db: DB, treasury: Treasury, market: Market) -> Broker:
    if cfg.trading.backend == "sim":
        return SimBroker(cfg, db, treasury, market)
    return AlpacaBroker(cfg, db, treasury, market)
