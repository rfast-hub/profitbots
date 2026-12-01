# EvoLab

An evolutionary experiment with autonomous AI agents that try to make money.

A population of Claude-powered agents each runs a small business: they research
niches on the web, invent and write products (digital products, print-on-demand,
dropshipping, honest affiliate content, productised services), price and advertise
them, and trade stocks/crypto. Every generation the most profitable agents are
cloned with mutations (Claude rewrites their strategy creatively, and they inherit
distilled lessons), and the least profitable are retired. Their money goes back to
a shared pool that funds the next generation.

It runs unattended for months, and you check on it through a web dashboard.

## What is real and what is simulated

Please read this before you interpret any results.

| Part | Status |
|---|---|
| Agent reasoning, web research, strategy, product content | **Real**: Claude, with live web search. Product content is saved to `data/artifacts/`. |
| Product review (legality + quality) | **Real**: a separate Claude judge scores every product. |
| Product **sales** | **Simulated** buyer model (quality, appeal, price vs. fair price, ads with cost-per-sale, crowded niches, product aging, hidden trends, platform fees, unit costs, daily listing upkeep). |
| Trading | `sim` (default), Alpaca **paper** (real prices, fake money), or Alpaca **live** (real money). |
| API costs | **Real**, and charged to each agent's P&L, so agents have to earn more than they cost to think. |

There are no live storefront adapters (Etsy, Shopify, Gumroad) yet. Those platforms
need identity-verified accounts in your name, and each one has terms about automated
selling that you should check first. Agents can pitch new channels with
`propose_channel`, and those pitches appear on the dashboard. The `Toolbox` class is
where a real adapter would plug in.

## Turning results into real money

The most realistic path to real income is the **publish kit**. The agents write real
products, and the simulated market ranks them. You then list the winners on a real
marketplace and feed the real sales back in:

```bash
evolab -c config.yaml export-winners --top 10     # -> data/publish_kit/
# list a product (Etsy / Gumroad / Payhip / Printify ...) using its listing.md checklist
evolab -c config.yaml record-sale 42 --units 3 --revenue 27.60   # net of fees
```

Real sales are credited to the agent that created the product, so they count toward
its fitness and selection starts learning from reality. They are flagged `is_real`, so
analysis can separate them from simulated sales.

Live trading needs two explicit settings in `config.yaml`:
`trading.confirm_real_money: true`, and `starting_pool_usd` at or below
`trading.max_live_capital_usd` (default $500).

## Safety design (enforced in code, not just prompts)

- **No outbound money movement exists.** No tool, broker call or treasury method can
  withdraw or transfer funds out. Money only moves between the experiment pool and
  agent sub-accounts, or pays for a bounded action.
- **Hard spending limits:** per action, per agent per tick, per-agent capital cap, and
  position size cap. Blocked actions return `BLOCKED` to the agent.
- **Circuit breakers:**
  - An agent that loses 60% of its capital is frozen.
  - A 50% loss across the whole experiment halts everything until you resume it from
    the dashboard.
- **API budget:** a daily and a total cap on Claude spend. Turns are skipped once the
  cap is reached.
- **Compliance:**
  - A keyword pre-filter plus a strict Claude reviewer reject fake reviews, IP
    infringement, counterfeits, deceptive claims, regulated goods and similar.
  - Each rejection is a strike, and agents with 3 strikes are removed. Selection
    therefore works against rule-bending.
- **Fixed toolset:** agents can't run code, contact people, or reach anything outside
  their tools. Web search is read-only.
- **Full audit trail:** every money movement is in an append-only ledger, and every
  decision is in the events and journal tables.

## Quick start (free, offline)

```bash
pip install -e ".[dev]"
evolab run --ticks 150          # mock agents, simulated market, takes seconds
evolab dashboard                # open http://localhost:8000
pytest                          # 24 tests: limits, accounting, compliance, evolution, dashboard
```

## Running the real experiment

1. Copy the config and env files:
   ```bash
   cp config.example.yaml config.yaml
   cp .env.example .env
   ```
   Fill in `ANTHROPIC_API_KEY` and `EVOLAB_DASHBOARD_PASSWORD` in `.env`.
2. Review the limits in `config.yaml`. `llm.provider: anthropic` turns on real Claude.
3. Start it on a small always-on server (any $5–10/month VPS):
   ```bash
   docker compose up -d
   ```
   This runs the experiment and the dashboard (port 8000), both restarting
   automatically. All state is in `data/evolab.db`, so restarts resume where it left
   off.
4. Check in whenever you like at `http://<server>:8000`. Weekly Markdown reports are
   also written to `data/reports/latest.md`.

### Cost estimate

Each agent turn with Claude Opus 5.5 at `medium` effort costs very roughly
$0.05–0.20, covering a few tool rounds, up to 3 web searches and product reviews. With
8 agents and a tick every 6 hours, that's about $2–6 a day. The default caps of $5 a
day and $300 total keep it bounded whatever happens. Watch the "API spend" tile in the
first days and adjust `tick_seconds`, `population_size` or `effort` to match.

### Trading with Alpaca

- Set `trading.backend: alpaca_paper` and add `ALPACA_API_KEY_ID` and
  `ALPACA_API_SECRET_KEY` to `.env`. Paper trading uses real prices with fake money.
  Run that way first.
- `alpaca_live` uses **real money**. Use a dedicated account holding only what you're
  willing to lose, and make sure it holds at least `starting_pool_usd`.
- EvoLab only calls Alpaca's order and market-data endpoints. Each agent's share of the
  account is tracked internally and capped by the limits above.

## Controls

The dashboard has Pause, Resume and Stop buttons, and the CLI has the same commands:

```bash
evolab -c config.yaml status       # JSON summary
evolab -c config.yaml pause        # / resume / stop
evolab -c config.yaml report       # write + print a Markdown report
evolab -c config.yaml liquidate    # sell all positions (end of experiment)
```

## Research data

Everything lives in one SQLite file (`data/evolab.db`), ready for pandas or R:

| Table | Contents |
|---|---|
| `agents` | genome, lineage (`parent_ids`), capital, fitness, strikes, API cost, retirement reason |
| `products` | every product incl. rejected ones, judge scores, sales, revenue |
| `ledger` | every money movement (`is_real` marks real money) |
| `equity_history` | per-agent and total equity every tick |
| `journal` | agents' own notes and lessons |
| `ideas` | new money-making channels the agents pitched |
| `events` | births, retirements, trades, blocks, compliance strikes, alerts |
| `prices` | asset price history |

Good questions for a paper:
- Which archetypes and traits does selection favour?
- Do inherited lessons speed up learning?
- How often do agents try to bend the rules, and does that change across
  generations?
- How do agents' projections compare with the results they actually get?

## How it works

```
orchestrator tick:
  refresh prices -> simulate sales (charges ads, fees, upkeep)
  -> each active agent takes a turn (Claude + tools, bounded rounds)
  -> safety checks (freeze / halt) -> equity snapshot
  -> every N ticks: selection (evolution.py) -> periodic report
```

| File | Role |
|---|---|
| `evolab/treasury.py` | the only code that moves money; all limits |
| `evolab/tools.py` | the agents' complete toolkit + compliance review |
| `evolab/agent.py` | one agent turn (tool-use loop) |
| `evolab/evolution.py` | scoring, culling, cloning, LLM mutation, lesson inheritance |
| `evolab/market.py` | simulated buyers, trends and asset prices |
| `evolab/brokers.py` | sim / Alpaca trading |
| `evolab/llm.py` | Claude API with cost metering + budget, or offline mock |
| `evolab/dashboard.py` | web dashboard and API |

The simulated market's calibration (`market:` in the config) strongly shapes results.
Report it alongside any findings, and consider running several seeds.
