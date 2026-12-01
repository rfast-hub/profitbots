"""Experiment configuration.

Every safety limit lives here and is enforced in code (see treasury.py), never
only in a prompt. Load from YAML with `load_config(path)`; anything not set in
the file keeps the default below.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LLMConfig:
    # "mock" runs the whole system offline with scripted agents (free).
    # "anthropic" uses the real Claude API.
    provider: str = "mock"
    model: str = "claude-opus-5-5"
    judge_model: str = "claude-opus-5-5"
    effort: str = "medium"  # low | medium | high | xhigh | max
    max_tokens: int = 16000
    max_tool_rounds_per_turn: int = 8
    enable_web_search: bool = True
    max_web_searches_per_turn: int = 3
    # Server-side refusal fallback (routes a declined request to another model).
    use_fallbacks: bool = True
    # USD per million tokens, and per web search. Used for cost tracking.
    price_input_per_mtok: float = 4.00
    price_output_per_mtok: float = 20.00
    price_cache_read_per_mtok: float = 0.20
    price_cache_write_per_mtok: float = 5.00
    price_per_web_search: float = 0.01


@dataclass
class LimitsConfig:
    """Hard limits. The agents cannot change these."""

    starting_pool_usd: float = 1000.0          # total experiment capital
    initial_capital_per_agent: float = 100.0
    max_capital_per_agent: float = 400.0       # winners get more, up to this
    max_spend_per_agent_per_tick: float = 25.0  # ads, inventory, buys
    max_single_action_usd: float = 50.0
    agent_drawdown_freeze_pct: float = 0.6     # frozen if equity < 40% of allocated
    experiment_drawdown_halt_pct: float = 0.5  # whole run halts at -50%
    daily_llm_budget_usd: float = 5.0          # API spend cap per real day
    total_llm_budget_usd: float = 300.0        # API spend cap for the whole run
    max_compliance_strikes: int = 3            # rejected products before removal
    max_products_per_agent: int = 12
    max_positions_per_agent: int = 6


@dataclass
class EvolutionConfig:
    population_size: int = 8
    max_population: int = 16
    generation_length_ticks: int = 14   # ticks between selection rounds
    elite_fraction: float = 0.25        # top share that reproduces
    cull_fraction: float = 0.25         # bottom share that is retired
    immigrant_fraction: float = 0.125   # fresh random agents each generation
    crossover_probability: float = 0.3
    llm_mutation: bool = True           # let Claude invent strategy variations
    min_ticks_before_cull: int = 7      # protect newborns


@dataclass
class TradingConfig:
    # sim | alpaca_paper | alpaca_live
    backend: str = "sim"
    allowed_symbols: list[str] = field(
        default_factory=lambda: ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "BTC/USD", "ETH/USD"]
    )
    max_position_pct_of_capital: float = 0.5
    # alpaca_live refuses to start unless this is true AND starting_pool_usd
    # is at most max_live_capital_usd. Run alpaca_paper first.
    confirm_real_money: bool = False
    max_live_capital_usd: float = 500.0


@dataclass
class MarketConfig:
    seed: int = 42
    platform_fee_pct: float = 0.10
    # Simulated daily buyers per product before quality/price/ads effects.
    # Calibrated so an average product without ads sells ~1 unit every few
    # days, and a strong, well-priced, advertised product a few units a day.
    base_demand: dict[str, float] = field(default_factory=lambda: {
        "digital_product": 0.6,
        "print_on_demand": 0.5,
        "dropshipping": 0.6,
        "content_affiliate": 0.4,
        "service": 0.2,
    })
    # Ad spend needed per sale for a perfect product at a fair price. Weaker
    # products need proportionally more.
    ad_cost_per_sale_at_perfect_fit: float = 6.0
    # Daily cost of keeping a product live (store plan, listing renewals, hosting).
    upkeep_per_tick: dict[str, float] = field(default_factory=lambda: {
        "digital_product": 0.07,
        "print_on_demand": 0.25,
        "dropshipping": 1.00,
        "content_affiliate": 0.15,
        "service": 0.05,
    })
    # Unit cost as a share of price for physical goods.
    unit_cost_share: dict[str, float] = field(default_factory=lambda: {
        "digital_product": 0.0,
        "print_on_demand": 0.55,
        "dropshipping": 0.6,
        "content_affiliate": 0.0,
        "service": 0.0,
    })


@dataclass
class RunConfig:
    # Seconds between ticks. 0 = run as fast as possible (simulation).
    # 3600 = one tick per hour (sensible for a months-long live run).
    tick_seconds: float = 0.0
    max_ticks: int = 0                 # 0 = run until stopped
    agent_act_every_ticks: int = 1
    concurrency: int = 4
    data_dir: str = "data"
    report_every_ticks: int = 7


@dataclass
class DashboardConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    # Set EVOLAB_DASHBOARD_PASSWORD in the environment to protect it.
    username: str = "admin"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    run: RunConfig = field(default_factory=RunConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)

    @property
    def data_path(self) -> Path:
        return Path(self.run.data_dir)

    def validate(self) -> None:
        lim, evo = self.limits, self.evolution
        problems = []
        if lim.initial_capital_per_agent * evo.population_size > lim.starting_pool_usd:
            problems.append("population_size * initial_capital_per_agent exceeds starting_pool_usd")
        if lim.max_single_action_usd > lim.max_capital_per_agent:
            problems.append("max_single_action_usd exceeds max_capital_per_agent")
        if not 0 < evo.elite_fraction < 1 or not 0 <= evo.cull_fraction < 1:
            problems.append("elite_fraction / cull_fraction must be fractions")
        if self.trading.backend not in ("sim", "alpaca_paper", "alpaca_live"):
            problems.append(f"unknown trading.backend {self.trading.backend!r}")
        if self.trading.backend == "alpaca_live":
            if not self.trading.confirm_real_money:
                problems.append("alpaca_live trades REAL money: set trading.confirm_real_money: true")
            if self.limits.starting_pool_usd > self.trading.max_live_capital_usd:
                problems.append("starting_pool_usd exceeds trading.max_live_capital_usd for live trading")
        if self.llm.provider not in ("mock", "anthropic"):
            problems.append(f"unknown llm.provider {self.llm.provider!r}")
        if problems:
            raise ValueError("Invalid config:\n  - " + "\n  - ".join(problems))


def _merge(dc: Any, data: dict) -> Any:
    for key, value in (data or {}).items():
        if not hasattr(dc, key):
            raise ValueError(f"Unknown config key: {type(dc).__name__}.{key}")
        current = getattr(dc, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(dc, key, value)
    return dc


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path:
        with open(path) as f:
            _merge(cfg, yaml.safe_load(f) or {})
    cfg.validate()
    return cfg
