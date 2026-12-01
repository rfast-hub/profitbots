"""Agent genomes: the heritable traits that selection acts on.

Numeric traits mutate with Gaussian noise. The free-text `strategy` is the
creative part: when an LLM is available it is rewritten by Claude into a new
variation (see Evolution._llm_mutate), otherwise it is recombined from seeds.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

ARCHETYPES = [
    "digital_product",     # ebooks, templates, planners, prompt packs, courses
    "print_on_demand",     # designs on shirts, mugs, posters
    "dropshipping",        # curated physical products from suppliers
    "content_affiliate",   # honest review / guide sites with disclosed links
    "service",             # productised services (e.g. resume rewrite)
    "trader",              # trades the allowed symbols
    "hybrid",              # mixes channels
]

PRICE_POSITIONING = ["budget", "mid", "premium"]

STRATEGY_SEEDS = [
    "Find underserved hobby niches and sell beautifully designed, highly specific templates.",
    "Ride seasonal trends: launch timely products a few weeks before holidays and events.",
    "Bundle several small digital products into a premium kit at a higher price.",
    "Build a tight brand around one passionate community and keep shipping for it.",
    "Run many cheap experiments, kill losers fast, and double ad spend on winners.",
    "Write genuinely useful buyer's guides with disclosed affiliate links in a narrow category.",
    "Sell funny, specific print-on-demand designs for professions (nurses, coders, teachers).",
    "Momentum trading on large-cap ETFs with strict stop-losses and small position sizes.",
    "Mean-reversion trading: buy sharp dips in index ETFs, sell on recovery.",
    "Offer a productised service with fixed scope and fixed price, delivered with AI help.",
    "Curate giftable dropshipped products with strong photos and premium positioning.",
    "Teach a skill: sell a compact, practical mini-course or workbook for beginners.",
    "Spot gaps in what competitors sell and build the missing product.",
    "Diversify: keep a small trading book while building a digital product line.",
]


@dataclass
class Genome:
    archetype: str
    strategy: str
    risk: float                 # 0 = cautious, 1 = aggressive
    marketing_intensity: float  # share of budget pushed into ads
    exploration: float          # appetite for new products vs refining old ones
    price_positioning: str
    persona: str = "pragmatic founder"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Genome":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def describe(self) -> str:
        return (
            f"Archetype: {self.archetype}\n"
            f"Strategy: {self.strategy}\n"
            f"Risk appetite: {self.risk:.2f} (0 cautious .. 1 aggressive)\n"
            f"Marketing intensity: {self.marketing_intensity:.2f}\n"
            f"Exploration: {self.exploration:.2f} (0 refine what works .. 1 try new things)\n"
            f"Price positioning: {self.price_positioning}\n"
            f"Persona: {self.persona}"
        )


PERSONAS = [
    "pragmatic founder", "meticulous analyst", "bold growth hacker", "patient craftsman",
    "contrarian investor", "trend scout", "customer-obsessed designer", "frugal operator",
]


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def random_genome(rng: random.Random) -> Genome:
    return Genome(
        archetype=rng.choice(ARCHETYPES),
        strategy=rng.choice(STRATEGY_SEEDS),
        risk=round(rng.random(), 3),
        marketing_intensity=round(rng.random(), 3),
        exploration=round(rng.random(), 3),
        price_positioning=rng.choice(PRICE_POSITIONING),
        persona=rng.choice(PERSONAS),
    )


def mutate(g: Genome, rng: random.Random, rate: float = 0.15) -> Genome:
    """Small random changes. Archetype and positioning occasionally jump."""
    return Genome(
        archetype=rng.choice(ARCHETYPES) if rng.random() < 0.1 else g.archetype,
        strategy=g.strategy if rng.random() > 0.15 else rng.choice(STRATEGY_SEEDS),
        risk=round(_clip(g.risk + rng.gauss(0, rate)), 3),
        marketing_intensity=round(_clip(g.marketing_intensity + rng.gauss(0, rate)), 3),
        exploration=round(_clip(g.exploration + rng.gauss(0, rate)), 3),
        price_positioning=(rng.choice(PRICE_POSITIONING) if rng.random() < 0.1
                           else g.price_positioning),
        persona=rng.choice(PERSONAS) if rng.random() < 0.1 else g.persona,
    )


def crossover(a: Genome, b: Genome, rng: random.Random) -> Genome:
    pick = lambda x, y: x if rng.random() < 0.5 else y  # noqa: E731
    return Genome(
        archetype=pick(a.archetype, b.archetype),
        strategy=pick(a.strategy, b.strategy),
        risk=round((a.risk + b.risk) / 2, 3),
        marketing_intensity=pick(a.marketing_intensity, b.marketing_intensity),
        exploration=pick(a.exploration, b.exploration),
        price_positioning=pick(a.price_positioning, b.price_positioning),
        persona=pick(a.persona, b.persona),
    )
