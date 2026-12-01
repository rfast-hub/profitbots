"""Publish kit: turns the products that performed best in the experiment into
ready-to-list packages for real storefronts (Etsy, Gumroad, Payhip, ...).

Listing on a real marketplace needs an identity-verified seller account and
acceptance of that platform's terms, so a person does the final upload. This
module does everything up to that point.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

from .config import Config
from .db import DB

AI_DISCLOSURE = ("Created with the help of AI tools and reviewed by the seller. "
                 "(Etsy and several other marketplaces require disclosing AI involvement.)")

# Physical channels need a supplier / print partner set up by the seller.
SETUP_NOTES = {
    "digital_product": "Upload the content as a PDF (print the .md to PDF, or paste into Canva/Google Docs).",
    "print_on_demand": "Create the design in Canva/Kittl from the spec, then publish via Printful or Printify.",
    "dropshipping": "Source the item from a vetted supplier first; check shipping times and product safety rules.",
    "content_affiliate": "Publish as a blog post/newsletter and add a clear affiliate disclosure at the top.",
    "service": "List on Fiverr/your site with the fixed scope below; deliver each order yourself.",
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "product"


def _tags(p: dict) -> list[str]:
    words = re.findall(r"[a-z]{3,}", f"{p['niche']} {p['title']}".lower())
    seen: list[str] = []
    for w in words:
        if w not in seen and w not in {"the", "and", "for", "with", "kit", "guide"}:
            seen.append(w)
    return seen[:13]  # Etsy allows 13 tags


def score(p: dict, tick: int) -> float:
    """Revenue per live tick, weighted by judged quality, so long-lived
    mediocre products don't outrank strong new ones."""
    age = max(1, tick - p["created_tick"])
    return (p["revenue"] / age) * (0.5 + p["quality"])


def export_winners(cfg: Config, db: DB, top: int = 10, min_units: int = 3) -> Path:
    tick = int(db.get_meta("tick", 0))
    products = db.query(
        "SELECT p.*, a.name AS agent_name FROM products p JOIN agents a ON a.id = p.agent_id "
        "WHERE p.status != 'rejected' AND p.units_sold >= ?", (min_units,))
    ranked = sorted(products, key=lambda p: score(p, tick), reverse=True)[:top]

    out = cfg.data_path / "publish_kit"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = []
    for rank, p in enumerate(ranked, 1):
        folder = out / f"{rank:02d}-{_slug(p['title'])}"
        folder.mkdir()
        tags = _tags(p)
        listing = (
            f"# {p['title']}\n\n"
            f"- **Channel:** {p['channel']}\n- **Niche:** {p['niche']}\n"
            f"- **Suggested price:** ${p['price']:.2f} (reviewer's fair price: ${p['fair_price']:.2f})\n"
            f"- **Tags:** {', '.join(tags)}\n"
            f"- **Experiment result:** {p['units_sold']} simulated sales, ${p['revenue']:.2f} simulated revenue, "
            f"quality {p['quality']:.2f}, appeal {p['appeal']:.2f}\n"
            f"- **Created by agent:** {p['agent_name']}\n\n"
            f"## Listing description\n\n{p['description']}\n\n{AI_DISCLOSURE}\n\n"
            f"## Setup\n\n{SETUP_NOTES.get(p['channel'], '')}\n\n"
            f"## Reviewer notes\n\n{p['judge_notes'] or '-'}\n\n"
            f"## Before you list\n\n"
            f"- [ ] Read the full content and fix anything wrong or generic\n"
            f"- [ ] Search the marketplace: is it still differentiated?\n"
            f"- [ ] Check no trademarks, brand names or copied material slipped in\n"
            f"- [ ] Add the AI disclosure where the platform asks for it\n"
        )
        (folder / "listing.md").write_text(listing)
        if p["content_path"] and Path(p["content_path"]).exists():
            shutil.copy(p["content_path"], folder / "content.md")
        rows.append({"rank": rank, "title": p["title"], "channel": p["channel"], "niche": p["niche"],
                     "price": f"{p['price']:.2f}", "tags": ",".join(tags), "sim_units": p["units_sold"],
                     "sim_revenue": f"{p['revenue']:.2f}", "quality": f"{p['quality']:.2f}",
                     "folder": folder.name})
    with open(out / "winners.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["rank"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "README.md").write_text(
        "# Publish kit\n\nThe best-performing products from the experiment, ready to list.\n"
        "Sales figures are from the simulated market: treat them as a ranking signal, not a forecast.\n\n"
        "Workflow: pick a folder -> work through the checklist in listing.md -> list it -> "
        "record real sales with `evolab record-sale` so the experiment learns from reality.\n\n"
        + json.dumps(rows, indent=2) + "\n")
    return out
