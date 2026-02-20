"""
src/digest.py

Generates the two required output files:
  1. digest.md  – sectioned Markdown digest with source references
  2. sources.json – per-source claims and evidence
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List

from .ingestion import SourceDocument
from .extraction import Claim
from .deduplication import ClaimGroup

logger = logging.getLogger(__name__)


def _format_confidence_bar(score: float, width: int = 10) -> str:
    """Simple ASCII confidence bar, e.g. ████░░░░░░ 0.60"""
    filled = round(score * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"`{bar}` {score:.2f}"


def generate_digest_md(
    topic: str,
    groups: List[ClaimGroup],
    invalid_docs: List[SourceDocument],
    output_path: str,
) -> None:
    """Write the structured Markdown digest."""
    lines = []
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    lines.append(f"# Research Digest: {topic}")
    lines.append(f"\n> Generated on {now}  |  {len(groups)} theme(s) identified\n")
    lines.append("---\n")

    # Table of contents
    lines.append("## Table of Contents\n")
    for i, group in enumerate(groups, 1):
        anchor = group.theme[:60].lower().replace(" ", "-").replace("'", "")
        anchor = "".join(c for c in anchor if c.isalnum() or c == "-")
        lines.append(f"{i}. [{group.theme[:80]}](#{anchor})")
    lines.append("\n---\n")

    # Themes
    lines.append("## Key Themes\n")
    for i, group in enumerate(groups, 1):
        lines.append(f"### {i}. {group.theme[:120]}")
        lines.append("")

        if group.has_conflict:
            lines.append("> ⚠️ **Conflicting viewpoints detected** – see individual claims below.\n")

        lines.append(f"**Supporting sources ({len(group.supporting_sources)}):**")
        for src in group.supporting_sources:
            lines.append(f"- `{src}`")
        lines.append("")

        lines.append(f"**Claims ({len(group.all_claims)}):**\n")
        for claim in group.all_claims:
            conf_bar = _format_confidence_bar(claim.confidence)
            lines.append(f"- **Confidence:** {conf_bar}")
            lines.append(f"  - *Claim:* {claim.text}")
            lines.append(f"  - *Source:* `{claim.source_url}`")
            lines.append(f"  - *Evidence snippet:* > {claim.snippet[:300]}")
            lines.append("")

        lines.append("---\n")

    # Skipped sources
    if invalid_docs:
        lines.append("## ⚠️ Skipped Sources\n")
        lines.append("The following sources could not be processed:\n")
        for doc in invalid_docs:
            lines.append(f"- `{doc.source_url}` — {doc.error_message}")
        lines.append("")

    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"digest.md written to {output_path}")


def generate_sources_json(
    docs: List[SourceDocument],
    all_claims: List[Claim],
    output_path: str,
) -> None:
    """Write the per-source claims JSON file."""
    # Build a map: source_id -> list of claims
    from collections import defaultdict
    claims_by_source = defaultdict(list)
    for claim in all_claims:
        claims_by_source[claim.source_id].append(claim)

    output = []
    for doc in docs:
        source_claims = claims_by_source.get(doc.source_id, [])
        entry = {
            "source_id": doc.source_id,
            "source_url": doc.source_url,
            "title": doc.title,
            "word_count": doc.word_count,
            "is_valid": doc.is_valid,
            "error_message": doc.error_message,
            "metadata": doc.metadata,
            "claims": [
                {
                    "claim_id": c.claim_id,
                    "text": c.text,
                    "snippet": c.snippet,
                    "confidence": c.confidence,
                }
                for c in source_claims
            ],
        }
        output.append(entry)

    Path(output_path).write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"sources.json written to {output_path}")
