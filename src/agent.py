"""
src/agent.py

Orchestrates the full pipeline:
  1. Ingest sources (URLs or local files)
  2. Deduplicate identical sources
  3. Extract claims per source
  4. Group/deduplicate claims across sources
  5. Generate outputs (digest.md + sources.json)
"""
import logging
import os
from pathlib import Path
from typing import List, Optional

from .ingestion import (
    SourceDocument,
    fetch_url,
    load_from_folder,
    deduplicate_sources,
)
from .extraction import Claim, extract_claims
from .deduplication import ClaimGroup, group_claims
from .digest import generate_digest_md, generate_sources_json

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)

MIN_SOURCES = 5


class ResearchDigestAgent:
    """
    High-level agent that wires together ingestion → extraction →
    deduplication → digest generation.
    """

    def __init__(
        self,
        topic: str = "Research Summary",
        output_dir: str = "outputs",
        similarity_threshold: float = 0.60,
    ):
        self.topic = topic
        self.output_dir = Path(output_dir)
        self.similarity_threshold = similarity_threshold
        self._docs: List[SourceDocument] = []

        # Create output directory if it doesn't exist
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Loading ─────────────────────────────────────────────────────────────

    def load_from_urls(self, urls: List[str]) -> None:
        """Fetch documents from a list of URLs."""
        logger.info(f"Fetching {len(urls)} URL(s)…")
        docs = [fetch_url(url) for url in urls]
        self._docs = deduplicate_sources(docs)
        self._warn_if_insufficient()

    def load_from_folder(self, folder_path: str) -> None:
        """Read documents from a local folder."""
        logger.info(f"Reading files from: {folder_path}")
        docs = load_from_folder(folder_path)
        self._docs = deduplicate_sources(docs)
        self._warn_if_insufficient()

    def _warn_if_insufficient(self) -> None:
        valid = sum(1 for d in self._docs if d.is_valid)
        if valid < MIN_SOURCES:
            logger.warning(
                f"Only {valid} valid source(s) available. "
                f"Assignment requires at least {MIN_SOURCES}."
            )

    # ── Pipeline ────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Execute the full pipeline and write outputs."""
        if not self._docs:
            logger.error("No documents loaded. Call load_from_urls() or load_from_folder() first.")
            return

        # Step 1: Separate valid vs invalid
        valid_docs = [d for d in self._docs if d.is_valid]
        invalid_docs = [d for d in self._docs if not d.is_valid]

        logger.info(
            f"Processing {len(valid_docs)} valid source(s), "
            f"{len(invalid_docs)} skipped."
        )

        # Step 2: Extract claims
        all_claims: List[Claim] = []
        for doc in valid_docs:
            claims = extract_claims(doc)
            all_claims.extend(claims)

        logger.info(f"Total claims extracted: {len(all_claims)}")

        if not all_claims:
            logger.warning("No claims could be extracted from any source.")

        # Step 3: Group / deduplicate claims
        groups: List[ClaimGroup] = group_claims(
            all_claims, similarity_threshold=self.similarity_threshold
        )

        # Step 4: Write outputs
        digest_path = str(self.output_dir / "digest.md")
        sources_path = str(self.output_dir / "sources.json")

        generate_digest_md(
            topic=self.topic,
            groups=groups,
            invalid_docs=invalid_docs,
            output_path=digest_path,
        )
        generate_sources_json(
            docs=self._docs,   # include invalid for completeness
            all_claims=all_claims,
            output_path=sources_path,
        )

        logger.info("Pipeline complete.")
        self._print_summary(groups, invalid_docs)

    # ── Summary ─────────────────────────────────────────────────────────────

    def _print_summary(
        self,
        groups: List[ClaimGroup],
        invalid_docs: List[SourceDocument],
    ) -> None:
        print("\n" + "=" * 60)
        print(f"  Research Digest — {self.topic}")
        print("=" * 60)
        print(f"  Valid sources processed : {len([d for d in self._docs if d.is_valid])}")
        print(f"  Sources skipped         : {len(invalid_docs)}")
        print(f"  Claim groups            : {len(groups)}")
        print(f"  Conflict groups         : {sum(1 for g in groups if g.has_conflict)}")
        print("=" * 60)
