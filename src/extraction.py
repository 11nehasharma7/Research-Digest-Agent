"""
src/extraction.py

Extracts key claims / insights from each source document.
Each claim is grounded by a supporting snippet from the source text.

Strategy (no LLM required):
- Split document into sentences.
- Score each sentence by a combination of:
    * TF-IDF-style keyword frequency
    * Sentence position (earlier = more likely to be a claim)
    * Length filter (too short or too long are skipped)
- Top-N sentences become claims; their surrounding context becomes the snippet.
"""
import re
import math
import logging
from dataclasses import dataclass, field
from typing import List, Dict
from collections import Counter

from .ingestion import SourceDocument

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
MIN_SENTENCE_WORDS = 8
MAX_SENTENCE_WORDS = 80
TOP_N_CLAIMS = 7          # max claims per source
SNIPPET_CONTEXT_CHARS = 200  # characters around the claim sentence for the snippet
CONFIDENCE_BOOST_KEYWORDS = {
    "shows", "found", "suggests", "indicates", "reveals", "reported",
    "according", "study", "research", "data", "evidence", "percent",
    "million", "billion", "%", "increase", "decrease", "significant",
}

# ── Data classes ───────────────────────────────────────────────────────────────
@dataclass
class Claim:
    claim_id: str
    source_id: str
    source_url: str
    text: str           # the claim sentence
    snippet: str        # surrounding context for grounding
    confidence: float   # 0.0 – 1.0 heuristic score


# ── Helpers ────────────────────────────────────────────────────────────────────

def _sentence_split(text: str) -> List[str]:
    """Rough sentence splitter (avoids full NLP dependency)."""
    # Split on . ! ? followed by whitespace + capital letter
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [s.strip() for s in raw if s.strip()]


def _word_count(text: str) -> int:
    return len(text.split())


def _build_idf(sentences: List[str]) -> Dict[str, float]:
    """Compute inverse document frequency for word rarity weighting."""
    N = len(sentences)
    df: Counter = Counter()
    for sent in sentences:
        words = set(re.findall(r"\b[a-zA-Z]{3,}\b", sent.lower()))
        df.update(words)
    idf = {w: math.log(N / (1 + freq)) for w, freq in df.items()}
    return idf


def _score_sentence(sentence: str, idf: Dict[str, float], position: int, total: int) -> float:
    """
    Heuristic score for a sentence.
    Components:
      - Average IDF of its words  (rare words = important)
      - Presence of confidence-boosting keywords
      - Position bonus (first 30% of doc gets a bump)
    """
    words = re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower())
    if not words:
        return 0.0

    avg_idf = sum(idf.get(w, 0.0) for w in words) / len(words)

    keyword_bonus = sum(1 for w in words if w in CONFIDENCE_BOOST_KEYWORDS) * 0.15

    position_bonus = 0.2 if position / max(total, 1) < 0.30 else 0.0

    raw_score = avg_idf + keyword_bonus + position_bonus
    return raw_score


def _normalise_scores(scores: List[float]) -> List[float]:
    """Min-max normalise to [0, 1]."""
    mn, mx = min(scores), max(scores)
    if mx == mn:
        return [0.5] * len(scores)
    return [(s - mn) / (mx - mn) for s in scores]


def _get_snippet(full_text: str, sentence: str) -> str:
    """Extract a surrounding snippet for grounding evidence."""
    idx = full_text.find(sentence)
    if idx == -1:
        return sentence
    start = max(0, idx - SNIPPET_CONTEXT_CHARS // 2)
    end = min(len(full_text), idx + len(sentence) + SNIPPET_CONTEXT_CHARS // 2)
    snippet = full_text[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(full_text):
        snippet = snippet + "…"
    return snippet


# ── Public API ─────────────────────────────────────────────────────────────────

def extract_claims(doc: SourceDocument) -> List[Claim]:
    """
    Extract top claims from a SourceDocument.
    Returns an empty list if the document is invalid or too short.
    """
    if not doc.is_valid or not doc.clean_text.strip():
        logger.info(f"[SKIP] Skipping claim extraction for invalid/empty doc: {doc.source_url}")
        return []

    sentences = _sentence_split(doc.clean_text)
    # Filter by length
    sentences = [
        s for s in sentences
        if MIN_SENTENCE_WORDS <= _word_count(s) <= MAX_SENTENCE_WORDS
    ]

    if not sentences:
        logger.info(f"[SKIP] No suitable sentences in: {doc.source_url}")
        return []

    idf = _build_idf(sentences)
    total = len(sentences)

    scores = [
        _score_sentence(s, idf, i, total)
        for i, s in enumerate(sentences)
    ]
    norm_scores = _normalise_scores(scores)

    # Rank and pick top-N, preserving original order
    ranked = sorted(range(total), key=lambda i: norm_scores[i], reverse=True)
    top_indices = sorted(ranked[:TOP_N_CLAIMS])

    claims: List[Claim] = []
    for rank, idx in enumerate(top_indices):
        sentence = sentences[idx]
        snippet = _get_snippet(doc.clean_text, sentence)
        claim_id = f"{doc.source_id}_c{rank:02d}"
        claims.append(
            Claim(
                claim_id=claim_id,
                source_id=doc.source_id,
                source_url=doc.source_url,
                text=sentence,
                snippet=snippet,
                confidence=round(norm_scores[idx], 3),
            )
        )

    logger.info(f"Extracted {len(claims)} claims from: {doc.source_url}")
    return claims
