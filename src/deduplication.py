"""
src/deduplication.py

Groups semantically similar claims together and removes near-duplicates.
Tracks which sources support each claim group.

Approach (no external ML required):
- Build TF-IDF vectors for each claim sentence.
- Compute cosine similarity between every pair.
- Use a greedy single-linkage clustering: the first unassigned claim
  starts a new group; subsequent claims are merged into the most similar
  existing group if similarity >= threshold.
- Claims from different sources with conflicting stances are kept as
  separate entries within the group and flagged as conflicting.
"""
import re
import math
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple
from collections import defaultdict

from .extraction import Claim

logger = logging.getLogger(__name__)


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class ClaimGroup:
    group_id: str
    theme: str                    # the representative claim text
    representative_claim: Claim   # highest-confidence claim in the group
    all_claims: List[Claim] = field(default_factory=list)
    supporting_sources: List[str] = field(default_factory=list)  # source URLs
    has_conflict: bool = False    # True if conflicting viewpoints detected


# ── TF-IDF helpers ─────────────────────────────────────────────────────────────

def _tokenise(text: str) -> List[str]:
    return re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())


def _tf(tokens: List[str]) -> Dict[str, float]:
    total = len(tokens)
    counts: Dict[str, int] = defaultdict(int)
    for t in tokens:
        counts[t] += 1
    return {w: c / total for w, c in counts.items()}


def _build_tfidf_vectors(claims: List[Claim]) -> List[Dict[str, float]]:
    """Build TF-IDF vector for each claim."""
    token_lists = [_tokenise(c.text) for c in claims]
    N = len(claims)

    # Document frequency
    df: Dict[str, int] = defaultdict(int)
    for tokens in token_lists:
        for word in set(tokens):
            df[word] += 1

    idf = {w: math.log((1 + N) / (1 + freq)) + 1 for w, freq in df.items()}

    vectors = []
    for tokens in token_lists:
        tf = _tf(tokens)
        vec = {w: tf[w] * idf.get(w, 1.0) for w in tf}
        vectors.append(vec)
    return vectors


def _cosine_similarity(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    """Compute cosine similarity between two sparse TF-IDF vectors."""
    common = set(v1) & set(v2)
    if not common:
        return 0.0
    dot = sum(v1[w] * v2[w] for w in common)
    mag1 = math.sqrt(sum(x * x for x in v1.values()))
    mag2 = math.sqrt(sum(x * x for x in v2.values()))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)


NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "without", "lack",
                  "fail", "fails", "failed", "unlike", "contrary", "dispute",
                  "disputed", "disagree", "incorrect", "wrong", "false"}


def _may_conflict(c1: Claim, c2: Claim) -> bool:
    """
    Heuristic: if one claim contains negation words and the other doesn't
    (or vice-versa), they may represent conflicting viewpoints.
    """
    words1 = set(_tokenise(c1.text))
    words2 = set(_tokenise(c2.text))
    neg1 = bool(words1 & NEGATION_WORDS)
    neg2 = bool(words2 & NEGATION_WORDS)
    return neg1 != neg2


# ── Grouping ───────────────────────────────────────────────────────────────────

def group_claims(claims: List[Claim], similarity_threshold: float = 0.60) -> List[ClaimGroup]:
    """
    Cluster claims by semantic similarity.
    Returns a list of ClaimGroups, each with a representative claim and
    all supporting source URLs.
    """
    if not claims:
        return []

    vectors = _build_tfidf_vectors(claims)

    # groups[i] = list of indices belonging to group i
    group_assignments: List[int] = [-1] * len(claims)
    group_reps: List[int] = []       # index of representative claim per group

    for i, (claim, vec) in enumerate(zip(claims, vectors)):
        best_group = -1
        best_sim = similarity_threshold  # must beat the threshold

        for g_idx, rep_idx in enumerate(group_reps):
            sim = _cosine_similarity(vec, vectors[rep_idx])
            if sim > best_sim:
                best_sim = sim
                best_group = g_idx

        if best_group == -1:
            # Start a new group
            group_reps.append(i)
            best_group = len(group_reps) - 1

        group_assignments[i] = best_group

    # Build ClaimGroup objects
    groups_map: Dict[int, List[int]] = defaultdict(list)
    for claim_idx, g_idx in enumerate(group_assignments):
        groups_map[g_idx].append(claim_idx)

    result: List[ClaimGroup] = []
    for g_idx in sorted(groups_map.keys()):
        indices = groups_map[g_idx]
        group_claims_list = [claims[i] for i in indices]

        # Pick representative = highest confidence
        rep = max(group_claims_list, key=lambda c: c.confidence)

        supporting_sources = list({c.source_url for c in group_claims_list})

        # Detect conflicts within group
        has_conflict = False
        for ci in range(len(group_claims_list)):
            for cj in range(ci + 1, len(group_claims_list)):
                if _may_conflict(group_claims_list[ci], group_claims_list[cj]):
                    has_conflict = True
                    break
            if has_conflict:
                break

        group = ClaimGroup(
            group_id=f"group_{g_idx:03d}",
            theme=rep.text,
            representative_claim=rep,
            all_claims=group_claims_list,
            supporting_sources=supporting_sources,
            has_conflict=has_conflict,
        )
        result.append(group)

    logger.info(f"Grouped {len(claims)} claims into {len(result)} groups (threshold={similarity_threshold})")
    return result
