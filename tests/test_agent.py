"""
tests/test_agent.py

Minimum required tests:
  1. Empty / unreachable source handling
  2. Deduplication of duplicate content
  3. Preservation of conflicting claims

Additional tests cover ingestion, extraction, grouping, and digest generation.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion import (
    SourceDocument,
    fetch_url,
    read_local_file,
    deduplicate_sources,
    _clean_text,
)
from src.extraction import extract_claims, Claim
from src.deduplication import group_claims, _cosine_similarity, _may_conflict
from src.digest import generate_digest_md, generate_sources_json


# ─────────────────────────────────────────────────────────────────────────────
# Helper factories
# ─────────────────────────────────────────────────────────────────────────────

def _make_doc(source_url: str, text: str, valid: bool = True, error: str = None) -> SourceDocument:
    return SourceDocument(
        source_id=source_url[:8],
        source_url=source_url,
        title="Test Doc",
        raw_text=text,
        clean_text=text,
        word_count=len(text.split()),
        is_valid=valid,
        error_message=error,
    )


def _make_claim(claim_id: str, text: str, source_url: str = "http://example.com",
                confidence: float = 0.5) -> Claim:
    return Claim(
        claim_id=claim_id,
        source_id="src001",
        source_url=source_url,
        text=text,
        snippet=text,
        confidence=confidence,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. Empty / unreachable source handling
# ─────────────────────────────────────────────────────────────────────────────

class TestEmptyAndUnreachableSources(unittest.TestCase):

    def test_empty_local_file_is_marked_invalid(self):
        """An empty local file should produce an invalid SourceDocument."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w") as f:
            f.write("")
            tmp_path = f.name
        try:
            doc = read_local_file(tmp_path)
            self.assertFalse(doc.is_valid)
            self.assertIsNotNone(doc.error_message)
        finally:
            os.unlink(tmp_path)

    def test_nonexistent_file_is_marked_invalid(self):
        """A path that does not exist should produce an invalid SourceDocument."""
        doc = read_local_file("/tmp/does_not_exist_xyz123.txt")
        self.assertFalse(doc.is_valid)
        self.assertIn("not exist", doc.error_message.lower())

    def test_unreachable_url_is_marked_invalid(self):
        """A URL that raises a ConnectionError should produce an invalid SourceDocument."""
        import requests
        with patch("src.ingestion.requests.get",
                   side_effect=requests.exceptions.ConnectionError("unreachable")):
            doc = fetch_url("http://unreachable.invalid/page")
        self.assertFalse(doc.is_valid)
        self.assertIn("connection", doc.error_message.lower())

    def test_timeout_url_is_marked_invalid(self):
        """A URL that times out should produce an invalid SourceDocument."""
        import requests
        with patch("src.ingestion.requests.get",
                   side_effect=requests.exceptions.Timeout()):
            doc = fetch_url("http://timeout.invalid/page")
        self.assertFalse(doc.is_valid)
        self.assertIn("time", doc.error_message.lower())

    def test_extract_claims_from_invalid_doc_returns_empty(self):
        """Claim extraction on an invalid doc should return an empty list."""
        doc = _make_doc("http://bad.com", "", valid=False, error="Connection error")
        claims = extract_claims(doc)
        self.assertEqual(claims, [])

    def test_extract_claims_from_empty_text_returns_empty(self):
        """Claim extraction on a doc with whitespace-only text returns empty list."""
        doc = _make_doc("http://empty.com", "   \n\t  ")
        claims = extract_claims(doc)
        self.assertEqual(claims, [])


# ─────────────────────────────────────────────────────────────────────────────
# 2. Deduplication of duplicate content
# ─────────────────────────────────────────────────────────────────────────────

class TestDeduplication(unittest.TestCase):

    def test_exact_duplicate_sources_removed(self):
        """Two documents with identical text should be reduced to one."""
        text = "AI regulation is advancing rapidly across the globe in many countries."
        doc1 = _make_doc("http://site1.com", text)
        doc2 = _make_doc("http://site2.com", text)  # same content, different URL
        unique = deduplicate_sources([doc1, doc2])
        self.assertEqual(len(unique), 1)

    def test_different_sources_preserved(self):
        """Documents with different content should all be kept."""
        doc1 = _make_doc("http://a.com", "Artificial intelligence is reshaping the economy.")
        doc2 = _make_doc("http://b.com", "Climate change requires urgent global policy responses.")
        unique = deduplicate_sources([doc1, doc2])
        self.assertEqual(len(unique), 2)

    def test_near_duplicate_claims_grouped_together(self):
        """
        Two claims that are semantically near-identical should end up in the
        same group when the similarity threshold is low enough.
        """
        c1 = _make_claim("c1", "AI regulation is advancing rapidly in Europe and worldwide.")
        c2 = _make_claim("c2", "AI regulation is progressing quickly across Europe and the world.")
        groups = group_claims([c1, c2], similarity_threshold=0.1)
        # Both claims should be in the same group
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0].all_claims), 2)

    def test_dissimilar_claims_form_separate_groups(self):
        """Claims on completely different topics should not be grouped."""
        c1 = _make_claim("c1", "AI regulation frameworks in Europe are advancing with new legislation.")
        c2 = _make_claim("c2", "Water scarcity and drought threaten agricultural output in sub-Saharan Africa.")
        groups = group_claims([c1, c2], similarity_threshold=0.6)
        self.assertEqual(len(groups), 2)

    def test_group_tracks_multiple_sources(self):
        """A claim group should list all source URLs that contribute to it."""
        c1 = _make_claim("c1", "AI systems require large amounts of training data.", source_url="http://source1.com")
        c2 = _make_claim("c2", "Training AI models demands significant volumes of data.", source_url="http://source2.com")
        groups = group_claims([c1, c2], similarity_threshold=0.2)
        # Even if in different groups, each source URL must appear somewhere
        all_sources = {s for g in groups for s in g.supporting_sources}
        self.assertIn("http://source1.com", all_sources)
        self.assertIn("http://source2.com", all_sources)

    def test_cosine_similarity_identical_texts(self):
        """Cosine similarity of a vector with itself should be 1.0."""
        from src.deduplication import _build_tfidf_vectors
        c = _make_claim("c1", "The quick brown fox jumps over the lazy dog in the park.")
        vectors = _build_tfidf_vectors([c, c])
        sim = _cosine_similarity(vectors[0], vectors[1])
        self.assertAlmostEqual(sim, 1.0, places=5)

    def test_cosine_similarity_disjoint_texts(self):
        """Cosine similarity of completely disjoint vocabulary should be 0.0."""
        from src.deduplication import _build_tfidf_vectors
        c1 = _make_claim("c1", "xyz abc def ghi jkl mno pqr stu vwx yzz aaa bbb ccc ddd.")
        c2 = _make_claim("c2", "111 222 333 444 555 666 777 888 999 000 qqq rrr sss ttt.")
        vectors = _build_tfidf_vectors([c1, c2])
        sim = _cosine_similarity(vectors[0], vectors[1])
        self.assertEqual(sim, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Preservation of conflicting claims
# ─────────────────────────────────────────────────────────────────────────────

class TestConflictingClaimsPreservation(unittest.TestCase):

    def test_conflicting_claims_flagged_in_group(self):
        """
        If a group contains one claim asserting something and another negating it,
        the group's has_conflict flag should be True.
        """
        c1 = _make_claim(
            "c1",
            "AI regulation significantly benefits innovation and economic growth.",
            source_url="http://pro-ai.com",
        )
        c2 = _make_claim(
            "c2",
            "AI regulation does not benefit innovation and may harm economic growth.",
            source_url="http://anti-ai.com",
        )
        groups = group_claims([c1, c2], similarity_threshold=0.2)
        conflicting_groups = [g for g in groups if g.has_conflict]
        # At least one group should be flagged as conflicting
        self.assertGreater(len(conflicting_groups), 0)

    def test_conflicting_claims_both_preserved(self):
        """Both the affirming and negating claim texts must appear in the output."""
        c1 = _make_claim(
            "c1",
            "AI automation will create more jobs than it destroys over the next decade.",
            source_url="http://optimist.com",
        )
        c2 = _make_claim(
            "c2",
            "AI automation will not create more jobs; it will destroy existing employment.",
            source_url="http://pessimist.com",
        )
        groups = group_claims([c1, c2], similarity_threshold=0.2)
        all_claim_texts = {cl.text for g in groups for cl in g.all_claims}
        self.assertIn(c1.text, all_claim_texts)
        self.assertIn(c2.text, all_claim_texts)

    def test_may_conflict_detects_negation(self):
        """_may_conflict should detect negation-based conflicts."""
        c1 = _make_claim("c1", "AI systems are accurate and reliable in medical diagnosis contexts.")
        c2 = _make_claim("c2", "AI systems are not accurate and fail in medical diagnosis contexts.")
        self.assertTrue(_may_conflict(c1, c2))

    def test_may_conflict_no_false_positive_for_matching_claims(self):
        """_may_conflict should return False for two claims with the same stance."""
        c1 = _make_claim("c1", "AI regulation advances innovation and growth across economies.")
        c2 = _make_claim("c2", "AI regulation promotes innovation and economic development.")
        self.assertFalse(_may_conflict(c1, c2))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Ingestion unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestion(unittest.TestCase):

    def test_clean_text_collapses_whitespace(self):
        raw = "  Hello   \n\n  world  \t  here  "
        cleaned = _clean_text(raw)
        self.assertEqual(cleaned, "Hello world here")

    def test_read_valid_txt_file(self):
        content = "This is a test document about artificial intelligence research.\n" * 5
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w") as f:
            f.write(content)
            tmp = f.name
        try:
            doc = read_local_file(tmp)
            self.assertTrue(doc.is_valid)
            self.assertGreater(doc.word_count, 0)
        finally:
            os.unlink(tmp)

    def test_read_valid_html_file(self):
        html = "<html><head><title>Test</title></head><body><p>AI is transforming industries rapidly.</p></body></html>"
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as f:
            f.write(html)
            tmp = f.name
        try:
            doc = read_local_file(tmp)
            self.assertTrue(doc.is_valid)
            self.assertEqual(doc.title, "Test")
        finally:
            os.unlink(tmp)

    def test_fetch_url_success(self):
        """Successful fetch should return a valid SourceDocument."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "text/html"}
        mock_response.text = (
            "<html><head><title>Page</title></head><body>"
            "<p>AI research is advancing significantly in multiple domains globally.</p>"
            "</body></html>"
        )
        mock_response.raise_for_status = MagicMock()
        with patch("src.ingestion.requests.get", return_value=mock_response):
            doc = fetch_url("http://example.com/page")
        self.assertTrue(doc.is_valid)
        self.assertEqual(doc.title, "Page")

    def test_http_error_returns_invalid_doc(self):
        """An HTTP 404 should produce an invalid SourceDocument."""
        import requests as req
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = req.exceptions.HTTPError("404 Not Found")
        mock_response.headers = {"content-type": "text/html"}
        with patch("src.ingestion.requests.get", return_value=mock_response):
            doc = fetch_url("http://example.com/notfound")
        self.assertFalse(doc.is_valid)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Output generation tests
# ─────────────────────────────────────────────────────────────────────────────

class TestOutputGeneration(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def _sample_groups(self):
        c1 = _make_claim("c1", "AI regulation is advancing rapidly in Europe and worldwide.", confidence=0.8)
        c2 = _make_claim("c2", "Climate AI tools help optimise renewable energy production at scale.", confidence=0.6)
        from src.deduplication import ClaimGroup
        g1 = ClaimGroup(
            group_id="group_000", theme=c1.text,
            representative_claim=c1, all_claims=[c1],
            supporting_sources=[c1.source_url], has_conflict=False,
        )
        g2 = ClaimGroup(
            group_id="group_001", theme=c2.text,
            representative_claim=c2, all_claims=[c2],
            supporting_sources=[c2.source_url], has_conflict=False,
        )
        return [g1, g2]

    def test_digest_md_is_created(self):
        out = os.path.join(self.tmp_dir, "digest.md")
        generate_digest_md("Test Topic", self._sample_groups(), [], out)
        self.assertTrue(os.path.exists(out))
        content = Path(out).read_text()
        self.assertIn("# Research Digest: Test Topic", content)
        self.assertIn("Key Themes", content)

    def test_sources_json_is_valid_json(self):
        out = os.path.join(self.tmp_dir, "sources.json")
        doc = _make_doc("http://example.com", "Some content about AI regulation globally.")
        c = _make_claim("c1", "AI regulation is progressing globally across many jurisdictions.")
        generate_sources_json([doc], [c], out)
        self.assertTrue(os.path.exists(out))
        data = json.loads(Path(out).read_text())
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 1)

    def test_digest_md_includes_conflict_warning(self):
        out = os.path.join(self.tmp_dir, "digest.md")
        c1 = _make_claim("c1", "AI does not harm employment or displace workers significantly.", confidence=0.7)
        from src.deduplication import ClaimGroup
        g = ClaimGroup(
            group_id="group_000", theme=c1.text,
            representative_claim=c1, all_claims=[c1],
            supporting_sources=["http://a.com"], has_conflict=True,
        )
        generate_digest_md("Conflict Topic", [g], [], out)
        content = Path(out).read_text()
        self.assertIn("Conflicting viewpoints", content)

    def test_digest_md_includes_skipped_sources(self):
        out = os.path.join(self.tmp_dir, "digest.md")
        invalid = _make_doc("http://bad.com", "", valid=False, error="Connection error")
        generate_digest_md("Topic", [], [invalid], out)
        content = Path(out).read_text()
        self.assertIn("Skipped Sources", content)
        self.assertIn("http://bad.com", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
