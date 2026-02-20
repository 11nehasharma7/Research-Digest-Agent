"""
src/ingestion.py

Handles fetching and reading content from URLs or local files.
Cleans and normalises raw text, and extracts basic metadata.
"""
import os
import re
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


@dataclass
class SourceDocument:
    """Represents a single ingested source document."""
    source_id: str          # unique hash-based ID
    source_url: str         # URL or file path used as the identifier
    title: str
    raw_text: str
    clean_text: str
    word_count: int
    is_valid: bool = True
    error_message: Optional[str] = None
    metadata: dict = field(default_factory=dict)


def _make_id(source: str) -> str:
    """Generate a short unique ID from the source string."""
    return hashlib.md5(source.encode()).hexdigest()[:8]


def _clean_text(text: str) -> str:
    """Normalize whitespace and remove boilerplate noise."""
    # Collapse multiple whitespace/newlines
    text = re.sub(r"\s+", " ", text)
    # Remove zero-width and non-printable characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text.strip()


def _extract_title_from_html(soup: BeautifulSoup) -> str:
    """Try to get a meaningful title from HTML."""
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    return "Untitled"


def _html_to_text(html: str) -> tuple[str, str]:
    """Return (title, clean_text) from raw HTML."""
    soup = BeautifulSoup(html, "html.parser")
    # Remove script/style tags
    for tag in soup(["script", "style", "nav", "footer", "aside"]):
        tag.decompose()
    title = _extract_title_from_html(soup)
    text = soup.get_text(separator=" ")
    return title, _clean_text(text)


def fetch_url(url: str, timeout: int = 15) -> SourceDocument:
    """Fetch a URL and return a SourceDocument."""
    source_id = _make_id(url)
    try:
        headers = {"User-Agent": "ResearchDigestAgent/1.0"}
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")

        if "html" in content_type:
            title, clean_text = _html_to_text(response.text)
        else:
            title = url.split("/")[-1] or "Untitled"
            clean_text = _clean_text(response.text)

        if not clean_text:
            return SourceDocument(
                source_id=source_id,
                source_url=url,
                title=title,
                raw_text="",
                clean_text="",
                word_count=0,
                is_valid=False,
                error_message="Page returned empty content.",
            )

        return SourceDocument(
            source_id=source_id,
            source_url=url,
            title=title,
            raw_text=response.text,
            clean_text=clean_text,
            word_count=len(clean_text.split()),
            metadata={"content_type": content_type, "status_code": response.status_code},
        )

    except requests.exceptions.ConnectionError as e:
        logger.warning(f"[SKIP] Cannot reach {url}: {e}")
        return SourceDocument(
            source_id=source_id, source_url=url, title="", raw_text="",
            clean_text="", word_count=0, is_valid=False,
            error_message=f"Connection error: {e}",
        )
    except requests.exceptions.Timeout:
        logger.warning(f"[SKIP] Timeout fetching {url}")
        return SourceDocument(
            source_id=source_id, source_url=url, title="", raw_text="",
            clean_text="", word_count=0, is_valid=False,
            error_message="Request timed out.",
        )
    except requests.exceptions.HTTPError as e:
        logger.warning(f"[SKIP] HTTP error {e} for {url}")
        return SourceDocument(
            source_id=source_id, source_url=url, title="", raw_text="",
            clean_text="", word_count=0, is_valid=False,
            error_message=f"HTTP error: {e}",
        )
    except Exception as e:
        logger.error(f"[SKIP] Unexpected error for {url}: {e}")
        return SourceDocument(
            source_id=source_id, source_url=url, title="", raw_text="",
            clean_text="", word_count=0, is_valid=False,
            error_message=str(e),
        )


def read_local_file(filepath: str) -> SourceDocument:
    """Read a local .txt or .html file and return a SourceDocument."""
    path = Path(filepath)
    source_id = _make_id(str(path.resolve()))

    if not path.exists():
        return SourceDocument(
            source_id=source_id, source_url=str(path), title="", raw_text="",
            clean_text="", word_count=0, is_valid=False,
            error_message="File does not exist.",
        )

    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return SourceDocument(
            source_id=source_id, source_url=str(path), title="", raw_text="",
            clean_text="", word_count=0, is_valid=False,
            error_message=f"Read error: {e}",
        )

    suffix = path.suffix.lower()
    if suffix in (".html", ".htm"):
        title, clean_text = _html_to_text(raw)
    else:
        title = path.stem.replace("_", " ").title()
        clean_text = _clean_text(raw)

    if not clean_text.strip():
        return SourceDocument(
            source_id=source_id, source_url=str(path), title=title,
            raw_text=raw, clean_text="", word_count=0, is_valid=False,
            error_message="File content is empty after cleaning.",
        )

    return SourceDocument(
        source_id=source_id,
        source_url=str(path),
        title=title,
        raw_text=raw,
        clean_text=clean_text,
        word_count=len(clean_text.split()),
        metadata={"file_size_bytes": path.stat().st_size},
    )


def load_from_folder(folder_path: str) -> List[SourceDocument]:
    """Load all .txt and .html files from a directory."""
    folder = Path(folder_path)
    if not folder.is_dir():
        logger.error(f"Folder not found: {folder_path}")
        return []

    files = [f for f in folder.iterdir() if f.suffix.lower() in (".txt", ".html", ".htm")]
    if not files:
        logger.warning(f"No .txt or .html files found in {folder_path}")
        return []

    docs = [read_local_file(str(f)) for f in sorted(files)]
    logger.info(f"Loaded {len(docs)} files from {folder_path}")
    return docs


def deduplicate_sources(docs: List[SourceDocument]) -> List[SourceDocument]:
    """Remove documents whose clean_text is an exact duplicate of a prior document."""
    seen_hashes = set()
    unique = []
    for doc in docs:
        content_hash = hashlib.md5(doc.clean_text.encode()).hexdigest()
        if content_hash in seen_hashes:
            logger.info(f"[SKIP] Duplicate source skipped: {doc.source_url}")
            continue
        seen_hashes.add(content_hash)
        unique.append(doc)
    return unique
