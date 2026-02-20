# Research Digest Agent

An autonomous agent that ingests multiple text/HTML sources, extracts key claims, removes redundancy, and produces a structured evidence-backed research brief.

---

## Folder Structure

```
research_digest_agent/
├── main.py                          # CLI entry point
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── agent.py                     # Pipeline orchestrator
│   ├── ingestion.py                 # Fetch & clean source content
│   ├── extraction.py                # Claim extraction per source
│   ├── deduplication.py             # TF-IDF clustering & conflict detection
│   └── digest.py                    # Output file generators
├── inputs/
│   └── sample_html/                 # 5 sample sources + 1 empty (for testing)
│       ├── source_1_ai_regulation.html
│       ├── source_2_ai_healthcare.html
│       ├── source_3_ai_jobs.txt
│       ├── source_4_ai_ethics.txt
│       ├── source_5_ai_climate.txt
│       └── source_6_empty.txt
├── outputs/                         # Generated digest.md and sources.json
└── tests/
    ├── __init__.py
    └── test_agent.py
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Running the Agent

### From a local folder (sample inputs included):

```bash
python main.py \
  --folder inputs/sample_html \
  --topic "Artificial Intelligence: Key Debates" \
  --output-dir outputs
```

### From URLs:

```bash
python main.py \
  --urls https://example.com/article1 https://example.com/article2 \
  --topic "AI Regulation" \
  --output-dir outputs
```

### Optional flags:

| Flag | Default | Description |
|---|---|---|
| `--threshold` | `0.6` | Cosine similarity threshold for grouping (0.0–1.0) |
| `--output-dir` | `outputs` | Directory for digest.md and sources.json |
| `--topic` | `Research Summary` | Label for the digest header |

---

## Running Tests

```bash
python -m pytest tests/ -v
# or
python -m unittest discover tests -v
```

---

## How It Works: Step by Step

### 1. Content Ingestion (`src/ingestion.py`)

- **URL mode:** `requests.get()` fetches each URL with a custom User-Agent. HTML content is parsed by `BeautifulSoup` to strip navigation/footer noise before extracting plain text.
- **Folder mode:** Each `.txt` or `.html` file is read from disk. HTML files go through the same BeautifulSoup pipeline; plain text is cleaned directly.
- **Cleaning:** Multi-whitespace, zero-width characters, and non-printable bytes are collapsed/removed via regex.
- **Metadata stored:** `source_url`, `title` (from `<title>` or `<h1>`), `word_count`, `content_type` / `file_size`.
- **Failures handled:** Connection errors, timeouts, HTTP errors, missing files, and empty content all produce an `is_valid=False` SourceDocument with an `error_message`. The pipeline continues without crashing.
- **Source-level deduplication:** Before any further processing, documents whose cleaned text hashes (MD5) to the same value are dropped. Only the first occurrence is retained.

### 2. Claim Extraction (`src/extraction.py`)

Each valid document is split into sentences using a regex-based splitter (no NLP dependencies). Sentences are filtered by word count (8–80 words). A heuristic score is computed for each sentence:

- **Average IDF score** of its words (rare words signal importance).
- **Keyword bonus** for evidence-signalling words (`found`, `suggests`, `percent`, `research`, etc.).
- **Position bonus** for sentences in the first 30% of the document.

Scores are min-max normalised to [0, 1] and become each claim's **confidence score**. The top 7 sentences per document become claims. Each claim records a surrounding context snippet (~200 chars) from the original text as grounding evidence.

### 3. Deduplication & Grouping (`src/deduplication.py`)

TF-IDF vectors are built for all claims across all sources. Greedy single-linkage clustering assigns each claim to the most similar existing group if cosine similarity ≥ `threshold` (default 0.60); otherwise a new group is started.

- **Source tracking:** Each group records all source URLs that contributed a claim to it.
- **Conflict detection:** Within each group, the agent checks whether some claims contain negation words (`not`, `fail`, `never`, `dispute`, etc.) while others do not. If so, `has_conflict=True` is set and the group is flagged in the digest.
- Conflicting claims are **not merged or dropped** — both are preserved in the group's `all_claims` list with their original source attribution.

### 4. Output Generation (`src/digest.py`)

Two files are written to the output directory:

- **`digest.md`:** Sectioned Markdown with a table of contents, one `###` section per claim group, ASCII confidence bars, evidence snippets, source references, conflict warnings, and a table of skipped sources.
- **`sources.json`:** A JSON array where each entry corresponds to one source document and contains its metadata plus all extracted claims with their text, snippet, and confidence score.

---

## How Claims Are Grounded

Every claim is a verbatim sentence from the source document's cleaned text. The `snippet` field stores ~200 characters of surrounding context from the exact position in the source text where the sentence was found. Claims are never paraphrased or synthesised — they are selected sentences.

---

## How Deduplication / Grouping Works

1. Build TF-IDF vector for each claim sentence.
2. For each new claim, compute cosine similarity against each existing group's representative claim vector.
3. If the best similarity ≥ threshold → merge into that group.
4. Otherwise → create a new group.
5. The group's "theme" is the text of the highest-confidence claim in the group.

The threshold is configurable via `--threshold`. A lower value (e.g. 0.3) produces broader groups; a higher value (e.g. 0.8) keeps groups narrower and more numerous.

---

## One Limitation

The heuristic sentence scorer does not understand semantic meaning — it uses word frequency and keyword presence as proxies for importance. This means it may rank statistically unusual sentences (e.g. those with rare jargon) highly even if they are not genuinely important claims. A small language model or a transformer-based sentence embedder would produce more semantically faithful claim extraction and grouping.

---

## One Improvement With More Time

Replace the TF-IDF cosine similarity grouping with a lightweight sentence embedding model (e.g. `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace). This would produce far more accurate semantic clusters, better conflict detection, and more meaningful confidence scoring — while still running locally without an API key. The rest of the pipeline architecture would remain unchanged.

---

## Outputs

After running, two files are produced:

| File | Description |
|---|---|
| `outputs/digest.md` | Human-readable structured digest with themes, claims, confidence scores, evidence snippets, and conflict flags |
| `outputs/sources.json` | Machine-readable per-source metadata and claims |
