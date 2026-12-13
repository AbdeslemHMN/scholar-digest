# scholar-digest

A **100% local Python 3.12 CLI** that turns downloaded Google Scholar alert emails (`.eml` or `.html`) into structured, Obsidian-ready Markdown digests—enriching papers via **free keyless public APIs** and summarizing them with a local **Ollama** model (`qwen2.5:3b`).

Built specifically for **CPU-only machines (16 GB RAM)** with zero external API keys, bounded in-memory PDF extraction, and strict anti-hallucination prompting.

---

## Features

- **100% Local LLM Summarization**: Uses your local [Ollama](https://ollama.com/) server (`qwen2.5:3b` by default) with `num_ctx: 4096` and `temperature: 0.2` for fast, deterministic CPU inference.
- **Zero API Keys Required**: Enriches each paper through a 3-tier public fallback chain:
  1. **Semantic Scholar Graph API** (metadata, abstract, open-access PDF link, `1.1s` rate-limit aware)
  2. **arXiv Atom API** (preprint abstract & direct PDF fallback)
  3. **OpenAlex API** (journal abstracts & open-access PDFs when Semantic Scholar rate-limits unauthenticated requests)
- **CPU-Friendly Smart PDF Truncation**: Streams open-access PDFs in memory via **PyMuPDF**, strips trailing `References` / `Bibliography` sections, and keeps the **first 50%** (abstract, intro, methodology) + **last 50%** (experiments, results, limitations, conclusion) capped at `8,000` characters.
- **4 Structured Fields, Zero Guessing**: Extracts only:
  - **Main Idea**
  - **Data Used**
  - **Proof / Results**
  - **Gap / Limitations**

  If any detail is absent from the fetched text, the model explicitly outputs `"Not stated in <source_type>"` instead of guessing.
- **Obsidian-Friendly & Deduplicated**: Writes clean Markdown with YAML frontmatter (`date`, `source_file`, `paper_count`) and tracks processed titles in `data/seen.json` so repeat alerts never summarize the same paper twice.

---

## Pipeline Overview

```text
Google Scholar Alert (.eml / .html)
        │
        ▼
  [parser.py]      Unwraps Scholar redirect URLs, titles, authors/year & snippets
        │
        ▼
  [storage.py]     Filters out normalized titles already recorded in data/seen.json
        │
        ▼
  [fetcher.py]     Semantic Scholar ──► arXiv ──► OpenAlex ──► In-memory PyMuPDF
                   (Smart 50/50 truncation to 8,000 chars, references stripped)
        │
        ▼
  [summarizer.py]  Local Ollama (qwen2.5:3b, num_ctx=4096, temp=0.2) -> 4 bullets
        │
        ▼
  [formatter.py]   Obsidian Markdown + YAML frontmatter -> output/YYYY-MM-DD_<name>.md
```

---

## Project Structure

```text
scholar-digest/
├── pyproject.toml
├── README.md
├── .gitignore
├── data/
│   └── seen.json                  # Auto-created; tracks processed paper titles
├── output/                        # Auto-created; generated Markdown digests
├── src/
│   └── scholar_digest/
│       ├── __init__.py
│       ├── config.py              # Model name, Ollama URL, char/context limits
│       ├── parser.py              # .eml / .html Google Scholar alert parser
│       ├── fetcher.py             # Semantic Scholar + arXiv + OpenAlex + PDF extractor
│       ├── summarizer.py          # Local Ollama client + strict 4-field prompt
│       ├── storage.py             # seen.json deduplication logic
│       ├── formatter.py           # Markdown / Obsidian-ready digest builder
│       └── cli.py                 # Main CLI entry point (argparse + rich)
└── tests/
    ├── test_parser.py
    ├── test_fetcher.py
    ├── test_summarizer.py
    └── test_formatter_and_cli.py
```

---

## Prerequisites & Installation

### 1. Start Ollama & Pull `qwen2.5:3b`

Install [Ollama](https://ollama.com/), ensure the local server is running, and pull the default 3B model (~1.9 GB):

```bash
ollama serve
ollama pull qwen2.5:3b
```

### 2. Install `scholar-digest` (Python 3.12+)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Usage

1. Open any **Google Scholar Alert** email in your mail client (e.g., Gmail → `⋮` → **Download message**) to save it as an `.eml` file (or save the rendered email as `.html`).
2. Run a quick dry run first (parses the email and fetches abstracts/PDFs without calling Ollama or modifying `data/seen.json`):

```bash
scholar-digest alert.eml --dry-run
```

3. Generate the full digest with local Ollama:

```bash
scholar-digest alert.eml
```

By default, the digest is printed to the terminal and saved to `output/YYYY-MM-DD_<filename>.md`.

### CLI Options

```text
scholar-digest <path_to_eml_or_html> [--out OUTPUT_PATH] [--force] [--dry-run]
```

| Argument / Flag | Description |
| :--- | :--- |
| `<path_to_eml_or_html>` | Path to a downloaded Google Scholar alert (`.eml` or `.html`). |
| `--out PATH` | Custom output Markdown path (default: `output/YYYY-MM-DD_<filename>.md`). Can point directly into your Obsidian vault. |
| `--force` | Ignore `data/seen.json` and re-process all papers in the alert. |
| `--dry-run` | Parse email and enrich metadata/PDFs without calling Ollama or updating `data/seen.json`. |

**Example writing directly into an Obsidian vault:**

```bash
scholar-digest ~/Downloads/scholar_alert.eml --out ~/Obsidian/Research/Digests/2026-12-13-xai.md
```

---

## Example Output

```markdown
---
date: 2026-12-13
source_file: "sample_alert.eml"
paper_count: 2
---

# Scholar Digest — 2026-12-13

## 1. [Human activity recognition with a fine-tuned CLIP vision transformer and EfficientNet-B0 baseline](https://asr.nsps.org.ng/index.php/asr/article/download/645/277) (2026) `full_pdf`

*Authors: Aanjan Kumar, Midhunchakkaravarthy Janarthanan, Ganesh S. Khekare*

- **Main Idea:** Evaluates 15-class single-image human activity recognition using a fine-tuned CLIP ViT-B/16 model compared against a lightweight EfficientNet-B0 baseline under strict group-stratified splits.
- **Data Used:** 12,600 labelled RGB images grouped by perceptual-hash near-duplicate detection across training, validation, and test splits.
- **Proof / Results:** Fine-tuned CLIP ViT-B/16 reached 91.44% test accuracy (macro-F1 91.45%, AUC 99.55%), outperforming the EfficientNet-B0 baseline at 80.93% accuracy (4.03M parameters, 0.77 GFLOPs).
- **Gap / Limitations:** Evaluates generic activity benchmarks rather than clinical Alzheimer's patient cohorts and does not benchmark latency on edge hardware.

## 2. [Hybrid AI-Driven Diagnostic Model for Alzheimer's Disease: Uncovering Patterns in Functional PET Imaging](https://www.sciencedirect.com/science/article/pii/S0950705126021040) (2026) `abstract`

*Authors: Alberto Nogales, Elena García-Barriocanal, Alberto Ballesteros-Rodríguez, et al.*

- **Main Idea:** Proposes a hybrid ensemble of 3D Convolutional Neural Networks to analyze functional FDG-PET brain imaging for early Alzheimer's disease diagnosis.
- **Data Used:** Not stated in abstract.
- **Proof / Results:** Achieves 93.10% classification accuracy, showing that high, medium, and low intensity ranges each contribute roughly 30% of the ensemble's discriminative evidence.
- **Gap / Limitations:** Not stated in abstract.
```

Each paper heading includes a badge indicating how much source text was available to the LLM:
- `` `full_pdf` `` — Open-access PDF downloaded and smart-truncated (up to 8,000 chars).
- `` `abstract` `` — Full abstract retrieved from Semantic Scholar, arXiv, or OpenAlex.
- `` `snippet_only` `` — Fallback to the short snippet inside the Google Scholar email.

---

## Configuration

All runtime constants live in [`src/scholar_digest/config.py`](src/scholar_digest/config.py):

| Constant | Default | Purpose |
| :--- | :--- | :--- |
| `OLLAMA_URL` | `"http://localhost:11434/api/generate"` | Local Ollama HTTP generation endpoint |
| `MODEL_NAME` | `"qwen2.5:3b"` | Local Ollama model tag |
| `NUM_CTX` | `4096` | Ollama context window cap to keep RAM usage low |
| `MAX_TEXT_CHARS` | `8000` | Max extracted PDF/abstract characters sent per paper |
| `SEEN_FILE` | `Path("data/seen.json")` | Persistent deduplication store |
| `OUTPUT_DIR` | `Path("output")` | Default folder for generated Markdown digests |

---

## Testing

Run the full offline unit test suite with `pytest`:

```bash
pytest -v
```
