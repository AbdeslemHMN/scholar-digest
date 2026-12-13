import re
import requests

from scholar_digest.config import MODEL_NAME, NUM_CTX, OLLAMA_URL
from scholar_digest.fetcher import EnrichedPaper

OLLAMA_TIMEOUT = 180  # Generous timeout for CPU-only inference on up to 8,000 chars

_MAIN_IDEA_BULLET_RE = re.compile(r"^\s*[-*]\s*\*\*Main Idea:?\*\*", re.IGNORECASE | re.MULTILINE)


def build_prompt(paper: EnrichedPaper) -> str:
    """Build a strict 4-field extraction prompt tailored for qwen2.5:3b."""
    missing_phrase = f"Not stated in {paper.source_type}"
    provided_text = paper.context_text.strip() or missing_phrase

    return (
        "You are a precise scientific research assistant. Read the provided paper text "
        "and extract ONLY the 4 fields below in Markdown bullets.\n\n"
        "Strict rules:\n"
        "1. Output ONLY the 4 Markdown bullet points below—no introduction, no heading, and no closing remarks.\n"
        "2. Use ONLY facts explicitly present in the provided text. Never guess or rely on external knowledge.\n"
        f'3. If a detail is missing from the provided text, write "{missing_phrase}" instead of guessing.\n\n'
        "Required output format:\n"
        "- **Main Idea:** 1–2 sentences on the core contribution.\n"
        f'- **Data Used:** exact datasets, benchmarks, or sample sizes (or "{missing_phrase}").\n'
        f'- **Proof / Results:** key metrics, baselines beaten, or theoretical proof (or "{missing_phrase}").\n'
        f'- **Gap / Limitations:** what the authors failed to solve or left for future work (or "{missing_phrase}").\n\n'
        f"Paper Title: {paper.title}\n"
        f"Source Type: {paper.source_type}\n"
        "Provided Text:\n"
        "---\n"
        f"{provided_text}\n"
        "---\n"
    )


def _clean_summary_output(raw_text: str, source_type: str) -> str:
    """Strip any conversational preamble and normalize bullet markers."""
    cleaned = raw_text.strip()
    if not cleaned:
        missing = f"Not stated in {source_type}"
        return (
            f"- **Main Idea:** {missing}\n"
            f"- **Data Used:** {missing}\n"
            f"- **Proof / Results:** {missing}\n"
            f"- **Gap / Limitations:** {missing}"
        )

    match = _MAIN_IDEA_BULLET_RE.search(cleaned)
    if match:
        cleaned = cleaned[match.start() :].strip()

    # Normalize leading `* **` bullets to `- **` for consistent Markdown styling
    lines: list[str] = []
    for line in cleaned.splitlines():
        normalized_line = re.sub(r"^\s*\*\s+(\*\*)", r"- \1", line)
        lines.append(normalized_line)

    return "\n".join(lines).strip()


def summarize_paper(
    paper: EnrichedPaper,
    model: str = MODEL_NAME,
    ollama_url: str = OLLAMA_URL,
    timeout: int = OLLAMA_TIMEOUT,
) -> str:
    """Summarize an EnrichedPaper into 4 structured Markdown bullets via local Ollama."""
    payload = {
        "model": model,
        "prompt": build_prompt(paper),
        "stream": False,
        "options": {
            "num_ctx": NUM_CTX,
            "temperature": 0.2,
        },
    }

    try:
        resp = requests.post(ollama_url, json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            f"Cannot connect to local Ollama server at {ollama_url}. "
            f"Please ensure Ollama is running (`ollama serve`) and the model is pulled "
            f"(`ollama pull {model}`)."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise TimeoutError(
            f"Local Ollama request timed out after {timeout}s while summarizing '{paper.title}'."
        ) from exc

    if resp.status_code == 404:
        error_detail = ""
        try:
            error_detail = resp.json().get("error", "")
        except ValueError:
            error_detail = resp.text.strip()
        raise RuntimeError(
            f"Ollama returned 404 ({error_detail or 'endpoint or model not found'}). "
            f"Make sure model '{model}' is installed via `ollama pull {model}`."
        )

    try:
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("Ollama returned invalid JSON.") from exc

    raw_response = str(data.get("response") or "")
    return _clean_summary_output(raw_response, paper.source_type)
