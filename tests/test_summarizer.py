from unittest.mock import MagicMock, patch

import pytest
import requests

from scholar_digest.config import MODEL_NAME, NUM_CTX, OLLAMA_URL
from scholar_digest.fetcher import EnrichedPaper
from scholar_digest.summarizer import build_prompt, summarize_paper


def _sample_paper(source_type: str = "abstract") -> EnrichedPaper:
    return EnrichedPaper(
        title="Quantized Reasoning on Consumer CPUs",
        url="https://arxiv.org/abs/2605.11111",
        snippet="Short alert snippet.",
        year=2026,
        authors=["Ada Lovelace", "Alan Turing"],
        abstract="We evaluate 3B quantized models on GSM8K and MMLU.",
        context_text="We evaluate 3B quantized models on GSM8K and MMLU, achieving 71.4% accuracy.",
        source_type=source_type,  # type: ignore[arg-type]
    )


def test_build_prompt_includes_four_fields_and_source_type_fallback() -> None:
    paper = _sample_paper(source_type="snippet_only")
    prompt = build_prompt(paper)

    assert "- **Main Idea:**" in prompt
    assert "- **Data Used:**" in prompt
    assert "- **Proof / Results:**" in prompt
    assert "- **Gap / Limitations:**" in prompt
    assert "Not stated in snippet_only" in prompt
    assert paper.title in prompt


@patch("scholar_digest.summarizer.requests.post")
def test_summarize_paper_sends_expected_payload_and_cleans_output(mock_post: MagicMock) -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "response": (
            "Sure! Here is the summary:\n\n"
            "* **Main Idea:** Evaluates 3B quantized language models for efficient CPU reasoning.\n"
            "* **Data Used:** GSM8K and MMLU benchmarks.\n"
            "* **Proof / Results:** Achieves 71.4% accuracy on GSM8K.\n"
            "* **Gap / Limitations:** Not stated in abstract.\n"
        )
    }
    mock_post.return_value = mock_resp

    paper = _sample_paper(source_type="abstract")
    summary = summarize_paper(paper)

    mock_post.assert_called_once()
    called_url = mock_post.call_args.args[0]
    called_json = mock_post.call_args.kwargs["json"]

    assert called_url == OLLAMA_URL
    assert called_json["model"] == MODEL_NAME
    assert called_json["stream"] is False
    assert called_json["options"] == {"num_ctx": NUM_CTX, "temperature": 0.2}

    assert summary.startswith("- **Main Idea:**")
    assert "Sure! Here is the summary:" not in summary
    assert "- **Data Used:** GSM8K and MMLU benchmarks." in summary
    assert "- **Gap / Limitations:** Not stated in abstract." in summary


@patch("scholar_digest.summarizer.requests.post")
def test_summarize_paper_raises_clear_connection_error_when_ollama_offline(
    mock_post: MagicMock,
) -> None:
    mock_post.side_effect = requests.exceptions.ConnectionError("Connection refused")

    with pytest.raises(ConnectionError) as exc_info:
        summarize_paper(_sample_paper())

    msg = str(exc_info.value)
    assert "Cannot connect to local Ollama server" in msg
    assert "ollama serve" in msg
    assert MODEL_NAME in msg
