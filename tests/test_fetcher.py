from unittest.mock import MagicMock, patch

import pymupdf as fitz

from scholar_digest.fetcher import (
    enrich_paper,
    smart_truncate,
    strip_references,
)
from scholar_digest.parser import PaperItem


def _make_sample_pdf_bytes(body_text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 750), body_text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_smart_truncate_strips_references_and_keeps_first_and_last_halves() -> None:
    intro = "INTRO_START " + ("methodology details " * 300)
    middle = "MIDDLE_NOISE " * 400
    conclusion = ("experimental results and limitations " * 300) + " CONCLUSION_END"
    refs = "\n\nReferences\n[1] Doe et al., 2025.\n[2] Smith et al., 2026.\n"
    raw = f"{intro}\n{middle}\n{conclusion}{refs}"

    stripped = strip_references(raw)
    assert "Doe et al., 2025" not in stripped

    truncated = smart_truncate(raw, max_chars=8000)
    assert len(truncated) <= 8000
    assert truncated.startswith("INTRO_START")
    assert truncated.endswith("CONCLUSION_END")
    assert "[... middle section truncated ...]" in truncated
    assert "Doe et al., 2025" not in truncated


@patch("scholar_digest.fetcher.requests.get")
def test_enrich_paper_semantic_scholar_with_pdf(mock_get: MagicMock) -> None:
    pdf_bytes = _make_sample_pdf_bytes(
        "Abstract: We propose a fast CPU transformer pipeline. " * 20
    )

    s2_resp = MagicMock()
    s2_resp.status_code = 200
    s2_resp.json.return_value = {
        "data": [
            {
                "title": "Fast CPU Transformer Pipeline",
                "year": 2026,
                "authors": [{"name": "Alice Smith"}, {"name": "Bob Jones"}],
                "abstract": "We propose a fast CPU transformer pipeline.",
                "openAccessPdf": {"url": "https://example.org/paper.pdf"},
                "url": "https://semanticscholar.org/paper/123",
            }
        ]
    }

    pdf_resp = MagicMock()
    pdf_resp.status_code = 200
    pdf_resp.headers = {"Content-Type": "application/pdf"}
    pdf_resp.iter_content.return_value = [pdf_bytes]
    pdf_resp.__enter__.return_value = pdf_resp
    pdf_resp.__exit__.return_value = False

    mock_get.side_effect = [s2_resp, pdf_resp]

    item = PaperItem(
        title="Fast CPU Transformer Pipeline",
        url="https://example.org/landing",
        snippet="Short snippet...",
    )
    enriched = enrich_paper(item)

    assert enriched.source_type == "full_pdf"
    assert enriched.year == 2026
    assert enriched.authors == ["Alice Smith", "Bob Jones"]
    assert "Abstract: We propose a fast CPU transformer pipeline." in enriched.context_text


@patch("scholar_digest.fetcher.requests.get")
def test_enrich_paper_arxiv_fallback_abstract_when_pdf_unavailable(mock_get: MagicMock) -> None:
    # 1. Semantic Scholar returns 429 twice -> graceful None
    s2_429 = MagicMock()
    s2_429.status_code = 429
    s2_429.headers = {"Retry-After": "0"}

    # 2. arXiv returns Atom XML with abstract + pdf link
    arxiv_resp = MagicMock()
    arxiv_resp.status_code = 200
    arxiv_resp.text = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2604.00001v1</id>
        <published>2026-04-01T00:00:00Z</published>
        <title>Keyless Literature Enrichment</title>
        <summary>An open-access fallback architecture for local research tools.</summary>
        <author><name>Clara Oswald</name></author>
        <link title="pdf" href="http://arxiv.org/pdf/2604.00001v1" rel="related" type="application/pdf"/>
      </entry>
    </feed>
    """

    # 3. PDF download fails -> should fall back cleanly to "abstract"
    import requests as req_mod

    mock_get.side_effect = [s2_429, s2_429, arxiv_resp, req_mod.Timeout("PDF timed out")]

    item = PaperItem(
        title="Keyless Literature Enrichment",
        url="https://arxiv.org/abs/2604.00001",
        snippet="Alert snippet",
    )
    with patch("scholar_digest.fetcher.time.sleep"):
        enriched = enrich_paper(item)

    assert enriched.source_type == "abstract"
    assert enriched.year == 2026
    assert enriched.authors == ["Clara Oswald"]
    assert enriched.context_text == "An open-access fallback architecture for local research tools."
