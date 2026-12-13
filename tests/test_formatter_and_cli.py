from pathlib import Path
from unittest.mock import MagicMock, patch

from rich.console import Console

from scholar_digest.cli import main
from scholar_digest.fetcher import EnrichedPaper
from scholar_digest.formatter import DigestEntry, format_digest
from scholar_digest.parser import parse_alert
from scholar_digest.storage import is_seen
from test_parser import MOCK_SCHOLAR_EML


def test_format_digest_builds_obsidian_yaml_frontmatter_and_sections() -> None:
    paper = EnrichedPaper(
        title="Efficient Local Reasoning with Small Language Models",
        url="https://arxiv.org/abs/2601.12345",
        snippet="Snippet text",
        year=2026,
        authors=["Alice Smith", "Bob Jones"],
        source_type="full_pdf",
        context_text="Full PDF text...",
    )
    bullets = (
        "- **Main Idea:** Distills reasoning into 3B models for CPU execution.\n"
        "- **Data Used:** GSM8K and MATH benchmarks.\n"
        "- **Proof / Results:** +6.2% over baseline 3B models.\n"
        "- **Gap / Limitations:** Limited to English math tasks."
    )

    md = format_digest(
        [DigestEntry(paper=paper, summary=bullets)],
        source_file="sample_alert.eml",
        digest_date="2026-12-13",
    )

    assert md.startswith(
        "---\n"
        "date: 2026-12-13\n"
        'source_file: "sample_alert.eml"\n'
        "paper_count: 1\n"
        "---\n"
    )
    assert (
        "## 1. [Efficient Local Reasoning with Small Language Models]"
        "(https://arxiv.org/abs/2601.12345) (2026) `full_pdf`"
    ) in md
    assert "*Authors: Alice Smith, Bob Jones*" in md
    assert "- **Main Idea:** Distills reasoning into 3B models for CPU execution." in md
    assert "- **Gap / Limitations:** Limited to English math tasks." in md


def test_sample_alert_eml_parses_cleanly_if_present() -> None:
    sample_path = Path(__file__).parent / "sample_alert.eml"
    if not sample_path.exists() or sample_path.stat().st_size == 0:
        return

    papers = parse_alert(sample_path)
    assert len(papers) >= 1
    for p in papers:
        assert p.title
        assert p.url.startswith(("http://", "https://"))
        assert "scholar.google.com/scholar_url" not in p.url


@patch("scholar_digest.cli.summarize_paper")
@patch("scholar_digest.cli.enrich_paper")
def test_cli_dry_run_skips_ollama_and_seen_tracking(
    mock_enrich: MagicMock,
    mock_summarize: MagicMock,
    tmp_path: Path,
) -> None:
    eml_path = tmp_path / "alert.eml"
    eml_path.write_text(MOCK_SCHOLAR_EML, encoding="utf-8")
    out_path = tmp_path / "out" / "digest.md"
    seen_path = tmp_path / "data" / "seen.json"

    mock_enrich.side_effect = lambda item: EnrichedPaper(
        title=item.title,
        url=item.url,
        snippet=item.snippet,
        year=2026,
        authors=["A. Researcher"],
        abstract="Sample abstract.",
        context_text="Sample abstract.",
        source_type="abstract",
    )

    quiet_console = Console(record=True)
    rc = main(
        [str(eml_path), "--dry-run", "--out", str(out_path)],
        seen_file=seen_path,
        console=quiet_console,
    )

    assert rc == 0
    mock_summarize.assert_not_called()
    assert out_path.exists()
    content = out_path.read_text(encoding="utf-8")
    assert "paper_count: 2" in content
    assert "Dry run — Ollama skipped" in content
    assert not is_seen("Efficient Local Reasoning with Small Language Models", seen_file=seen_path)


@patch("scholar_digest.cli.summarize_paper")
@patch("scholar_digest.cli.enrich_paper")
def test_cli_deduplicates_seen_papers_and_respects_force(
    mock_enrich: MagicMock,
    mock_summarize: MagicMock,
    tmp_path: Path,
) -> None:
    eml_path = tmp_path / "alert.eml"
    eml_path.write_text(MOCK_SCHOLAR_EML, encoding="utf-8")
    out_path = tmp_path / "out" / "digest.md"
    seen_path = tmp_path / "data" / "seen.json"

    mock_enrich.side_effect = lambda item: EnrichedPaper(
        title=item.title,
        url=item.url,
        snippet=item.snippet,
        year=2026,
        source_type="abstract",
        context_text=item.snippet,
    )
    mock_summarize.return_value = (
        "- **Main Idea:** Core idea.\n"
        "- **Data Used:** Dataset A.\n"
        "- **Proof / Results:** 95% accuracy.\n"
        "- **Gap / Limitations:** Not stated in abstract."
    )

    quiet_console = Console(record=True)

    # 1. Initial run processes both papers and marks them seen
    rc1 = main([str(eml_path), "--out", str(out_path)], seen_file=seen_path, console=quiet_console)
    assert rc1 == 0
    assert mock_summarize.call_count == 2
    assert is_seen("Efficient Local Reasoning with Small Language Models", seen_file=seen_path)

    # 2. Second run without --force skips already-seen papers
    rc2 = main([str(eml_path), "--out", str(out_path)], seen_file=seen_path, console=quiet_console)
    assert rc2 == 0
    assert mock_summarize.call_count == 2  # No additional Ollama calls

    # 3. Third run with --force re-processes both papers
    rc3 = main(
        [str(eml_path), "--force", "--out", str(out_path)],
        seen_file=seen_path,
        console=quiet_console,
    )
    assert rc3 == 0
    assert mock_summarize.call_count == 4
