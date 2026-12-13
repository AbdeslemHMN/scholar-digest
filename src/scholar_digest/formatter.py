from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Sequence

from scholar_digest.fetcher import EnrichedPaper


@dataclass
class DigestEntry:
    paper: EnrichedPaper
    summary: str


def _escape_yaml_string(value: str) -> str:
    """Escape backslashes and double quotes for a YAML double-quoted scalar."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _escape_markdown_link_text(title: str) -> str:
    """Escape square brackets so Markdown link syntax [title](url) stays intact."""
    return title.replace("[", "\\[").replace("]", "\\]")


def _format_authors(authors: list[str], max_authors: int = 6) -> str:
    """Format author list cleanly, abbreviating very long author lists."""
    if not authors:
        return ""
    if len(authors) <= max_authors:
        return ", ".join(authors)
    shown = ", ".join(authors[:max_authors])
    return f"{shown}, et al."


def build_dry_run_summary(paper: EnrichedPaper) -> str:
    """Build a 4-bullet placeholder summary when --dry-run skips local Ollama."""
    raw_preview = (paper.abstract or paper.snippet or "").strip()
    if len(raw_preview) > 240:
        preview = raw_preview[:237].rstrip() + "..."
    elif raw_preview:
        preview = raw_preview
    else:
        preview = f"Not stated in {paper.source_type}"

    char_count = len(paper.context_text)
    return (
        f"- **Main Idea:** *(Dry run — Ollama skipped)* {preview}\n"
        f"- **Data Used:** *(Dry run — {char_count} chars fetched via `{paper.source_type}`)*\n"
        "- **Proof / Results:** *(Dry run — Ollama skipped)*\n"
        "- **Gap / Limitations:** *(Dry run — Ollama skipped)*"
    )


def format_digest(
    entries: Sequence[DigestEntry],
    source_file: str | Path,
    digest_date: str | None = None,
) -> str:
    """Build an Obsidian-ready Markdown digest with YAML frontmatter."""
    resolved_date = digest_date or date.today().isoformat()
    source_name = Path(source_file).name

    lines: list[str] = [
        "---",
        f"date: {resolved_date}",
        f"source_file: {_escape_yaml_string(source_name)}",
        f"paper_count: {len(entries)}",
        "---",
        "",
        f"# Scholar Digest — {resolved_date}",
        "",
    ]

    if not entries:
        lines.append("_No new papers processed._")
        lines.append("")
        return "\n".join(lines)

    for idx, entry in enumerate(entries, start=1):
        paper = entry.paper
        safe_title = _escape_markdown_link_text(paper.title)
        title_md = f"[{safe_title}]({paper.url})" if paper.url else safe_title
        year_label = str(paper.year) if paper.year is not None else "n.d."
        badge = f"`{paper.source_type}`"

        lines.append(f"## {idx}. {title_md} ({year_label}) {badge}")
        lines.append("")

        authors_str = _format_authors(paper.authors)
        if authors_str:
            lines.append(f"*Authors: {authors_str}*")
            lines.append("")

        lines.append(entry.summary.strip())
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
