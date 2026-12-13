import argparse
from datetime import date
from pathlib import Path
import re

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from scholar_digest.config import OUTPUT_DIR, SEEN_FILE
from scholar_digest.fetcher import enrich_paper
from scholar_digest.formatter import DigestEntry, build_dry_run_summary, format_digest
from scholar_digest.parser import parse_alert
from scholar_digest.storage import is_seen, mark_seen
from scholar_digest.summarizer import summarize_paper

_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n*", re.DOTALL)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for scholar-digest."""
    parser = argparse.ArgumentParser(
        prog="scholar-digest",
        description="Enrich and summarize Google Scholar alert emails locally with Ollama.",
    )
    parser.add_argument(
        "input_file",
        metavar="<path_to_eml_or_html>",
        type=Path,
        help="Path to a downloaded Google Scholar alert (.eml or .html)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output Markdown file path (default: output/YYYY-MM-DD_<filename>.md)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore seen.json and re-process all papers in the alert",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse email and fetch metadata/PDFs without calling local Ollama",
    )
    return parser


def _strip_frontmatter_for_terminal(markdown_doc: str) -> str:
    """Remove leading YAML frontmatter before rendering with Rich Markdown."""
    return _FRONTMATTER_RE.sub("", markdown_doc, count=1).strip()


def main(
    argv: list[str] | None = None,
    *,
    seen_file: Path | None = None,
    console: Console | None = None,
) -> int:
    """Run the scholar-digest CLI workflow."""
    out_console = console or Console()
    args = build_arg_parser().parse_args(argv)

    input_path: Path = args.input_file
    today_str = date.today().isoformat()
    out_path: Path = (
        args.out
        if args.out is not None
        else OUTPUT_DIR / f"{today_str}_{input_path.stem}.md"
    )
    active_seen_file = seen_file if seen_file is not None else SEEN_FILE

    try:
        items = parse_alert(input_path)
    except FileNotFoundError:
        out_console.print(f"[bold red]Error:[/bold red] File not found: [yellow]{input_path}[/yellow]")
        return 1
    except OSError as exc:
        out_console.print(f"[bold red]Error reading alert file:[/bold red] {exc}")
        return 1

    if not items:
        out_console.print(f"[yellow]No papers found in {input_path}.[/yellow]")
        return 0

    if args.force:
        to_process = items
        skipped_count = 0
    else:
        to_process = [item for item in items if not is_seen(item.title, seen_file=active_seen_file)]
        skipped_count = len(items) - len(to_process)

    mode_tag = " [yellow](dry-run)[/yellow]" if args.dry_run else ""
    out_console.print(
        f"[bold]Parsed[/bold] [cyan]{len(items)}[/cyan] paper(s) from [bold]{input_path.name}[/bold]"
        f" ({skipped_count} already seen, [green]{len(to_process)}[/green] to process){mode_tag}."
    )

    if not to_process:
        out_console.print(
            "[dim]All papers in this alert were already processed. "
            "Pass [bold]--force[/bold] to re-process them.[/dim]"
        )
        return 0

    entries: list[DigestEntry] = []
    aborted_error: str | None = None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=out_console,
    ) as progress:
        task_id = progress.add_task("Processing papers...", total=len(to_process))

        for idx, item in enumerate(to_process, start=1):
            short_title = item.title[:48] + "..." if len(item.title) > 51 else item.title

            progress.update(
                task_id,
                description=f"[cyan]Fetching ({idx}/{len(to_process)}):[/cyan] {short_title}",
            )
            enriched = enrich_paper(item)

            if args.dry_run:
                summary = build_dry_run_summary(enriched)
            else:
                progress.update(
                    task_id,
                    description=f"[magenta]Summarizing ({idx}/{len(to_process)}):[/magenta] {short_title}",
                )
                try:
                    summary = summarize_paper(enriched)
                except (ConnectionError, RuntimeError, TimeoutError) as exc:
                    aborted_error = str(exc)
                    break
                mark_seen(item.title, seen_file=active_seen_file)

            entries.append(DigestEntry(paper=enriched, summary=summary))
            progress.advance(task_id)

    if aborted_error is not None:
        out_console.print(
            Panel(
                aborted_error,
                title="[bold red]Ollama Summarization Error[/bold red]",
                border_style="red",
            )
        )
        return 1

    markdown_doc = format_digest(
        entries,
        source_file=input_path.name,
        digest_date=today_str,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown_doc, encoding="utf-8")

    out_console.print()
    out_console.print(Markdown(_strip_frontmatter_for_terminal(markdown_doc)))
    out_console.print()
    out_console.print(f"[bold green]Saved digest to:[/bold green] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
