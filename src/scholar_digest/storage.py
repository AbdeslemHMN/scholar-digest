import json
from pathlib import Path

from scholar_digest.config import SEEN_FILE


def _normalize_title(title: str) -> str:
    """Normalize a paper title to trimmed, single-spaced lowercase."""
    return " ".join(title.strip().lower().split())


def load_seen(seen_file: Path | None = None) -> set[str]:
    """Load the set of normalized already-seen paper titles from JSON."""
    path = seen_file if seen_file is not None else SEEN_FILE
    if not path.exists():
        return set()
    try:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            return set()
        data = json.loads(content)
        if isinstance(data, list):
            return {_normalize_title(str(item)) for item in data if str(item).strip()}
    except (json.JSONDecodeError, OSError):
        return set()
    return set()


def is_seen(title: str, seen_file: Path | None = None) -> bool:
    """Return True if the normalized title has already been processed."""
    normalized = _normalize_title(title)
    if not normalized:
        return False
    return normalized in load_seen(seen_file=seen_file)


def mark_seen(title: str, seen_file: Path | None = None) -> None:
    """Record a normalized paper title in seen.json, auto-creating parent dirs."""
    normalized = _normalize_title(title)
    if not normalized:
        return
    path = seen_file if seen_file is not None else SEEN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = load_seen(seen_file=path)
    if normalized not in seen:
        seen.add(normalized)
        path.write_text(
            json.dumps(sorted(seen), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
