from dataclasses import dataclass, field
import email
from email import policy
from email.message import EmailMessage
from pathlib import Path
import re
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag
from bs4.element import Comment


_SKIP_LINK_TEXTS = {
    "cancel alert",
    "update alert",
    "list alerts",
    "show all results",
    "google scholar",
    "create alert",
}

_SKIP_URL_PATTERNS = (
    "scholar_alerts",
    "scholar_settings",
    "scholar.google.",
)


@dataclass
class PaperItem:
    title: str
    url: str
    snippet: str
    year: int | None = None
    authors: list[str] = field(default_factory=list)


def _clean_text(text: str) -> str:
    """Collapse internal whitespace and trim leading/trailing spaces."""
    return " ".join(text.split())


def _tag_text(tag: Tag) -> str:
    """Extract text from an HTML tag without adding spaces inside inline <b> highlights."""
    parts: list[str] = []
    for elem in tag.descendants:
        if isinstance(elem, Tag) and elem.name == "br":
            parts.append(" ")
        elif isinstance(elem, NavigableString) and not isinstance(elem, Comment):
            parts.append(str(elem))
    return _clean_text("".join(parts))


def _clean_title(text: str) -> str:
    """Normalize title text and strip leading Scholar tags like [PDF] or [HTML]."""
    cleaned = _clean_text(text)
    cleaned = re.sub(r"^(?:\[[A-Za-z0-9]+\]\s*)+", "", cleaned)
    return cleaned.strip()


def _unwrap_scholar_url(href: str) -> str:
    """Extract the target paper URL if wrapped in a Google Scholar redirect link."""
    href = href.strip()
    if not href:
        return ""
    parsed = urlparse(href)
    if "scholar.google." in parsed.netloc and parsed.path.startswith("/scholar_url"):
        qs = parse_qs(parsed.query)
        target = qs.get("url", [None])[0]
        if target:
            return target.strip()
    return href


def _extract_body_from_eml(msg: EmailMessage) -> tuple[str, bool]:
    """Return (content, is_html) from an EmailMessage, preferring text/html."""
    body_part = msg.get_body(preferencelist=("html", "plain"))
    if body_part is not None:
        content = body_part.get_content()
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        return str(content), body_part.get_content_type() == "text/html"

    # Manual walk fallback for non-standard MIME structures
    plain_fallback: str | None = None
    for part in msg.walk():
        ctype = part.get_content_type()
        if ctype == "text/html":
            payload = part.get_payload(decode=True)
            charset = part.get_content_charset() or "utf-8"
            if isinstance(payload, bytes):
                return payload.decode(charset, errors="replace"), True
            return str(part.get_payload()), True
        if ctype == "text/plain" and plain_fallback is None:
            payload = part.get_payload(decode=True)
            charset = part.get_content_charset() or "utf-8"
            if isinstance(payload, bytes):
                plain_fallback = payload.decode(charset, errors="replace")
            else:
                plain_fallback = str(part.get_payload())

    if plain_fallback is not None:
        return plain_fallback, False

    payload = msg.get_payload(decode=True)
    if isinstance(payload, bytes):
        charset = msg.get_content_charset() or "utf-8"
        text = payload.decode(charset, errors="replace")
    else:
        text = str(msg.get_payload() or "")
    is_html = "<html" in text.lower() or "<a " in text.lower()
    return text, is_html


def _extract_meta_near_anchor(anchor: Tag) -> tuple[int | None, list[str]]:
    """Extract fallback (year, authors) from Scholar's green author/venue div if present."""
    search_root = anchor.find_parent("h3") or anchor
    for sibling in search_root.find_next_siblings():
        if not isinstance(sibling, Tag):
            continue
        if sibling.name == "h3" or sibling.select_one("a.gse_alrt_title"):
            break
        if sibling.name == "div":
            style = (sibling.get("style") or "").lower().replace(" ", "")
            if "color:#006621" in style:
                meta_text = _tag_text(sibling)
                year: int | None = None
                year_matches = re.findall(r"\b((?:19|20)\d{2})\b", meta_text)
                if year_matches:
                    year = int(year_matches[-1])
                authors: list[str] = []
                parts = re.split(r"\s+[-–]\s+", meta_text, maxsplit=1)
                if parts:
                    raw_authors = parts[0].replace("…", "").replace("...", "").strip()
                    authors = [a.strip() for a in raw_authors.split(",") if a.strip()]
                return year, authors
    return None, []


def _extract_snippet_near_anchor(anchor: Tag) -> str:
    """Find the paper abstract snippet located near a title anchor in Scholar HTML."""
    container = anchor.find_parent(["h3", "div", "td"]) or anchor.parent
    if container is not None:
        # Standard Scholar layout:<h3><a class="gse_alrt_title">...</a></h3>
        # followed by <div style="color:#006621">authors</div> and <div class="gse_alrt_sni">snippet</div>
        search_root = anchor.find_parent("h3") or anchor
        for sibling in search_root.find_next_siblings():
            if not isinstance(sibling, Tag):
                continue
            if sibling.name == "h3" or sibling.select_one("a.gse_alrt_title"):
                break
            classes = sibling.get("class") or []
            if "gse_alrt_sni" in classes:
                return _tag_text(sibling)

        # Secondary check: first non-author sibling div after the heading
        sibling_divs: list[str] = []
        for sibling in search_root.find_next_siblings():
            if not isinstance(sibling, Tag):
                continue
            if sibling.name == "h3" or sibling.select_one("a.gse_alrt_title"):
                break
            if sibling.name in ("div", "p"):
                style = (sibling.get("style") or "").lower().replace(" ", "")
                if "color:#006621" in style:
                    continue
                txt = _tag_text(sibling)
                if txt:
                    sibling_divs.append(txt)
        if sibling_divs:
            return sibling_divs[0]

    return ""


def _parse_html(html: str) -> list[PaperItem]:
    """Parse Scholar alert HTML into PaperItem instances."""
    soup = BeautifulSoup(html, "html.parser")
    items: list[PaperItem] = []
    seen_urls_or_titles: set[str] = set()

    title_anchors = soup.select("a.gse_alrt_title")

    # Fallback anchor patterns when gse_alrt_title class is stripped (e.g. forwarded emails)
    if not title_anchors:
        candidates: list[Tag] = []
        for a in soup.find_all("a", href=True):
            raw_href = a["href"].strip()
            text = _clean_title(_tag_text(a))
            if not text or len(text) < 10:
                continue
            if text.lower() in _SKIP_LINK_TEXTS:
                continue
            is_scholar_redirect = "/scholar_url" in raw_href
            in_heading = a.find_parent(["h1", "h2", "h3", "h4"]) is not None
            unwrapped = _unwrap_scholar_url(raw_href)
            if not unwrapped.startswith(("http://", "https://")):
                continue
            if not is_scholar_redirect and any(p in unwrapped.lower() for p in _SKIP_URL_PATTERNS):
                continue
            if is_scholar_redirect or in_heading:
                candidates.append(a)
        title_anchors = candidates

    for anchor in title_anchors:
        raw_href = str(anchor.get("href") or "")
        url = _unwrap_scholar_url(raw_href)
        title = _clean_title(_tag_text(anchor))
        if not title or not url:
            continue
        dedup_key = f"{title.lower()}|{url}"
        if dedup_key in seen_urls_or_titles:
            continue
        seen_urls_or_titles.add(dedup_key)
        snippet = _extract_snippet_near_anchor(anchor)
        year, authors = _extract_meta_near_anchor(anchor)
        items.append(
            PaperItem(title=title, url=url, snippet=snippet, year=year, authors=authors)
        )

    return items


def _parse_plain_text(text: str) -> list[PaperItem]:
    """Fallback parser for plain-text Scholar alert emails."""
    items: list[PaperItem] = []
    blocks = re.split(r"\n\s*\n", text.strip())
    url_pattern = re.compile(r"https?://\S+")

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        match = url_pattern.search(block)
        if not match:
            continue
        raw_url = match.group(0).rstrip(".,;)>]")
        url = _unwrap_scholar_url(raw_url)
        if any(p in url.lower() for p in ("scholar_alerts", "scholar_settings")):
            continue

        non_url_lines = [ln for ln in lines if not url_pattern.fullmatch(ln)]
        if not non_url_lines:
            continue
        title = _clean_title(non_url_lines[0])
        if not title or title.lower() in _SKIP_LINK_TEXTS:
            continue
        snippet = _clean_text(" ".join(non_url_lines[2:])) if len(non_url_lines) > 2 else (
            _clean_text(non_url_lines[1]) if len(non_url_lines) > 1 else ""
        )
        items.append(PaperItem(title=title, url=url, snippet=snippet))

    return items


def parse_alert(file_path: str | Path) -> list[PaperItem]:
    """Parse a Google Scholar alert file (.eml or .html) into a list of PaperItems."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Alert file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".eml":
        raw_bytes = path.read_bytes()
        msg = email.message_from_bytes(raw_bytes, policy=policy.default)
        body, is_html = _extract_body_from_eml(msg)
        if is_html:
            items = _parse_html(body)
            if items:
                return items
        return _parse_plain_text(body)

    content = path.read_text(encoding="utf-8", errors="replace")
    return _parse_html(content)
