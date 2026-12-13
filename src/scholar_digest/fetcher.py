from dataclasses import dataclass, field
import re
import time
from typing import Literal
import xml.etree.ElementTree as ET

import pymupdf as fitz
import requests

from scholar_digest.config import MAX_TEXT_CHARS
from scholar_digest.parser import PaperItem

SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
ARXIV_API_URL = "http://export.arxiv.org/api/query"
OPENALEX_API_URL = "https://api.openalex.org/works"

RATE_LIMIT_DELAY = 1.1
REQUEST_TIMEOUT = (6, 12)
PDF_DOWNLOAD_TIMEOUT = (8, 20)
MAX_PDF_BYTES = 20 * 1024 * 1024  # Cap in-memory PDF download at 20MB for 16GB RAM constraint

USER_AGENT = "scholar-digest/0.1.0 (local research CLI; keyless public API client)"

SourceType = Literal["full_pdf", "abstract", "snippet_only"]

_last_s2_call_ts: float = 0.0

_REFERENCES_PATTERN = re.compile(
    r"\n\s*(?:\d+\.?\s+|I?V?X+\.?\s+)?(?:REFERENCES|References|BIBLIOGRAPHY|Bibliography)\s*\n"
)


@dataclass
class EnrichedPaper:
    title: str
    url: str
    snippet: str
    year: int | None = None
    authors: list[str] = field(default_factory=list)
    abstract: str | None = None
    pdf_url: str | None = None
    context_text: str = ""
    source_type: SourceType = "snippet_only"


def _normalize_for_match(text: str) -> str:
    """Lowercase alphanumeric normalization for fuzzy title matching."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _titles_match(query_title: str, candidate_title: str) -> bool:
    """Check whether an API candidate title reasonably matches the queried title."""
    q = _normalize_for_match(query_title)
    c = _normalize_for_match(candidate_title)
    if not q or not c:
        return False
    if q == c or q in c or c in q:
        return True
    q_tokens = set(q.split())
    c_tokens = set(c.split())
    if not q_tokens:
        return False
    overlap = len(q_tokens & c_tokens) / len(q_tokens)
    return overlap >= 0.75


def _respect_s2_rate_limit() -> None:
    """Ensure at least 1.1s elapses between consecutive Semantic Scholar calls."""
    global _last_s2_call_ts
    now = time.monotonic()
    elapsed = now - _last_s2_call_ts
    if _last_s2_call_ts > 0 and elapsed < RATE_LIMIT_DELAY:
        time.sleep(RATE_LIMIT_DELAY - elapsed)
    _last_s2_call_ts = time.monotonic()


def query_semantic_scholar(title: str) -> dict | None:
    """Query Semantic Scholar Graph API by title with 1.1s rate limiting and 429 retry."""
    params = {
        "query": title,
        "limit": 3,
        "fields": "title,year,authors,abstract,openAccessPdf,url",
    }
    headers = {"User-Agent": USER_AGENT}

    for attempt in range(2):
        _respect_s2_rate_limit()
        try:
            resp = requests.get(
                SEMANTIC_SCHOLAR_URL,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code == 429:
                if attempt == 0:
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = float(retry_after) if retry_after and retry_after.isdigit() else 2.5
                    time.sleep(min(wait_s, 5.0))
                    continue
                return None
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError):
            return None

        results = payload.get("data") or []
        for candidate in results:
            cand_title = candidate.get("title") or ""
            if _titles_match(title, cand_title):
                return candidate
        return None

    return None


def _extract_arxiv_id_from_url(url: str) -> str | None:
    """Extract an arXiv ID directly if the Scholar URL already points to arxiv.org."""
    match = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", url)
    if match:
        return match.group(1)
    return None


def query_arxiv(title: str, paper_url: str = "") -> dict | None:
    """Query arXiv Atom API by title (or direct arXiv ID) for PDF link and abstract."""
    arxiv_id = _extract_arxiv_id_from_url(paper_url)
    cleaned_title = re.sub(r'["\n\r]+', " ", title).strip()

    if arxiv_id:
        params = {"id_list": arxiv_id, "max_results": 1}
    else:
        params = {"search_query": f'ti:"{cleaned_title}"', "max_results": 3}

    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(
            ARXIV_API_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except (requests.RequestException, ET.ParseError):
        return None

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("atom:entry", ns):
        entry_title_el = entry.find("atom:title", ns)
        if entry_title_el is None or not entry_title_el.text:
            continue
        entry_title = " ".join(entry_title_el.text.split())
        if not arxiv_id and not _titles_match(title, entry_title):
            continue

        summary_el = entry.find("atom:summary", ns)
        abstract = " ".join(summary_el.text.split()) if (summary_el is not None and summary_el.text) else None

        authors: list[str] = []
        for author_el in entry.findall("atom:author", ns):
            name_el = author_el.find("atom:name", ns)
            if name_el is not None and name_el.text:
                authors.append(name_el.text.strip())

        year: int | None = None
        published_el = entry.find("atom:published", ns)
        if published_el is not None and published_el.text and len(published_el.text) >= 4:
            if published_el.text[:4].isdigit():
                year = int(published_el.text[:4])

        pdf_url: str | None = None
        entry_url: str | None = None
        id_el = entry.find("atom:id", ns)
        if id_el is not None and id_el.text:
            entry_url = id_el.text.strip()

        for link_el in entry.findall("atom:link", ns):
            href = link_el.attrib.get("href", "").strip()
            link_title = link_el.attrib.get("title", "").lower()
            link_type = link_el.attrib.get("type", "").lower()
            if href and (link_title == "pdf" or link_type == "application/pdf"):
                pdf_url = href
                break

        if not pdf_url and entry_url and "/abs/" in entry_url:
            pdf_url = entry_url.replace("/abs/", "/pdf/")

        return {
            "title": entry_title,
            "year": year,
            "authors": authors,
            "abstract": abstract,
            "pdf_url": pdf_url,
            "url": entry_url,
        }

    return None


def _reconstruct_openalex_abstract(
    inverted_index: dict[str, list[int]] | None,
) -> str | None:
    """Reconstruct plain-text abstract from OpenAlex's abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return None
    positions: list[tuple[int, str]] = []
    for word, pos_list in inverted_index.items():
        if isinstance(pos_list, list):
            for pos in pos_list:
                if isinstance(pos, int):
                    positions.append((pos, word))
    if not positions:
        return None
    positions.sort(key=lambda pair: pair[0])
    return " ".join(word for _, word in positions).strip() or None


def query_openalex(title: str) -> dict | None:
    """Keyless OpenAlex fallback for journal articles when Semantic Scholar/arXiv miss."""
    params = {"search": title, "per-page": 3}
    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(
            OPENALEX_API_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError):
        return None

    for work in payload.get("results") or []:
        cand_title = work.get("display_name") or work.get("title") or ""
        if not _titles_match(title, cand_title):
            continue

        year = work.get("publication_year")
        authors: list[str] = []
        for authorship in work.get("authorships") or []:
            author_obj = authorship.get("author") if isinstance(authorship, dict) else None
            if isinstance(author_obj, dict) and author_obj.get("display_name"):
                authors.append(str(author_obj["display_name"]).strip())

        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        best_oa = work.get("best_oa_location") or {}
        open_access = work.get("open_access") or {}
        pdf_url = (
            (best_oa.get("pdf_url") if isinstance(best_oa, dict) else None)
            or (open_access.get("oa_url") if isinstance(open_access, dict) else None)
        )
        landing_url = (
            (best_oa.get("landing_page_url") if isinstance(best_oa, dict) else None)
            or work.get("doi")
        )

        return {
            "title": cand_title,
            "year": year if isinstance(year, int) else None,
            "authors": authors,
            "abstract": abstract,
            "pdf_url": pdf_url.strip() if isinstance(pdf_url, str) and pdf_url.strip() else None,
            "url": landing_url,
        }

    return None


def strip_references(text: str) -> str:
    """Strip trailing References / Bibliography section if located in the second half of the paper."""
    matches = list(_REFERENCES_PATTERN.finditer(text))
    if not matches:
        return text
    last_match = matches[-1]
    # Only strip if the heading appears in the latter 45% of the document to avoid false positives in TOC
    if last_match.start() >= int(len(text) * 0.55):
        return text[: last_match.start()].rstrip()
    return text


def smart_truncate(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Strip references and keep first 50% + last 50% up to max_chars."""
    cleaned = strip_references(text)
    # Collapse excessive blank lines while preserving paragraph structure
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if len(cleaned) <= max_chars:
        return cleaned

    separator = "\n\n[... middle section truncated ...]\n\n"
    budget = max_chars - len(separator)
    if budget <= 0:
        return cleaned[:max_chars]

    first_half = budget // 2
    second_half = budget - first_half
    return f"{cleaned[:first_half].rstrip()}{separator}{cleaned[-second_half:].lstrip()}"


def download_and_extract_pdf(pdf_url: str, max_chars: int = MAX_TEXT_CHARS) -> str | None:
    """Download PDF in memory (bounded size) and extract smart-truncated text via PyMuPDF."""
    headers = {"User-Agent": USER_AGENT}
    try:
        with requests.get(
            pdf_url,
            headers=headers,
            timeout=PDF_DOWNLOAD_TIMEOUT,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            content_type = (resp.headers.get("Content-Type") or "").lower()
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_PDF_BYTES:
                    return None
                chunks.append(chunk)
            pdf_bytes = b"".join(chunks)
    except requests.RequestException:
        return None

    if not pdf_bytes:
        return None
    # Reject HTML login/paywall pages masquerading as PDF URLs
    if "text/html" in content_type and not pdf_bytes.lstrip().startswith(b"%PDF"):
        return None

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            pages_text = [page.get_text("text") for page in doc]
        full_text = "\n".join(pages_text).strip()
    except Exception:
        return None
    finally:
        del pdf_bytes

    if len(full_text) < 200:
        return None

    return smart_truncate(full_text, max_chars=max_chars)


def enrich_paper(item: PaperItem) -> EnrichedPaper:
    """Enrich a PaperItem via Semantic Scholar -> arXiv/OpenAlex fallback -> in-memory PDF extraction."""
    year: int | None = item.year
    authors: list[str] = list(item.authors)
    abstract: str | None = None
    pdf_url: str | None = None
    best_url: str = item.url

    # 1. Semantic Scholar Graph API
    s2_data = query_semantic_scholar(item.title)
    if s2_data:
        if s2_data.get("year") is not None:
            year = s2_data.get("year")
        raw_authors = s2_data.get("authors") or []
        s2_authors = [
            a["name"].strip() for a in raw_authors if isinstance(a, dict) and a.get("name")
        ]
        if s2_authors:
            authors = s2_authors
        s2_abstract = (s2_data.get("abstract") or "").strip()
        if s2_abstract:
            abstract = s2_abstract
        oa_pdf = s2_data.get("openAccessPdf")
        if isinstance(oa_pdf, dict):
            oa_url = (oa_pdf.get("url") or "").strip()
            if oa_url:
                pdf_url = oa_url
        if not best_url and s2_data.get("url"):
            best_url = s2_data["url"]

    # 2. arXiv fallback if Semantic Scholar had no openAccessPdf
    if not pdf_url:
        arxiv_data = query_arxiv(item.title, paper_url=item.url)
        if arxiv_data:
            if arxiv_data.get("pdf_url"):
                pdf_url = arxiv_data["pdf_url"]
            if not abstract and arxiv_data.get("abstract"):
                abstract = arxiv_data["abstract"]
            if arxiv_data.get("authors"):
                authors = arxiv_data["authors"]
            if arxiv_data.get("year") is not None:
                year = arxiv_data["year"]
            if not best_url and arxiv_data.get("url"):
                best_url = arxiv_data["url"]

    # 3. Keyless OpenAlex fallback for non-arXiv journal papers when S2 is rate-limited
    if not abstract and not pdf_url:
        oa_data = query_openalex(item.title)
        if oa_data:
            if oa_data.get("pdf_url"):
                pdf_url = oa_data["pdf_url"]
            if oa_data.get("abstract"):
                abstract = oa_data["abstract"]
            if oa_data.get("authors"):
                authors = oa_data["authors"]
            if oa_data.get("year") is not None:
                year = oa_data["year"]
            if not best_url and oa_data.get("url"):
                best_url = oa_data["url"]

    # Direct PDF URL check if the Scholar link itself points to a PDF download
    if not pdf_url and (
        item.url.lower().endswith(".pdf") or "/article/download/" in item.url.lower()
    ):
        pdf_url = item.url

    # 3. Download PDF in memory and extract smart-truncated text
    if pdf_url:
        pdf_text = download_and_extract_pdf(pdf_url, max_chars=MAX_TEXT_CHARS)
        if pdf_text:
            return EnrichedPaper(
                title=item.title,
                url=best_url,
                snippet=item.snippet,
                year=year,
                authors=authors,
                abstract=abstract,
                pdf_url=pdf_url,
                context_text=pdf_text,
                source_type="full_pdf",
            )

    # 4. Fallback to abstract, then snippet_only
    if abstract:
        return EnrichedPaper(
            title=item.title,
            url=best_url,
            snippet=item.snippet,
            year=year,
            authors=authors,
            abstract=abstract,
            pdf_url=pdf_url,
            context_text=smart_truncate(abstract, max_chars=MAX_TEXT_CHARS),
            source_type="abstract",
        )

    return EnrichedPaper(
        title=item.title,
        url=best_url,
        snippet=item.snippet,
        year=year,
        authors=authors,
        abstract=None,
        pdf_url=pdf_url,
        context_text=item.snippet,
        source_type="snippet_only",
    )
