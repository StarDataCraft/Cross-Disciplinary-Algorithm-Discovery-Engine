from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from typing import Iterable, List, Optional
from urllib.parse import quote_plus

import requests

from models import PaperRecord


def clean_text(x: str | None) -> str:
    if not x:
        return ""
    x = re.sub(r"<[^>]+>", " ", x)
    x = html.unescape(x)
    x = re.sub(r"\s+", " ", x).strip()
    return x


def dedupe_papers(papers: Iterable[PaperRecord]) -> List[PaperRecord]:
    seen = set()
    out: List[PaperRecord] = []
    for p in papers:
        key = re.sub(r"\W+", "", p.title.lower())[:140]
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def fetch_openalex(query: str, max_results: int = 20, mailto: str | None = None, timeout: int = 30) -> List[PaperRecord]:
    """Fetch papers from OpenAlex. No API key required."""
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per-page": min(max_results, 200),
        "select": "id,display_name,abstract_inverted_index,publication_year,authorships,primary_location,concepts",
    }
    if mailto:
        params["mailto"] = mailto
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    papers: List[PaperRecord] = []
    for item in data.get("results", []):
        title = clean_text(item.get("display_name")) or "Untitled"
        abstract = abstract_from_openalex_index(item.get("abstract_inverted_index"))
        authors = []
        for a in item.get("authorships", [])[:8]:
            name = (a.get("author") or {}).get("display_name")
            if name:
                authors.append(name)
        loc = item.get("primary_location") or {}
        landing = (loc.get("landing_page_url") or loc.get("pdf_url") or item.get("id"))
        concepts = item.get("concepts") or []
        hint = None
        if concepts:
            hint = concepts[0].get("display_name")
        papers.append(PaperRecord(
            title=title,
            abstract=abstract,
            domain_hint=hint,
            url=landing,
            source="openalex",
            year=item.get("publication_year"),
            authors=authors,
        ))
    return papers


def abstract_from_openalex_index(inv: Optional[dict]) -> str:
    if not inv:
        return ""
    positions = []
    for word, idxs in inv.items():
        for idx in idxs:
            positions.append((idx, word))
    positions.sort(key=lambda x: x[0])
    return clean_text(" ".join(w for _, w in positions))


def fetch_semantic_scholar(query: str, max_results: int = 20, timeout: int = 30) -> List[PaperRecord]:
    """Fetch papers from Semantic Scholar Graph API. No key required, but rate-limited."""
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": min(max_results, 100),
        "fields": "title,abstract,year,url,authors,fieldsOfStudy",
    }
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    papers: List[PaperRecord] = []
    for item in data.get("data", []):
        authors = [a.get("name", "") for a in item.get("authors", [])[:8] if a.get("name")]
        fields = item.get("fieldsOfStudy") or []
        papers.append(PaperRecord(
            title=clean_text(item.get("title")) or "Untitled",
            abstract=clean_text(item.get("abstract")),
            domain_hint=fields[0] if fields else None,
            url=item.get("url"),
            source="semantic_scholar",
            year=item.get("year"),
            authors=authors,
        ))
    return papers


def fetch_arxiv(query: str, max_results: int = 20, timeout: int = 30) -> List[PaperRecord]:
    """Fetch papers from arXiv Atom API. No API key required."""
    q = quote_plus(f'all:"{query}"')
    url = f"https://export.arxiv.org/api/query?search_query={q}&start=0&max_results={min(max_results, 100)}&sortBy=relevance&sortOrder=descending"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers: List[PaperRecord] = []
    for entry in root.findall("a:entry", ns):
        title = clean_text(entry.findtext("a:title", default="Untitled", namespaces=ns))
        abstract = clean_text(entry.findtext("a:summary", default="", namespaces=ns))
        published = entry.findtext("a:published", default="", namespaces=ns)
        year = None
        if published[:4].isdigit():
            year = int(published[:4])
        authors = [clean_text(a.findtext("a:name", default="", namespaces=ns)) for a in entry.findall("a:author", ns)]
        authors = [a for a in authors if a][:8]
        link = None
        for lnk in entry.findall("a:link", ns):
            if lnk.attrib.get("rel") == "alternate":
                link = lnk.attrib.get("href")
                break
        categories = [c.attrib.get("term") for c in entry.findall("a:category", ns) if c.attrib.get("term")]
        papers.append(PaperRecord(
            title=title,
            abstract=abstract,
            domain_hint=categories[0] if categories else "arxiv",
            url=link,
            source="arxiv",
            year=year,
            authors=authors,
        ))
    return papers


def build_cross_domain_queries(ml_focus: List[str], domains: List[str], tasks: List[str], mechanisms: List[str], max_queries: int = 12) -> List[str]:
    """
    Generate paper-search queries without LLM.
    This is intentionally formulaic but useful: ML focus × external domain × mechanism/task.
    """
    queries: List[str] = []
    for ml in ml_focus:
        for d in domains:
            queries.append(f'{ml} machine learning {d} mechanisms')
    for ml in ml_focus:
        for m in mechanisms:
            queries.append(f'{ml} {m} algorithm learning')
    for t in tasks:
        for d in domains:
            queries.append(f'{t} {d} mechanism machine learning')
    # Generic broad fallbacks
    queries.extend([
        "traditional machine learning cross-disciplinary algorithm discovery",
        "machine learning algorithms inspired by biology physics neuroscience economics control theory",
        "bio-inspired physics-inspired traditional machine learning algorithms",
    ])
    # Deduplicate while preserving order.
    seen = set()
    out = []
    for q in queries:
        q = clean_text(q)
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out[:max_queries]


def fetch_from_sources(
    queries: List[str],
    sources: List[str],
    per_query: int = 10,
    openalex_mailto: str | None = None,
    timeout: int = 30,
) -> List[PaperRecord]:
    """Fetch papers from selected no-LLM scholarly APIs."""
    all_papers: List[PaperRecord] = []
    errors = []
    for q in queries:
        for src in sources:
            try:
                if src == "OpenAlex":
                    all_papers.extend(fetch_openalex(q, max_results=per_query, mailto=openalex_mailto, timeout=timeout))
                elif src == "Semantic Scholar":
                    all_papers.extend(fetch_semantic_scholar(q, max_results=per_query, timeout=timeout))
                elif src == "arXiv":
                    all_papers.extend(fetch_arxiv(q, max_results=per_query, timeout=timeout))
            except Exception as e:
                errors.append(f"{src} failed for '{q}': {e}")
    papers = dedupe_papers(all_papers)
    # Attach errors as synthetic records? No. UI can show exceptions from caller if needed.
    return papers
