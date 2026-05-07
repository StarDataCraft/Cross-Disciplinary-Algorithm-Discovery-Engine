from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import requests

from models import PaperRecord


def parse_papers(raw: str) -> List[PaperRecord]:
    raw = raw.strip()
    if not raw:
        return []

    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("papers") or data.get("results") or data.get("data") or [data]
        papers = []
        for x in data:
            papers.append(
                PaperRecord(
                    title=str(x.get("title", "Untitled")),
                    abstract=str(x.get("abstract", x.get("summary", ""))),
                    domain_hint=x.get("domain_hint") or x.get("domain") or x.get("category"),
                    url=x.get("url") or x.get("link"),
                    source=x.get("source", "manual_json"),
                    year=x.get("year"),
                    authors=x.get("authors") or [],
                )
            )
        return papers
    except Exception:
        pass

    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    papers = []
    for i, block in enumerate(blocks, 1):
        lines = [z.strip() for z in block.splitlines() if z.strip()]
        title = lines[0] if lines else f"Manual Paper {i}"
        abstract = " ".join(lines[1:]) if len(lines) > 1 else block
        papers.append(PaperRecord(title=title, abstract=abstract, source="manual_text"))
    return papers


def call_research_api(api_url: str, query: str, max_papers: int = 20, timeout: int = 60) -> List[PaperRecord]:
    payload = {"query": query, "max_papers": max_papers}
    r = requests.post(api_url, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict):
        items = data.get("papers") or data.get("results") or data.get("data") or []
    elif isinstance(data, list):
        items = data
    else:
        items = []
    return parse_papers(json.dumps(items))
