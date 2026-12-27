"""Lightweight primary-source web scraper (pure stdlib, strict size & timeout caps).

Metaculus FutureEval empirical analyses found that direct primary-source web
scraping correlates strongly (r=0.43) with tournament leaderboard performance.
"""

from __future__ import annotations

import html
import re
import urllib.request
from dataclasses import dataclass

MAX_BYTES = 180_000
MAX_CHARS = 5000


@dataclass(frozen=True)
class ScrapedPage:
    url: str
    title: str
    text: str
    ok: bool
    error: str | None = None


def _html_to_text(raw_html: str) -> tuple[str, str]:
    title_m = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.I | re.S)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1)).strip()) if title_m else ""

    cleaned = re.sub(r"<(script|style|noscript|svg|header|footer|nav)\b[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n+", "\n", cleaned)
    return title, cleaned.strip()


def fetch_page_text(url: str, *, timeout: int = 12, max_chars: int = MAX_CHARS) -> ScrapedPage:
    """Safely fetch and extract readable text from a public resolution-source URL."""
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; madoka-forecast/0.2)",
                "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.1",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if not any(t in ctype for t in ("text/", "json", "xml", "xhtml")):
                return ScrapedPage(url=url, title="", text="", ok=False, error=f"non-text content-type: {ctype}")
            raw = resp.read(MAX_BYTES)
            decoded = raw.decode("utf-8", errors="replace")
            if "json" in ctype:
                return ScrapedPage(url=url, title="JSON", text=decoded[:max_chars], ok=True)
            title, text = _html_to_text(decoded)
            return ScrapedPage(url=url, title=title, text=text[:max_chars], ok=True)
    except Exception as exc:
        return ScrapedPage(url=url, title="", text="", ok=False, error=str(exc))
