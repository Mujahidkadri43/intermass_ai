from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

RESULT_BLOCK_RE = re.compile(
    r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?'
    r'(?:<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|<div[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>)',
    re.DOTALL | re.IGNORECASE,
)
TAG_RE = re.compile(r"<[^>]+>")


def _clean_html(raw: str) -> str:
    text = TAG_RE.sub("", raw or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _extract_target_url(href: str) -> str:
    if "uddg=" in href:
        qs = parse_qs(urlparse(href).query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    if href.startswith("//"):
        return f"https:{href}"
    return href


def parse_ddg_html(raw_html: str, max_results: int = 5) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for match in RESULT_BLOCK_RE.finditer(raw_html):
        href, raw_title, snip1, snip2 = match.groups()
        url = _extract_target_url(href)
        title = _clean_html(raw_title)
        snippet = _clean_html(snip1 or snip2 or "")
        if title and url.startswith(("http://", "https://")):
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


async def search_web(query: str, max_results: int = 5) -> dict[str, Any]:
    """Perform a live web search via DuckDuckGo HTML without requiring an API key."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        )
    }
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query},
                headers=headers,
            )
            resp.raise_for_status()
            results = parse_ddg_html(resp.text, max_results=max_results)
            return {"results": results, "error": ""}
    except Exception as exc:
        return {"results": [], "error": f"Web search unavailable: {exc}"}
