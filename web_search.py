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
LITE_LINK_RE = re.compile(
    r'<a[^>]+rel="nofollow"[^>]+href="([^"]+)"[^>]+class=['"]result-link['"][^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
LITE_SNIP_RE = re.compile(
    r'<td[^>]+class=['"]result-snippet['"][^>]*>(.*?)</td>',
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


def _parse_ddg_lite(raw_html: str, max_results: int = 5) -> list[dict[str, str]]:
    links = LITE_LINK_RE.findall(raw_html)
    snips = LITE_SNIP_RE.findall(raw_html)
    results: list[dict[str, str]] = []
    for idx, (href, raw_title) in enumerate(links[:max_results]):
        url = _extract_target_url(href)
        title = _clean_html(raw_title)
        snippet = _clean_html(snips[idx]) if idx < len(snips) else ""
        if title and url.startswith(("http://", "https://")):
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


async def search_web(query: str, max_results: int = 5) -> dict[str, Any]:
    """Perform a fast, resilient live web search (DDG HTML -> DDG Lite -> Wikipedia) without an API key."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    results: list[dict[str, str]] = []
    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
        # 1. DuckDuckGo HTML
        try:
            resp = await client.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=headers)
            if resp.status_code == 200:
                results = parse_ddg_html(resp.text, max_results=max_results)
        except Exception:
            pass

        # 2. DuckDuckGo Lite fallback
        if not results:
            try:
                resp = await client.post("https://lite.duckduckgo.com/lite/", data={"q": query}, headers=headers)
                if resp.status_code == 200:
                    results = _parse_ddg_lite(resp.text, max_results=max_results)
            except Exception:
                pass

        # 3. Wikipedia API fallback for factual/general topics
        if not results:
            try:
                resp = await client.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": min(max_results, 3)},
                    headers={"User-Agent": "IntermassAI/4.1 (https://intermass.com)"},
                )
                if resp.status_code == 200:
                    for item in (resp.json().get("query", {}).get("search") or [])[:max_results]:
                        title = item.get("title", "")
                        snip = _clean_html(item.get("snippet", ""))
                        if title:
                            results.append({
                                "title": f"{title} (Wikipedia)",
                                "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                                "snippet": snip,
                            })
            except Exception:
                pass

    return {"results": results, "error": "" if results else "No live web results found."}
