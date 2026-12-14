from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import httpx

from app.config import KNOWLEDGE_BASE_DIR
from app.rag import SUPPORTED_EXTENSIONS

SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")


def normalize_cloud_url(url: str) -> tuple[str, str]:
    """Convert Google Drive/Docs/Sheets/OneDrive share links into direct download URLs.

    Returns (download_url, suggested_extension).
    """
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    path = parsed.path

    # Google Docs
    m = re.search(r"docs\.google\.com/document/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return f"https://docs.google.com/document/d/{m.group(1)}/export?format=txt", ".txt"

    # Google Sheets
    m = re.search(r"docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv", ".csv"

    # Google Slides
    m = re.search(r"docs\.google\.com/presentation/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return f"https://docs.google.com/presentation/d/{m.group(1)}/export/pdf", ".pdf"

    # Google Drive file link
    m = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return f"https://drive.google.com/uc?export=download&id={m.group(1)}", ""

    if "drive.google.com" in host and "id=" in parsed.query:
        qs = parse_qs(parsed.query)
        if "id" in qs and qs["id"]:
            return f"https://drive.google.com/uc?export=download&id={qs['id'][0]}", ""

    # OneDrive / SharePoint
    if "onedrive.live.com" in host or "sharepoint.com" in host:
        qs = parse_qs(parsed.query)
        qs["download"] = ["1"]
        new_query = urlencode(qs, doseq=True)
        return urlunparse(parsed._replace(query=new_query)), ""

    ext = Path(path).suffix.lower()
    return url.strip(), ext if ext in SUPPORTED_EXTENSIONS else ""


def _html_to_text(raw_html: str) -> str:
    cleaned = SCRIPT_STYLE_RE.sub(" ", raw_html)
    cleaned = re.sub(r"</(p|div|li|h[1-6]|tr|br)[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
    text = TAG_RE.sub(" ", cleaned)
    text = html.unescape(text)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _guess_filename(resp: httpx.Response, url: str, fallback_ext: str, custom_name: str | None) -> str:
    if custom_name and custom_name.strip():
        name = Path(custom_name.strip()).name
        if Path(name).suffix.lower() in SUPPORTED_EXTENSIONS:
            return name
        return f"{name}{fallback_ext or '.txt'}"

    cd = resp.headers.get("content-disposition", "")
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\n]+)"?', cd, re.IGNORECASE)
    if m:
        name = Path(m.group(1).strip()).name
        if Path(name).suffix.lower() in SUPPORTED_EXTENSIONS:
            return name

    url_name = Path(urlparse(str(resp.url)).path).name
    if url_name and Path(url_name).suffix.lower() in SUPPORTED_EXTENSIONS:
        return url_name

    ctype = resp.headers.get("content-type", "").lower()
    if "pdf" in ctype:
        ext = ".pdf"
    elif "wordprocessingml" in ctype:
        ext = ".docx"
    elif "spreadsheetml" in ctype:
        ext = ".xlsx"
    elif "csv" in ctype:
        ext = ".csv"
    else:
        ext = fallback_ext or ".txt"

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", urlparse(url).netloc or "web_doc").strip("_")
    return f"{slug}_import{ext}"


async def fetch_and_save_url(url: str, department: str, custom_name: str | None = None) -> dict[str, Any]:
    target_url, suggested_ext = normalize_cloud_url(url)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        )
    }

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        resp = await client.get(target_url, headers=headers)
        # Handle 1drv.ms redirect to onedrive.live.com by appending download=1
        final_host = urlparse(str(resp.url)).netloc.lower()
        if ("onedrive.live.com" in final_host or "sharepoint.com" in final_host) and "download=1" not in str(resp.url):
            dl_url, _ = normalize_cloud_url(str(resp.url))
            resp = await client.get(dl_url, headers=headers)
        resp.raise_for_status()

    ctype = resp.headers.get("content-type", "").lower()
    body_preview = resp.text[:2500].lower() if "text" in ctype or "html" in ctype else ""
    if "text/html" in ctype and any(
        marker in body_preview for marker in ("accounts.google.com", "login.microsoftonline.com", "sign in to continue")
    ):
        raise PermissionError(
            "This link requires sign-in. Set sharing to 'Anyone with the link can view' or upload the file directly."
        )

    filename = _guess_filename(resp, url, suggested_ext, custom_name)
    target_dir = KNOWLEDGE_BASE_DIR / department
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename

    if "text/html" in ctype and not filename.endswith((".pdf", ".docx", ".xlsx", ".csv")):
        extracted = _html_to_text(resp.text)
        if not filename.endswith((".txt", ".md")):
            filename = f"{Path(filename).stem}.txt"
            target_path = target_dir / filename
        target_path.write_text(extracted, encoding="utf-8")
    else:
        target_path.write_bytes(resp.content)

    return {"filename": filename, "path": target_path, "resolved_url": str(resp.url)}
