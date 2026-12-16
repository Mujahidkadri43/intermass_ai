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


def extract_google_folder_id(url: str) -> str | None:
    m = re.search(r"drive\.google\.com/drive/(?:u/\d+/)?folders/([a-zA-Z0-9_-]+)", url.strip())
    return m.group(1) if m else None


def parse_embedded_folder_html(raw_html: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    link_re = re.compile(
        r'<a[^>]+href="(https://(?:drive|docs)\.google\.com/(?:file/d/|document/d/|spreadsheets/d/|presentation/d/)([a-zA-Z0-9_-]+)[^"]*)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    for href, item_id, inner in link_re.findall(raw_html):
        if item_id in seen:
            continue
        seen.add(item_id)
        title = re.sub(r"<[^>]+>", " ", inner)
        title = html.unescape(re.sub(r"\s+", " ", title)).strip()
        items.append({"url": html.unescape(href), "name": title or f"drive_item_{item_id}"})
    return items


async def list_google_drive_folder(folder_id: str) -> list[dict[str, str]]:
    import os
    api_key = os.getenv("GOOGLE_DRIVE_API_KEY", "").strip()
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/125.0.0.0"}

    if api_key:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(
                "https://www.googleapis.com/drive/v3/files",
                params={
                    "q": f"'{folder_id}' in parents and trashed = false",
                    "fields": "files(id,name,mimeType)",
                    "pageSize": 50,
                    "key": api_key,
                },
            )
            if resp.status_code == 200:
                files = resp.json().get("files", [])
                out: list[dict[str, str]] = []
                for f in files:
                    fid = f["id"]
                    mime = f.get("mimeType", "")
                    if "folder" in mime:
                        continue
                    if mime == "application/vnd.google-apps.document":
                        furl = f"https://docs.google.com/document/d/{fid}/edit"
                    elif mime == "application/vnd.google-apps.spreadsheet":
                        furl = f"https://docs.google.com/spreadsheets/d/{fid}/edit"
                    elif mime == "application/vnd.google-apps.presentation":
                        furl = f"https://docs.google.com/presentation/d/{fid}/edit"
                    else:
                        furl = f"https://drive.google.com/file/d/{fid}/view"
                    out.append({"url": furl, "name": f.get("name", fid)})
                return out

    embed_url = f"https://drive.google.com/embeddedfolderview?id={folder_id}#list"
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        resp = await client.get(embed_url, headers=headers)
        resp.raise_for_status()
        if "accounts.google.com" in str(resp.url).lower():
            raise PermissionError("Google Drive folder requires sign-in. Set sharing to 'Anyone with the link can view'.")
        return parse_embedded_folder_html(resp.text)


async def sync_url_or_folder(url: str, department: str, custom_name: str | None = None) -> dict[str, Any]:
    folder_id = extract_google_folder_id(url)
    if not folder_id:
        res = await fetch_and_save_url(url, department, custom_name)
        return {"is_folder": False, "files": [res["filename"]], "errors": [], "filename": res["filename"], "path": res["path"]}

    entries = await list_google_drive_folder(folder_id)
    if not entries:
        raise ValueError("No accessible files found in this Google Drive folder. Check that sharing is 'Anyone with the link can view'.")

    saved_files: list[str] = []
    errors: list[str] = []
    for entry in entries[:40]:
        try:
            res = await fetch_and_save_url(entry["url"], department, entry.get("name"))
            saved_files.append(res["filename"])
        except Exception as exc:
            errors.append(f"{entry.get('name', 'file')}: {exc}")

    return {
        "is_folder": True,
        "files": saved_files,
        "errors": errors,
        "filename": saved_files[0] if saved_files else "folder_sync",
        "path": KNOWLEDGE_BASE_DIR / department,
    }
