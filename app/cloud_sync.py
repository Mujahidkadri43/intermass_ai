from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import DEPARTMENTS, KNOWLEDGE_BASE_DIR
from app.rag import LocalRAGEngine
from app.url_ingestor import sync_url_or_folder

SYNC_CONFIG_PATH = KNOWLEDGE_BASE_DIR / "sync_sources.json"

_sync_state: dict[str, Any] = {
    "last_sync_at": None,
    "last_summary": [],
}


def _parse_env_sources() -> list[dict[str, str]]:
    raw = os.getenv("CLOUD_SYNC_SOURCES", "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            data = json.loads(raw)
            out: list[dict[str, str]] = []
            for item in data:
                dept = str(item.get("department", "general")).strip().lower()
                url = str(item.get("url", "")).strip()
                label = str(item.get("label", "")).strip()
                if url and (dept in DEPARTMENTS or dept == "general"):
                    out.append({"department": dept, "url": url, "label": label or url[:50], "source": "env"})
            return out
        except Exception:
            return []

    out = []
    for part in raw.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        dept, url = part.split("=", 1)
        dept = dept.strip().lower()
        url = url.strip()
        if url and (dept in DEPARTMENTS or dept == "general"):
            out.append({"department": dept, "url": url, "label": f"{dept} cloud link", "source": "env"})
    return out


def _read_file_sources() -> list[dict[str, str]]:
    if not SYNC_CONFIG_PATH.exists():
        return []
    try:
        data = json.loads(SYNC_CONFIG_PATH.read_text(encoding="utf-8"))
        return [
            {
                "department": str(x.get("department", "general")).strip().lower(),
                "url": str(x.get("url", "")).strip(),
                "label": str(x.get("label", "")).strip() or str(x.get("url", ""))[:50],
                "source": "saved",
            }
            for x in data
            if str(x.get("url", "")).strip()
        ]
    except Exception:
        return []


def list_sync_sources() -> list[dict[str, str]]:
    env_sources = _parse_env_sources()
    file_sources = _read_file_sources()
    seen: set[tuple[str, str]] = set()
    combined: list[dict[str, str]] = []
    for item in [*env_sources, *file_sources]:
        key = (item["department"], item["url"])
        if key not in seen:
            seen.add(key)
            combined.append(item)
    return combined


def add_sync_source(department: str, url: str, label: str = "") -> list[dict[str, str]]:
    clean_dept = department.strip().lower()
    if clean_dept not in DEPARTMENTS and clean_dept != "general":
        raise ValueError(f"Invalid department: {department}")
    clean_url = url.strip()
    if not clean_url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    existing = _read_file_sources()
    if not any(x["department"] == clean_dept and x["url"] == clean_url for x in existing):
        existing.append(
            {
                "department": clean_dept,
                "url": clean_url,
                "label": label.strip() or clean_url[:50],
            }
        )
        SYNC_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        SYNC_CONFIG_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return list_sync_sources()


def remove_sync_source(department: str, url: str) -> list[dict[str, str]]:
    existing = _read_file_sources()
    filtered = [x for x in existing if not (x["department"] == department and x["url"] == url)]
    SYNC_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    SYNC_CONFIG_PATH.write_text(json.dumps(filtered, indent=2), encoding="utf-8")
    return list_sync_sources()


def get_sync_status() -> dict[str, Any]:
    return {
        "sources": list_sync_sources(),
        "last_sync_at": _sync_state["last_sync_at"],
        "last_summary": _sync_state["last_summary"],
        "interval_minutes": int(os.getenv("CLOUD_SYNC_INTERVAL_MINUTES", "15") or "15"),
    }


async def sync_all_sources(rag_engine: LocalRAGEngine) -> dict[str, Any]:
    sources = list_sync_sources()
    summary: list[dict[str, Any]] = []
    for src in sources:
        try:
            res = await sync_url_or_folder(src["url"], src["department"])
            summary.append(
                {
                    "department": src["department"],
                    "label": src["label"],
                    "status": "ok",
                    "files_synced": len(res.get("files", [])),
                    "files": res.get("files", []),
                    "errors": res.get("errors", []),
                }
            )
        except Exception as exc:
            summary.append(
                {
                    "department": src["department"],
                    "label": src["label"],
                    "status": "error",
                    "error": str(exc),
                }
            )

    total_chunks = rag_engine.rebuild_index()
    _sync_state["last_sync_at"] = datetime.now(timezone.utc).isoformat()
    _sync_state["last_summary"] = summary
    return {
        "last_sync_at": _sync_state["last_sync_at"],
        "total_chunks": total_chunks,
        "summary": summary,
    }
