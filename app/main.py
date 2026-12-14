from __future__ import annotations

import base64
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.config import AUDIT_LOG_PATH, BASE_DIR, DEPARTMENTS, KNOWLEDGE_BASE_DIR, get_llm_provider
from app.image_gen import generate_ai_image
from app.llm_client import generate_answer
from app.mcp_bridge import execute_mcp_tool, list_tools_for_department
from app.rag import SUPPORTED_EXTENSIONS, LocalRAGEngine
from app.url_ingestor import fetch_and_save_url
from app.web_search import search_web

load_dotenv()

APP_VERSION = "1.9.5"
app = FastAPI(title="Intermass AI Portal", version=APP_VERSION)
rag_engine = LocalRAGEngine()
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
ENV_PATH = BASE_DIR / ".env"
URL_IN_CHAT_RE = re.compile(r"https?://[^\s<>\"']+")
ORG_GRAPHIC_RE = re.compile(
    r"(org(?:anization)?\s*chart|graphic\s*design|create_graphic_design|reate_graphic_design|diagram)",
    re.IGNORECASE,
)
IMAGE_GEN_RE = re.compile(
    r"(create\s+(?:an?\s+)?image|generate\s+(?:an?\s+)?image|make\s+(?:an?\s+)?image|draw\s+|render\s+|poster|logo)",
    re.IGNORECASE,
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    department: str = Field("bim")
    user_email: str = Field("mujahid.kadri@intermass.ae")
    tool_name: str | None = None
    tool_params: dict[str, Any] = Field(default_factory=dict)
    enable_web_search: bool = False
    history: list[dict[str, str]] = Field(default_factory=list)


class IngestRequest(BaseModel):
    department: str
    filename: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class UploadBase64Request(BaseModel):
    department: str
    filename: str = Field(..., min_length=1)
    content_base64: str = Field(..., min_length=1)


class IngestUrlRequest(BaseModel):
    department: str
    url: str = Field(..., min_length=8)
    filename: str | None = None


class SettingsRequest(BaseModel):
    provider: str = Field("gemini")
    gemini_api_key: str | None = None
    gemini_model: str = Field("gemini-2.5-flash")
    gemini_image_model: str = Field("gemini-2.5-flash-image")
    openrouter_api_key: str | None = None
    openrouter_model: str = Field("openrouter/free")
    admin_pin: str | None = None


def _mask_secret(secret: str) -> str:
    s = secret.strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def _persist_env_updates(updates: dict[str, str]) -> None:
    lines: list[str] = []
    if ENV_PATH.exists():
        raw = ENV_PATH.read_text(encoding="utf-8-sig", errors="ignore")
        lines = raw.splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            new_lines.append(f"{key}={remaining.pop(key)}")
        else:
            new_lines.append(line)
    for key, val in remaining.items():
        new_lines.append(f"{key}={val}")

    ENV_PATH.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")


def _write_audit_log(entry: dict[str, Any]) -> None:
    entry["timestamp"] = datetime.now(timezone.utc).isoformat()
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    provider = get_llm_provider()
    has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())
    return {
        "status": "ok",
        "version": APP_VERSION,
        "indexed_chunks": len(rag_engine.chunks),
        "provider": provider,
        "has_gemini_key": has_gemini,
    }


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    return {
        "provider": get_llm_provider(),
        "has_gemini_key": bool(gemini_key),
        "masked_gemini_key": _mask_secret(gemini_key),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        "gemini_image_model": os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image").strip() or "gemini-2.5-flash-image",
        "has_openrouter_key": bool(or_key),
        "masked_openrouter_key": _mask_secret(or_key),
        "openrouter_model": os.getenv("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free",
        "pin_required": bool(os.getenv("ADMIN_PIN", "").strip()),
    }


@app.post("/api/settings")
def update_settings(req: SettingsRequest) -> dict[str, Any]:
    expected_pin = os.getenv("ADMIN_PIN", "").strip()
    if expected_pin and (req.admin_pin or "").strip() != expected_pin:
        raise HTTPException(status_code=403, detail="Invalid Admin PIN.")

    provider = req.provider.strip().lower()
    if provider not in {"demo", "gemini", "openrouter", "ollama", "claude", "azure"}:
        raise HTTPException(status_code=400, detail=f"Unsupported provider: {provider}")

    updates: dict[str, str] = {
        "LLM_PROVIDER": provider,
        "GEMINI_MODEL": req.gemini_model.strip() or "gemini-2.5-flash",
        "GEMINI_IMAGE_MODEL": req.gemini_image_model.strip() or "gemini-2.5-flash-image",
        "OPENROUTER_MODEL": req.openrouter_model.strip() or "openrouter/free",
    }
    if req.gemini_api_key is not None and req.gemini_api_key.strip():
        updates["GEMINI_API_KEY"] = req.gemini_api_key.strip()
    if req.openrouter_api_key is not None and req.openrouter_api_key.strip():
        updates["OPENROUTER_API_KEY"] = req.openrouter_api_key.strip()

    for k, v in updates.items():
        os.environ[k] = v

    if provider == "gemini" and not os.getenv("GEMINI_API_KEY", "").strip():
        raise HTTPException(status_code=400, detail="Please paste your Google AI Studio API key.")
    if provider == "openrouter" and not os.getenv("OPENROUTER_API_KEY", "").strip():
        raise HTTPException(status_code=400, detail="Please paste your OpenRouter API key.")

    _persist_env_updates(updates)
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    return {
        "status": "saved",
        "provider": provider,
        "has_gemini_key": bool(gemini_key),
        "masked_gemini_key": _mask_secret(gemini_key),
        "gemini_model": os.environ["GEMINI_MODEL"],
        "gemini_image_model": os.environ["GEMINI_IMAGE_MODEL"],
        "has_openrouter_key": bool(or_key),
        "masked_openrouter_key": _mask_secret(or_key),
        "openrouter_model": os.environ["OPENROUTER_MODEL"],
    }


@app.get("/api/departments")
def get_departments() -> list[dict[str, Any]]:
    return [
        {
            "id": cfg.id,
            "name": cfg.name,
            "allowed_kb_folders": list(cfg.allowed_kb_folders),
            "tools": list_tools_for_department(cfg.id),
        }
        for cfg in DEPARTMENTS.values()
    ]


@app.get("/api/tools")
def get_tools(department: str = "bim") -> list[dict[str, str]]:
    if department not in DEPARTMENTS:
        raise HTTPException(status_code=400, detail=f"Unknown department: {department}")
    return list_tools_for_department(department)


@app.post("/api/ingest")
def ingest_document(req: IngestRequest) -> dict[str, Any]:
    if req.department not in DEPARTMENTS and req.department != "general":
        raise HTTPException(status_code=400, detail=f"Invalid department folder: {req.department}")
    safe_name = Path(req.filename.strip()).name
    if not safe_name.endswith((".md", ".txt")):
        safe_name = f"{safe_name}.md"
    target_dir = KNOWLEDGE_BASE_DIR / req.department
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name
    target_path.write_text(req.content, encoding="utf-8")
    total_chunks = rag_engine.rebuild_index()
    return {"status": "indexed", "file": f"{req.department}/{safe_name}", "total_chunks": total_chunks}


@app.post("/api/upload_json")
def upload_document_json(req: UploadBase64Request) -> dict[str, Any]:
    if req.department not in DEPARTMENTS and req.department != "general":
        raise HTTPException(status_code=400, detail=f"Invalid department folder: {req.department}")
    safe_name = Path(req.filename.strip()).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
    try:
        raw = base64.b64decode(req.content_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid file encoding.") from exc

    target_dir = KNOWLEDGE_BASE_DIR / req.department
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name
    target_path.write_bytes(raw)

    total_chunks = rag_engine.rebuild_index()
    after_count = sum(1 for c in rag_engine.chunks if c.department == req.department and c.filename == safe_name)

    warning = ""
    if after_count == 0:
        warning = "Saved file, but 0 text chunks were extracted (scanned image PDFs need OCR)."

    return {
        "status": "indexed",
        "file": f"{req.department}/{safe_name}",
        "added_chunks": after_count,
        "total_chunks": total_chunks,
        "warning": warning,
    }


@app.post("/api/ingest_url")
async def ingest_url(req: IngestUrlRequest) -> dict[str, Any]:
    if req.department not in DEPARTMENTS and req.department != "general":
        raise HTTPException(status_code=400, detail=f"Invalid department folder: {req.department}")
    try:
        result = await fetch_and_save_url(req.url, req.department, req.filename)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {exc}") from exc

    total_chunks = rag_engine.rebuild_index()
    fname = result["filename"]
    after_count = sum(1 for c in rag_engine.chunks if c.department == req.department and c.filename == fname)
    warning = "" if after_count > 0 else "Fetched link, but 0 text chunks were extracted."
    return {
        "status": "indexed",
        "file": f"{req.department}/{fname}",
        "added_chunks": after_count,
        "total_chunks": total_chunks,
        "warning": warning,
    }


@app.post("/api/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    dept_cfg = DEPARTMENTS.get(req.department)
    if not dept_cfg:
        raise HTTPException(status_code=400, detail=f"Unknown department: {req.department}")

    selected_tool = req.tool_name
    if not selected_tool:
        if ORG_GRAPHIC_RE.search(req.query):
            selected_tool = "create_graphic_design"
        elif IMAGE_GEN_RE.search(req.query):
            selected_tool = "generate_image"

    rag_hits = [] if selected_tool in {"generate_image", "create_graphic_design"} else rag_engine.search(req.query, department_id=req.department, top_k=4)

    web_results: list[dict[str, str]] = []
    web_error = ""
    if req.enable_web_search:
        web_payload = await search_web(req.query, max_results=5)
        web_results = web_payload["results"]
        web_error = web_payload["error"]

    pasted_urls = URL_IN_CHAT_RE.findall(req.query)
    if pasted_urls:
        try:
            fetched = await fetch_and_save_url(pasted_urls[0], req.department)
            rag_engine.rebuild_index()
            saved_text = fetched["path"].read_text(encoding="utf-8", errors="ignore")[:1800] if fetched["path"].suffix in {".txt", ".md", ".csv"} else f"Saved {fetched['filename']}"
            web_results.insert(0, {"title": fetched["filename"], "url": pasted_urls[0], "snippet": saved_text})
        except Exception as exc:
            web_results.insert(0, {"title": "Link Notice", "url": pasted_urls[0], "snippet": str(exc)})

    tool_result: dict[str, Any] | None = None
    if selected_tool == "generate_image":
        tool_result = await generate_ai_image(req.query)
        if not tool_result.get("image_data_url") and not tool_result.get("svg"):
            svg_fallback = execute_mcp_tool("create_graphic_design", req.department, {"title": "Intermass AI Visual", "subtitle": req.query[:60]})
            tool_result["svg"] = svg_fallback["svg"]
        return {
            "department": dept_cfg.name,
            "provider": tool_result.get("provider", "image-gen"),
            "answer": f"Here is your generated design for **{tool_result.get('prompt', req.query)}**. You can download it below in **JPEG**, **PNG**, or **SVG**.",
            "sources": [],
            "web_results": [],
            "web_error": "",
            "tool_result": tool_result,
        }
    elif selected_tool:
        try:
            tool_result = execute_mcp_tool(selected_tool, req.department, req.tool_params)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        llm_out = await generate_answer(
            system_prompt=dept_cfg.system_prompt,
            user_query=req.query,
            rag_chunks=rag_hits,
            tool_result=tool_result,
            web_results=web_results,
            history=req.history,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    _write_audit_log(
        {
            "user_email": req.user_email,
            "department": req.department,
            "query": req.query,
            "tool_name": selected_tool,
            "web_search": req.enable_web_search,
            "sources": [h["doc_id"] for h in rag_hits],
            "provider": llm_out["provider"],
        }
    )

    return {
        "department": dept_cfg.name,
        "provider": llm_out["provider"],
        "answer": llm_out["answer"],
        "sources": rag_hits,
        "web_results": web_results,
        "web_error": web_error,
        "tool_result": tool_result,
    }
