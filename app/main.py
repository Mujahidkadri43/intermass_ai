from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from app.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    generate_oauth_state,
    get_current_user,
    is_auth_required,
    is_email_allowed,
    is_microsoft_sso_enabled,
    is_passcode_login_enabled,
    require_authenticated_user,
    sign_session,
    verify_session,
)
from app.config import AUDIT_LOG_PATH, BASE_DIR, DEPARTMENTS, KNOWLEDGE_BASE_DIR, get_llm_provider
from app.image_gen import generate_ai_image
from app.llm_client import generate_answer
from app.mcp_bridge import execute_mcp_tool, list_tools_for_department
from app.rag import SUPPORTED_EXTENSIONS, LocalRAGEngine
from app.cloud_sync import add_sync_source, get_sync_status, list_sync_sources, remove_sync_source, sync_all_sources
from app.url_ingestor import fetch_and_save_url, sync_url_or_folder
from app.web_search import search_web

load_dotenv()

APP_VERSION = "2.1.0"
@asynccontextmanager
async def _lifespan(_app: FastAPI):
    async def _auto_sync_loop() -> None:
        interval_min = int(os.getenv("CLOUD_SYNC_INTERVAL_MINUTES", "15") or "15")
        if list_sync_sources():
            try:
                await sync_all_sources(rag_engine)
            except Exception:
                pass
        if interval_min <= 0:
            return
        while True:
            await asyncio.sleep(interval_min * 60)
            if list_sync_sources():
                try:
                    await sync_all_sources(rag_engine)
                except Exception:
                    pass

    task = asyncio.create_task(_auto_sync_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Intermass AI Portal", version=APP_VERSION, lifespan=_lifespan)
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


class PasscodeLoginRequest(BaseModel):
    email: str = Field(..., min_length=5)
    passcode: str = Field(..., min_length=1)


def _external_base_url(request: Request) -> str:
    configured = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if configured:
        return configured
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host", request.headers.get("host", request.url.netloc)).split(",")[0].strip()
    return f"{proto}://{host}"


def _set_session_cookie(response: Response, token: str, request: Request) -> None:
    is_https = _external_base_url(request).startswith("https://")
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https,
    )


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
        "auth_required": is_auth_required(),
    }


@app.get("/api/auth/me")
def auth_me(request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    return {
        "auth_required": is_auth_required(),
        "authenticated": bool(user),
        "user": {"email": user["email"], "name": user.get("name", user["email"]), "auth_method": user.get("auth_method", "")} if user else None,
        "microsoft_sso_enabled": is_microsoft_sso_enabled(),
        "passcode_login_enabled": is_passcode_login_enabled(),
    }


@app.post("/auth/login")
def passcode_login(req: PasscodeLoginRequest, request: Request, response: Response) -> dict[str, Any]:
    if not is_passcode_login_enabled():
        raise HTTPException(status_code=400, detail="Passcode login is not enabled on this server.")
    expected_passcode = os.getenv("TEAM_PASSCODE", "").strip()
    if req.passcode.strip() != expected_passcode:
        raise HTTPException(status_code=401, detail="Invalid team passcode.")
    email = req.email.strip().lower()
    if not is_email_allowed(email):
        raise HTTPException(status_code=403, detail="This email address is not authorized for Intermass AI.")

    display_name = email.split("@", 1)[0].replace(".", " ").title()
    token = sign_session({"email": email, "name": display_name, "auth_method": "passcode"})
    _set_session_cookie(response, token, request)
    return {"status": "ok", "user": {"email": email, "name": display_name, "auth_method": "passcode"}}


@app.post("/auth/logout")
def logout(response: Response) -> dict[str, str]:
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"status": "logged_out"}


@app.get("/auth/microsoft/login")
def microsoft_login(request: Request) -> RedirectResponse:
    if not is_microsoft_sso_enabled():
        raise HTTPException(status_code=400, detail="Microsoft 365 SSO is not configured on this server.")
    tenant = os.getenv("MICROSOFT_TENANT_ID", "").strip()
    client_id = os.getenv("MICROSOFT_CLIENT_ID", "").strip()
    redirect_uri = f"{_external_base_url(request)}/auth/microsoft/callback"
    state = generate_oauth_state()
    params = urlencode(
        {
            "client_id": client_id,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "response_mode": "query",
            "scope": "openid profile email User.Read",
            "state": state,
        }
    )
    return RedirectResponse(f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize?{params}")


@app.get("/auth/microsoft/callback")
async def microsoft_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
) -> RedirectResponse:
    if error:
        raise HTTPException(status_code=400, detail=f"Microsoft sign-in failed: {error_description or error}")
    if not code or not verify_session(state):
        raise HTTPException(status_code=400, detail="Invalid or expired Microsoft sign-in state.")

    tenant = os.getenv("MICROSOFT_TENANT_ID", "").strip()
    client_id = os.getenv("MICROSOFT_CLIENT_ID", "").strip()
    client_secret = os.getenv("MICROSOFT_CLIENT_SECRET", "").strip()
    redirect_uri = f"{_external_base_url(request)}/auth/microsoft/callback"

    async with httpx.AsyncClient(timeout=30.0) as client:
        token_resp = await client.post(
            f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
        if token_resp.status_code >= 400:
            raise HTTPException(status_code=401, detail=f"Microsoft token error: {token_resp.text[:250]}")
        access_token = token_resp.json().get("access_token", "")
        me_resp = await client.get(
            "https://graph.microsoft.com/v1.0/me",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if me_resp.status_code >= 400:
            raise HTTPException(status_code=401, detail=f"Microsoft Graph error: {me_resp.text[:250]}")
        me = me_resp.json()

    email = (me.get("mail") or me.get("userPrincipalName") or "").strip().lower()
    if not is_email_allowed(email):
        raise HTTPException(status_code=403, detail=f"Account '{email}' is not authorized.")
    name = (me.get("displayName") or email).strip()

    session_token = sign_session({"email": email, "name": name, "auth_method": "microsoft365"})
    resp = RedirectResponse(url="/", status_code=302)
    _set_session_cookie(resp, session_token, request)
    return resp


@app.get("/api/settings")
def get_settings(_user: dict[str, Any] | None = Depends(require_authenticated_user)) -> dict[str, Any]:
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
def update_settings(
    req: SettingsRequest,
    _user: dict[str, Any] | None = Depends(require_authenticated_user),
) -> dict[str, Any]:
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
def ingest_document(
    req: IngestRequest,
    _user: dict[str, Any] | None = Depends(require_authenticated_user),
) -> dict[str, Any]:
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
def upload_document_json(
    req: UploadBase64Request,
    _user: dict[str, Any] | None = Depends(require_authenticated_user),
) -> dict[str, Any]:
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



class SyncSourceRequest(BaseModel):
    department: str
    url: str = Field(..., min_length=8)
    label: str = ""


@app.get("/api/sync/sources")
def api_list_sync_sources(_user: dict[str, Any] | None = Depends(require_authenticated_user)) -> dict[str, Any]:
    return get_sync_status()


@app.post("/api/sync/sources")
async def api_add_sync_source(
    req: SyncSourceRequest,
    _user: dict[str, Any] | None = Depends(require_authenticated_user),
) -> dict[str, Any]:
    try:
        add_sync_source(req.department, req.url, req.label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    sync_res = await sync_all_sources(rag_engine)
    return {**get_sync_status(), **sync_res}


@app.delete("/api/sync/sources")
def api_remove_sync_source(
    department: str,
    url: str,
    _user: dict[str, Any] | None = Depends(require_authenticated_user),
) -> dict[str, Any]:
    remove_sync_source(department, url)
    return get_sync_status()


@app.post("/api/sync/now")
async def api_sync_now(_user: dict[str, Any] | None = Depends(require_authenticated_user)) -> dict[str, Any]:
    sync_res = await sync_all_sources(rag_engine)
    return {**get_sync_status(), **sync_res}


@app.post("/api/ingest_url")
async def ingest_url(
    req: IngestUrlRequest,
    _user: dict[str, Any] | None = Depends(require_authenticated_user),
) -> dict[str, Any]:
    if req.department not in DEPARTMENTS and req.department != "general":
        raise HTTPException(status_code=400, detail=f"Invalid department folder: {req.department}")
    try:
        result = await sync_url_or_folder(req.url, req.department, req.filename)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {exc}") from exc

    total_chunks = rag_engine.rebuild_index()
    files = result.get("files", [])
    fname = result["filename"]
    after_count = sum(1 for c in rag_engine.chunks if c.department == req.department and c.filename in files)
    warning = "" if after_count > 0 else "Fetched link, but 0 text chunks were extracted."
    if result.get("errors"):
        warning = (warning + " " if warning else "") + f"Skipped {len(result['errors'])} item(s)."
    return {
        "status": "indexed",
        "file": f"{req.department}/{fname}" if not result.get("is_folder") else f"{req.department}/({len(files)} files synced)",
        "files_synced": len(files),
        "added_chunks": after_count,
        "total_chunks": total_chunks,
        "warning": warning,
    }


@app.post("/api/chat")
async def chat(
    req: ChatRequest,
    user: dict[str, Any] | None = Depends(require_authenticated_user),
) -> dict[str, Any]:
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

    active_email = user["email"] if user else req.user_email
    _write_audit_log(
        {
            "user_email": active_email,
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
