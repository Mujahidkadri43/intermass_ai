from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from app.auth import (
    REQUIRED_EMAIL_DOMAIN,
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    generate_oauth_state,
    generate_otp_code,
    get_current_user,
    hash_password,
    is_microsoft_sso_enabled,
    require_authenticated_user,
    send_auth_email,
    sign_session,
    validate_intermass_email,
    verify_password,
    verify_session,
)
from app.cloud_sync import add_sync_source, get_sync_status, list_sync_sources, remove_sync_source, sync_all_sources
from app.config import AUDIT_LOG_PATH, BASE_DIR, DEPARTMENTS, KNOWLEDGE_BASE_DIR, get_llm_provider
from app.database import (
    add_message,
    bind_attachments_to_conversation,
    create_conversation,
    create_user,
    delete_all_conversations,
    delete_attachment,
    delete_conversation,
    get_attachments_for_conversation,
    get_conversation,
    get_user_by_email,
    init_db,
    list_conversations,
    mark_user_verified,
    rename_conversation,
    save_attachment,
    set_reset_code,
    set_verification_code,
    update_user_password,
)
from app.document_processor import process_uploaded_file
from app.image_gen import generate_ai_image
from app.llm_client import generate_answer
from app.mcp_bridge import execute_mcp_tool, list_tools_for_department
from app.rag import SUPPORTED_EXTENSIONS, LocalRAGEngine
from app.url_ingestor import fetch_and_save_url, sync_url_or_folder

load_dotenv()
init_db()

APP_VERSION = "3.0.0"
rag_engine = LocalRAGEngine()
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"
ASSETS_DIR = STATIC_DIR / "assets"
ENV_PATH = BASE_DIR / ".env"

URL_IN_CHAT_RE = re.compile(r"https?://[^\s<>\"']+")
IMAGE_GEN_RE = re.compile(
    r"(create\s+(?:an?\s+)?image|generate\s+(?:an?\s+)?image|make\s+(?:an?\s+)?image|draw\s+an?\s+)",
    re.IGNORECASE,
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()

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


# ---- Request Schemas ----
class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5)
    password: str = Field(..., min_length=8, max_length=128)


class VerifyEmailRequest(BaseModel):
    email: str = Field(..., min_length=5)
    code: str = Field(..., min_length=4, max_length=12)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5)
    password: str = Field(..., min_length=1, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5)


class ResetPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5)
    code: str = Field(..., min_length=4, max_length=12)
    new_password: str = Field(..., min_length=8, max_length=128)


class RenameConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class AttachmentUploadJsonRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    content_base64: str = Field(..., min_length=1)
    mime_type: str | None = None
    conversation_id: str | None = None


class ChatRequest(BaseModel):
    query: str = ""
    department: str = Field("bim")
    conversation_id: str | None = None
    attachment_ids: list[str] = Field(default_factory=list)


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


class SyncSourceRequest(BaseModel):
    department: str
    url: str = Field(..., min_length=8)
    label: str = ""


class SettingsRequest(BaseModel):
    provider: str = Field("gemini")
    gemini_api_key: str | None = None
    gemini_model: str = Field("gemini-2.5-flash")
    gemini_image_model: str = Field("gemini-2.5-flash-image")
    openrouter_api_key: str | None = None
    openrouter_model: str = Field("openrouter/free")
    admin_pin: str | None = None


# ---- Helpers ----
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


# ---- Static & Core Routes ----
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/static/assets/{asset_name}")
def get_asset(asset_name: str) -> FileResponse:
    safe = Path(asset_name).name
    target = ASSETS_DIR / safe
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(str(target))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": APP_VERSION,
        "indexed_chunks": len(rag_engine.chunks),
        "provider": get_llm_provider(),
        "required_domain": REQUIRED_EMAIL_DOMAIN,
    }


# ---- Authentication Routes (Strict @intermass.ae) ----
@app.get("/api/auth/me")
def auth_me(request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    return {
        "authenticated": bool(user),
        "required_domain": REQUIRED_EMAIL_DOMAIN,
        "microsoft_sso_enabled": is_microsoft_sso_enabled(),
        "user": (
            {"id": user["user_id"], "email": user["email"], "name": user.get("name", user["email"])}
            if user
            else None
        ),
    }


@app.post("/auth/register")
def register(req: RegisterRequest) -> dict[str, Any]:
    email = validate_intermass_email(req.email)
    existing = get_user_by_email(email)
    if existing and existing["is_verified"]:
        raise HTTPException(status_code=409, detail="An account with this @intermass.ae email already exists. Please sign in.")

    code, expires = generate_otp_code()
    pw_hash = hash_password(req.password)
    if existing:
        update_user_password(existing["id"], pw_hash)
        set_verification_code(existing["id"], code, expires)
    else:
        create_user(
            email=email,
            full_name=req.full_name,
            password_hash=pw_hash,
            is_verified=False,
            verification_code=code,
            verification_expires=expires,
            auth_method="password",
        )

    sent = send_auth_email(
        to_email=email,
        subject="Verify your Intermass AI account",
        body=f"Welcome to Intermass AI.\n\nYour 6-digit verification code is: {code}\n\nThis code expires in 15 minutes.",
    )
    payload: dict[str, Any] = {
        "status": "verification_required",
        "email": email,
        "email_sent": sent,
        "message": (
            f"A 6-digit verification code has been sent to {email}."
            if sent
            else f"SMTP email is not configured on this server yet. Use verification code {code} below to activate {email}."
        ),
    }
    if not sent:
        payload["verification_code_preview"] = code
    return payload


@app.post("/auth/verify-email")
def verify_email(req: VerifyEmailRequest, request: Request, response: Response) -> dict[str, Any]:
    email = validate_intermass_email(req.email)
    user = get_user_by_email(email)
    if not user:
        raise HTTPException(status_code=404, detail="Account not found. Please register first.")
    if not user.get("verification_code") or user["verification_code"] != req.code.strip():
        raise HTTPException(status_code=400, detail="Invalid verification code. Please check and try again.")
    if int(user.get("verification_expires") or 0) < int(time.time()):
        raise HTTPException(status_code=400, detail="Verification code expired. Please register again to get a new code.")

    mark_user_verified(user["id"])
    token = sign_session({"user_id": user["id"], "email": user["email"], "name": user["full_name"], "auth_method": "password"})
    _set_session_cookie(response, token, request)
    return {
        "status": "verified",
        "user": {"id": user["id"], "email": user["email"], "name": user["full_name"]},
    }


@app.post("/auth/login")
def login(req: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
    email = validate_intermass_email(req.email)
    user = get_user_by_email(email)
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user["is_verified"]:
        code, expires = generate_otp_code()
        set_verification_code(user["id"], code, expires)
        sent = send_auth_email(
            to_email=email,
            subject="Verify your Intermass AI account",
            body=f"Your Intermass AI verification code is: {code}",
        )
        detail = (
            "Please verify your email before signing in. A new code was sent to your inbox."
            if sent
            else f"Please verify your email first using code: {code}"
        )
        raise HTTPException(status_code=403, detail=detail)

    token = sign_session({"user_id": user["id"], "email": user["email"], "name": user["full_name"], "auth_method": user["auth_method"]})
    _set_session_cookie(response, token, request)
    return {
        "status": "ok",
        "user": {"id": user["id"], "email": user["email"], "name": user["full_name"]},
    }


@app.post("/auth/forgot-password")
def forgot_password(req: ForgotPasswordRequest) -> dict[str, Any]:
    email = validate_intermass_email(req.email)
    user = get_user_by_email(email)
    if not user:
        raise HTTPException(status_code=404, detail="No Intermass AI account found for this @intermass.ae email.")
    code, expires = generate_otp_code()
    set_reset_code(user["id"], code, expires)
    sent = send_auth_email(
        to_email=email,
        subject="Intermass AI Password Reset Code",
        body=f"Your Intermass AI password reset code is: {code}\n\nThis code expires in 15 minutes.",
    )
    payload: dict[str, Any] = {
        "status": "reset_code_sent",
        "email": email,
        "email_sent": sent,
        "message": (
            f"Password reset code sent to {email}."
            if sent
            else f"SMTP email is not configured yet. Use reset code {code} to set a new password."
        ),
    }
    if not sent:
        payload["reset_code_preview"] = code
    return payload


@app.post("/auth/reset-password")
def reset_password(req: ResetPasswordRequest) -> dict[str, Any]:
    email = validate_intermass_email(req.email)
    user = get_user_by_email(email)
    if not user or not user.get("reset_code") or user["reset_code"] != req.code.strip():
        raise HTTPException(status_code=400, detail="Invalid password reset code.")
    if int(user.get("reset_expires") or 0) < int(time.time()):
        raise HTTPException(status_code=400, detail="Password reset code has expired. Please request a new one.")

    update_user_password(user["id"], hash_password(req.new_password))
    return {"status": "password_updated", "message": "Password updated successfully. You can now sign in."}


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

    email = validate_intermass_email(me.get("mail") or me.get("userPrincipalName") or "")
    name = (me.get("displayName") or email.split("@", 1)[0]).strip()
    user = get_user_by_email(email)
    if not user:
        user = create_user(
            email=email,
            full_name=name,
            password_hash=hash_password(os.urandom(16).hex()),
            is_verified=True,
            auth_method="microsoft365",
        )
    elif not user["is_verified"]:
        mark_user_verified(user["id"])

    session_token = sign_session({"user_id": user["id"], "email": user["email"], "name": user["full_name"], "auth_method": "microsoft365"})
    resp = RedirectResponse(url="/", status_code=302)
    _set_session_cookie(resp, session_token, request)
    return resp


# ---- Conversations & Attachments (Strictly Private Per Authenticated User) ----
@app.get("/api/conversations")
def api_list_conversations(user: dict[str, Any] = Depends(require_authenticated_user)) -> list[dict[str, Any]]:
    return list_conversations(user["user_id"])


@app.get("/api/conversations/{conversation_id}")
def api_get_conversation(conversation_id: str, user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    conv = get_conversation(user["user_id"], conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@app.patch("/api/conversations/{conversation_id}")
def api_rename_conversation(
    conversation_id: str,
    req: RenameConversationRequest,
    user: dict[str, Any] = Depends(require_authenticated_user),
) -> dict[str, Any]:
    updated = rename_conversation(user["user_id"], conversation_id, req.title)
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return updated


@app.delete("/api/conversations/{conversation_id}")
def api_delete_conversation(conversation_id: str, user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, str]:
    if not delete_conversation(user["user_id"], conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "deleted"}


@app.delete("/api/conversations")
def api_clear_conversations(user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, str]:
    delete_all_conversations(user["user_id"])
    return {"status": "cleared"}


@app.post("/api/attachments/upload_json")
def api_upload_attachment_json(
    req: AttachmentUploadJsonRequest,
    user: dict[str, Any] = Depends(require_authenticated_user),
) -> dict[str, Any]:
    try:
        raw = base64.b64decode(req.content_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid file upload encoding.") from exc

    try:
        processed = process_uploaded_file(req.filename, raw, req.mime_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved = save_attachment(
        user_id=user["user_id"],
        filename=processed["filename"],
        ext=processed["ext"],
        mime_type=processed["mime_type"],
        file_size=processed["file_size"],
        file_kind=processed["file_kind"],
        extracted_text=processed["extracted_text"],
        image_b64=processed["image_b64"],
        summary_meta=processed["summary_meta"],
        conversation_id=req.conversation_id,
    )
    return saved


@app.delete("/api/attachments/{attachment_id}")
def api_delete_attachment(attachment_id: str, user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, str]:
    delete_attachment(user["user_id"], attachment_id)
    return {"status": "deleted"}


# ---- Departments, Settings & Knowledge Base Sync ----
@app.get("/api/departments")
def get_departments(_user: dict[str, Any] = Depends(require_authenticated_user)) -> list[dict[str, Any]]:
    return [{"id": cfg.id, "name": cfg.name, "allowed_kb_folders": list(cfg.allowed_kb_folders)} for cfg in DEPARTMENTS.values()]


@app.get("/api/settings")
def get_settings(_user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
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
def update_settings(req: SettingsRequest, _user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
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


@app.get("/api/sync/sources")
def api_list_sync_sources(_user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    return get_sync_status()


@app.post("/api/sync/sources")
async def api_add_sync_source(req: SyncSourceRequest, _user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    try:
        add_sync_source(req.department, req.url, req.label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    sync_res = await sync_all_sources(rag_engine)
    return {**get_sync_status(), **sync_res}


@app.delete("/api/sync/sources")
def api_remove_sync_source(department: str, url: str, _user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    remove_sync_source(department, url)
    return get_sync_status()


@app.post("/api/sync/now")
async def api_sync_now(_user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    sync_res = await sync_all_sources(rag_engine)
    return {**get_sync_status(), **sync_res}


@app.post("/api/upload_json")
def upload_document_json(req: UploadBase64Request, _user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    if req.department not in DEPARTMENTS and req.department != "general":
        raise HTTPException(status_code=400, detail=f"Invalid department folder: {req.department}")
    safe_name = Path(req.filename.strip()).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported KB format '{suffix}'.")
    raw = base64.b64decode(req.content_base64)
    target_dir = KNOWLEDGE_BASE_DIR / req.department
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / safe_name).write_bytes(raw)
    total_chunks = rag_engine.rebuild_index()
    after_count = sum(1 for c in rag_engine.chunks if c.department == req.department and c.filename == safe_name)
    return {"status": "indexed", "file": f"{req.department}/{safe_name}", "added_chunks": after_count, "total_chunks": total_chunks}


@app.post("/api/ingest_url")
async def ingest_url(req: IngestUrlRequest, _user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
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
    return {
        "status": "indexed",
        "file": f"{req.department}/{result['filename']}" if not result.get("is_folder") else f"{req.department}/({len(files)} files synced)",
        "total_chunks": total_chunks,
    }


# ---- Main Chat Route ----
@app.post("/api/chat")
async def chat(req: ChatRequest, user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    dept_cfg = DEPARTMENTS.get(req.department)
    if not dept_cfg:
        raise HTTPException(status_code=400, detail=f"Unknown department: {req.department}")

    query_text = req.query.strip()
    if not query_text and not req.attachment_ids:
        raise HTTPException(status_code=400, detail="Please enter a message or attach a document.")

    effective_query = query_text or "Please analyze, summarize, and highlight key findings from the attached document(s)."
    user_id = user["user_id"]

    # Resolve or create private conversation
    conv = get_conversation(user_id, req.conversation_id) if req.conversation_id else None
    if not conv:
        title_seed = query_text or "Document Analysis"
        conv = create_conversation(user_id, title_seed[:52], req.department)
        conv["messages"] = []
    conv_id = conv["id"]

    # Bind any newly uploaded attachments to this conversation
    if req.attachment_ids:
        bind_attachments_to_conversation(user_id, req.attachment_ids, conv_id)

    all_attachments = get_attachments_for_conversation(user_id, conv_id, req.attachment_ids)
    new_att_meta = [
        {
            "id": a["id"],
            "filename": a["filename"],
            "ext": a["ext"],
            "file_kind": a["file_kind"],
            "summary_meta": a["summary_meta"],
            "file_size": a["file_size"],
        }
        for a in all_attachments
        if a["id"] in set(req.attachment_ids)
    ]

    # Build prior history from persisted conversation
    prior_history = [{"role": m["role"], "text": m["text"]} for m in conv.get("messages", [])[-10:]]

    # Save user message
    add_message(
        conversation_id=conv_id,
        role="user",
        content=query_text or f"Uploaded {len(new_att_meta)} file(s) for analysis.",
        attachments=new_att_meta,
    )

    # Check if explicit image generation request (when no documents are attached)
    if not req.attachment_ids and IMAGE_GEN_RE.search(effective_query):
        tool_result = await generate_ai_image(effective_query)
        if not tool_result.get("image_data_url") and not tool_result.get("svg"):
            svg_fallback = execute_mcp_tool("create_graphic_design", req.department, {"title": "Intermass Visual", "subtitle": effective_query[:60]})
            tool_result["svg"] = svg_fallback["svg"]
        answer_text = f"Here is your generated design for **{tool_result.get('prompt', effective_query)}**. You can download it below."
        provider_name = tool_result.get("provider", "image-gen")
        add_message(conversation_id=conv_id, role="assistant", content=answer_text, tool_result=tool_result, provider=provider_name)
        return {
            "conversation_id": conv_id,
            "conversation_title": conv["title"],
            "department": dept_cfg.name,
            "provider": provider_name,
            "answer": answer_text,
            "sources": [],
            "attachments": new_att_meta,
            "tool_result": tool_result,
        }

    rag_hits = rag_engine.search(effective_query, department_id=req.department, top_k=4)

    web_results: list[dict[str, str]] = []
    pasted_urls = URL_IN_CHAT_RE.findall(effective_query)
    if pasted_urls:
        try:
            fetched = await fetch_and_save_url(pasted_urls[0], req.department)
            rag_engine.rebuild_index()
            saved_text = (
                fetched["path"].read_text(encoding="utf-8", errors="ignore")[:2400]
                if fetched["path"].suffix in {".txt", ".md", ".csv"}
                else f"Saved {fetched['filename']}"
            )
            web_results.append({"title": fetched["filename"], "url": pasted_urls[0], "snippet": saved_text})
        except Exception as exc:
            web_results.append({"title": "Link Notice", "url": pasted_urls[0], "snippet": str(exc)})

    try:
        llm_out = await generate_answer(
            system_prompt=dept_cfg.system_prompt,
            user_query=effective_query,
            rag_chunks=rag_hits,
            web_results=web_results,
            history=prior_history,
            attachments=all_attachments,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    add_message(
        conversation_id=conv_id,
        role="assistant",
        content=llm_out["answer"],
        sources=rag_hits,
        provider=llm_out["provider"],
    )

    _write_audit_log(
        {
            "user_email": user["email"],
            "department": req.department,
            "conversation_id": conv_id,
            "query": effective_query[:200],
            "attachments": [a["filename"] for a in new_att_meta],
            "sources": [h["doc_id"] for h in rag_hits],
            "provider": llm_out["provider"],
        }
    )

    return {
        "conversation_id": conv_id,
        "conversation_title": conv["title"],
        "department": dept_cfg.name,
        "provider": llm_out["provider"],
        "answer": llm_out["answer"],
        "sources": rag_hits,
        "attachments": new_att_meta,
        "tool_result": None,
    }
