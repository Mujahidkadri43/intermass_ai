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
from fastapi.responses import StreamingResponse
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
from app.config import AUDIT_LOG_PATH, BASE_DIR, DEPARTMENTS, KNOWLEDGE_BASE_DIR
from app.database import (
    add_message,
    bind_attachments_to_conversation,
    create_conversation,
    create_user,
    delete_all_conversations,
    delete_attachment,
    delete_conversation,
    delete_provider,
    get_app_settings,
    get_attachments_for_conversation,
    get_conversation,
    get_provider,
    get_usage_summary,
    get_user_by_email,
    get_user_by_id,
    init_db,
    list_conversations,
    list_providers,
    mark_user_verified,
    rename_conversation,
    save_attachment,
    set_reset_code,
    set_verification_code,
    update_app_settings,
    update_user_password,
    upsert_provider,
)
from app.document_processor import process_uploaded_file
from app.image_gen import generate_ai_image
from app.mcp_bridge import execute_mcp_tool
from app.provider_router import (
    ProviderCallError,
    fetch_openrouter_live_quota,
    route_chat_request,
    route_chat_stream,
    test_provider_connection,
)
from app.rag import SUPPORTED_EXTENSIONS, LocalRAGEngine
from app.url_ingestor import fetch_and_save_url, sync_url_or_folder
from app.web_search import search_web

load_dotenv()
init_db()

APP_VERSION = "4.0.0"
rag_engine = LocalRAGEngine()
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"
ASSETS_DIR = STATIC_DIR / "assets"


CASUAL_GREETING_RE = re.compile(
    r"^(hi|hello|hey|good\s+(morning|afternoon|evening)|salam|assalam\w*\s*alaikum|thanks|thank\s+you|ok|okay|yo|sup)[!.,\s]*$",
    re.IGNORECASE,
)
REF_REQUEST_RE = re.compile(
    r"\b(source|sources|reference|references|cite|citation|which\s+file|which\s+document|which\s+page|where\s+did\s+you\s+get|where\s+is\s+this\s+from|where\s+does\s+it\s+say|show\s+me\s+the\s+ref)\b",
    re.IGNORECASE,
)


EXPLICIT_WEB_RE = re.compile(
    r"\b(google|search\s+online|search\s+the\s+web|online|latest|current|today|news|2026|2025|weather|price|cost|rate|exchange\s+rate|municipality\s+code|dm\s+code|civil\s+defense|iso\s+\d+|ashrae|bs\s+\d+|astm|compare|best\s+)\b",
    re.IGNORECASE,
)


def _should_auto_search_web(query: str, is_casual: bool, has_attachments: bool, rag_hits: list[dict[str, Any]]) -> bool:
    if is_casual or has_attachments or len(query.strip()) < 6:
        return False
    if EXPLICIT_WEB_RE.search(query):
        return True
    # If internal KB has no strong match (top score < 0.45) and it's not strictly an internal-only greeting
    top_score = float(rag_hits[0]["score"]) if rag_hits else 0.0
    return top_score < 0.45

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


# ---- RBAC Dependency ----
def require_admin_user(user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    db_user = get_user_by_id(user["user_id"])
    if not db_user or not db_user.get("is_admin"):
        raise HTTPException(
            status_code=403,
            detail="Administrator privileges are required to view or manage AI API settings.",
        )
    return {**user, "is_admin": True}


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
    provider_id: str | None = None
    model: str | None = None
    is_confidential: bool = False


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


class ProviderModelItem(BaseModel):
    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    capabilities: list[str] = Field(default_factory=lambda: ["text"])
    free: bool = False


class ProviderCreateRequest(BaseModel):
    id: str = Field(..., min_length=2, max_length=48, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(..., min_length=2, max_length=80)
    protocol: str = Field("openai_compat")
    api_endpoint: str = Field(..., min_length=8)
    api_key: str | None = None
    default_model: str = Field(..., min_length=1)
    models: list[ProviderModelItem] = Field(default_factory=list)
    is_enabled: bool = True
    approved_for_confidential: bool = False
    tier_type: str = Field("custom")
    privacy_policy_note: str = ""


class ProviderUpdateRequest(BaseModel):
    name: str | None = None
    protocol: str | None = None
    api_endpoint: str | None = None
    api_key: str | None = None
    default_model: str | None = None
    models: list[ProviderModelItem] | None = None
    is_enabled: bool | None = None
    approved_for_confidential: bool | None = None
    tier_type: str | None = None
    privacy_policy_note: str | None = None


class AdminSettingsUpdateRequest(BaseModel):
    default_provider_id: str | None = None
    fallback_enabled: bool | None = None
    fallback_order: list[str] | None = None
    strict_confidential_mode: bool | None = None
    monthly_budget_usd: float | None = None
    alert_threshold_pct: int | None = None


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
    settings = get_app_settings()
    return {
        "status": "ok",
        "version": APP_VERSION,
        "indexed_chunks": len(rag_engine.chunks),
        "default_provider": settings.get("default_provider_id", "openrouter"),
        "required_domain": REQUIRED_EMAIL_DOMAIN,
    }


# ---- Authentication Routes (Strict @intermass.ae) ----
@app.get("/api/auth/me")
def auth_me(request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    db_user = get_user_by_id(user["user_id"]) if user and user.get("user_id") else None
    return {
        "authenticated": bool(db_user),
        "required_domain": REQUIRED_EMAIL_DOMAIN,
        "microsoft_sso_enabled": is_microsoft_sso_enabled(),
        "user": (
            {
                "id": db_user["id"],
                "email": db_user["email"],
                "name": db_user["full_name"],
                "is_admin": bool(db_user["is_admin"]),
            }
            if db_user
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
        "user": {"id": user["id"], "email": user["email"], "name": user["full_name"], "is_admin": bool(user["is_admin"])},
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
        "user": {"id": user["id"], "email": user["email"], "name": user["full_name"], "is_admin": bool(user["is_admin"])},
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


# ---- Employee-Safe AI Provider List (Zero Keys Exposed) ----
@app.get("/api/providers/available")
def api_available_providers(_user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, Any]:
    settings = get_app_settings()
    default_id = str(settings.get("default_provider_id") or "openrouter")
    enabled = list_providers(include_secret=False, only_enabled=True)
    safe_list = [
        {
            "id": p["id"],
            "name": p["name"],
            "default_model": p["default_model"],
            "models": p["models"],
            "approved_for_confidential": p["approved_for_confidential"],
            "tier_type": p["tier_type"],
            "has_api_key": p["has_api_key"],
            "is_default": p["id"] == default_id,
        }
        for p in enabled
    ]
    return {
        "default_provider_id": default_id,
        "fallback_enabled": bool(settings.get("fallback_enabled", False)),
        "strict_confidential_mode": bool(settings.get("strict_confidential_mode", False)),
        "providers": safe_list,
    }


# ---- Admin-Only AI API Management & Monitoring ----
@app.get("/api/admin/providers")
def api_admin_list_providers(_admin: dict[str, Any] = Depends(require_admin_user)) -> dict[str, Any]:
    return {
        "settings": get_app_settings(),
        "providers": list_providers(include_secret=False, only_enabled=False),
    }


@app.post("/api/admin/providers")
def api_admin_create_provider(
    req: ProviderCreateRequest,
    admin: dict[str, Any] = Depends(require_admin_user),
) -> dict[str, Any]:
    if req.protocol not in {"openrouter", "gemini", "openai_compat", "cloudflare", "claude", "ollama"}:
        raise HTTPException(status_code=400, detail=f"Unsupported protocol: {req.protocol}")
    if get_provider(req.id):
        raise HTTPException(status_code=409, detail=f"Provider ID '{req.id}' already exists.")
    models_list = [m.model_dump() for m in req.models] or [
        {"id": req.default_model, "name": req.default_model, "capabilities": ["text"], "free": False}
    ]
    saved = upsert_provider(
        provider_id=req.id,
        name=req.name,
        protocol=req.protocol,
        api_endpoint=req.api_endpoint,
        default_model=req.default_model,
        models=models_list,
        api_key=req.api_key,
        is_enabled=req.is_enabled,
        approved_for_confidential=req.approved_for_confidential,
        tier_type=req.tier_type,
        privacy_policy_note=req.privacy_policy_note,
    )
    _write_audit_log({"action": "admin_create_provider", "admin": admin["email"], "provider_id": saved["id"]})
    return saved


@app.put("/api/admin/providers/{provider_id}")
def api_admin_update_provider(
    provider_id: str,
    req: ProviderUpdateRequest,
    admin: dict[str, Any] = Depends(require_admin_user),
) -> dict[str, Any]:
    existing = get_provider(provider_id, include_secret=False)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Provider '{provider_id}' not found.")

    settings = get_app_settings()
    new_enabled = existing["is_enabled"] if req.is_enabled is None else req.is_enabled
    if not new_enabled and settings.get("default_provider_id") == existing["id"]:
        raise HTTPException(
            status_code=400,
            detail="Cannot disable the current global default provider. Select another global default first.",
        )

    models_list = [m.model_dump() for m in req.models] if req.models is not None else existing["models"]
    saved = upsert_provider(
        provider_id=existing["id"],
        name=req.name if req.name is not None else existing["name"],
        protocol=req.protocol if req.protocol is not None else existing["protocol"],
        api_endpoint=req.api_endpoint if req.api_endpoint is not None else existing["api_endpoint"],
        default_model=req.default_model if req.default_model is not None else existing["default_model"],
        models=models_list,
        api_key=req.api_key,
        is_enabled=new_enabled,
        approved_for_confidential=(
            req.approved_for_confidential
            if req.approved_for_confidential is not None
            else existing["approved_for_confidential"]
        ),
        tier_type=req.tier_type if req.tier_type is not None else existing["tier_type"],
        privacy_policy_note=(
            req.privacy_policy_note if req.privacy_policy_note is not None else existing["privacy_policy_note"]
        ),
    )
    _write_audit_log({"action": "admin_update_provider", "admin": admin["email"], "provider_id": saved["id"]})
    return saved


@app.delete("/api/admin/providers/{provider_id}")
def api_admin_delete_provider(
    provider_id: str,
    admin: dict[str, Any] = Depends(require_admin_user),
) -> dict[str, str]:
    pid = provider_id.strip().lower()
    settings = get_app_settings()
    if settings.get("default_provider_id") == pid:
        raise HTTPException(
            status_code=400,
            detail="Cannot delete the active global default provider. Change the global default provider first.",
        )
    if not delete_provider(pid):
        raise HTTPException(status_code=404, detail=f"Provider '{pid}' not found.")
    _write_audit_log({"action": "admin_delete_provider", "admin": admin["email"], "provider_id": pid})
    return {"status": "deleted", "provider_id": pid}


@app.post("/api/admin/providers/{provider_id}/test")
async def api_admin_test_provider(
    provider_id: str,
    _admin: dict[str, Any] = Depends(require_admin_user),
) -> dict[str, Any]:
    return await test_provider_connection(provider_id)


@app.put("/api/admin/settings")
def api_admin_update_settings(
    req: AdminSettingsUpdateRequest,
    admin: dict[str, Any] = Depends(require_admin_user),
) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    if req.default_provider_id is not None:
        pid = req.default_provider_id.strip().lower()
        prov = get_provider(pid)
        if not prov or not prov["is_enabled"]:
            raise HTTPException(status_code=400, detail=f"Default provider '{pid}' must exist and be enabled.")
        updates["default_provider_id"] = pid
    if req.fallback_enabled is not None:
        updates["fallback_enabled"] = req.fallback_enabled
    if req.fallback_order is not None:
        updates["fallback_order"] = [str(x).strip().lower() for x in req.fallback_order if str(x).strip()]
    if req.strict_confidential_mode is not None:
        updates["strict_confidential_mode"] = req.strict_confidential_mode
    if req.monthly_budget_usd is not None:
        updates["monthly_budget_usd"] = max(0.0, float(req.monthly_budget_usd))
    if req.alert_threshold_pct is not None:
        updates["alert_threshold_pct"] = max(1, min(100, int(req.alert_threshold_pct)))

    saved = update_app_settings(updates)
    _write_audit_log({"action": "admin_update_settings", "admin": admin["email"], "updates": list(updates.keys())})
    return saved


@app.get("/api/admin/usage")
async def api_admin_usage(
    period: str = "monthly",
    _admin: dict[str, Any] = Depends(require_admin_user),
) -> dict[str, Any]:
    summary = get_usage_summary(period=period)
    monthly = summary if period == "monthly" else get_usage_summary(period="monthly")
    settings = get_app_settings()
    budget = float(settings.get("monthly_budget_usd") or 0.0)
    threshold_pct = int(settings.get("alert_threshold_pct") or 80)
    monthly_spend = float(monthly["totals"]["estimated_cost_usd"])
    pct_used = round((monthly_spend / budget) * 100.0, 1) if budget > 0 else 0.0

    openrouter_quota = await fetch_openrouter_live_quota()
    return {
        **summary,
        "budget": {
            "monthly_budget_usd": budget,
            "monthly_spend_usd": monthly_spend,
            "alert_threshold_pct": threshold_pct,
            "percent_used": pct_used,
            "alert_triggered": bool(budget > 0 and pct_used >= threshold_pct),
        },
        "openrouter_quota": openrouter_quota,
    }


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

    return save_attachment(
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


@app.delete("/api/attachments/{attachment_id}")
def api_delete_attachment(attachment_id: str, user: dict[str, Any] = Depends(require_authenticated_user)) -> dict[str, str]:
    delete_attachment(user["user_id"], attachment_id)
    return {"status": "deleted"}


# ---- Departments & Knowledge Base Sync ----
@app.get("/api/departments")
def get_departments(_user: dict[str, Any] = Depends(require_authenticated_user)) -> list[dict[str, Any]]:
    return [{"id": cfg.id, "name": cfg.name, "allowed_kb_folders": list(cfg.allowed_kb_folders)} for cfg in DEPARTMENTS.values()]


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

    conv = get_conversation(user_id, req.conversation_id) if req.conversation_id else None
    if not conv:
        title_seed = query_text or "Document Analysis"
        conv = create_conversation(user_id, title_seed[:52], req.department)
        conv["messages"] = []
    conv_id = conv["id"]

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

    prior_history = [{"role": m["role"], "text": m["text"]} for m in conv.get("messages", [])[-20:]]

    add_message(
        conversation_id=conv_id,
        role="user",
        content=query_text or f"Uploaded {len(new_att_meta)} file(s) for analysis.",
        attachments=new_att_meta,
    )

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
            "fallback_used": False,
            "fallback_notice": None,
        }

    is_casual = (not req.attachment_ids) and bool(CASUAL_GREETING_RE.match(effective_query))
    rag_hits = [] if is_casual else rag_engine.search(effective_query, department_id=req.department, top_k=6)
    visible_sources = rag_hits if (rag_hits and REF_REQUEST_RE.search(effective_query)) else []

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
    elif _should_auto_search_web(effective_query, is_casual, bool(all_attachments), rag_hits):
        ws_out = await search_web(effective_query, max_results=5)
        web_results.extend(ws_out.get("results") or [])

    try:
        llm_out = await route_chat_request(
            system_prompt=dept_cfg.system_prompt,
            user_query=effective_query,
            user_email=user["email"],
            rag_chunks=rag_hits,
            web_results=web_results,
            history=prior_history,
            attachments=all_attachments,
            requested_provider_id=req.provider_id,
            requested_model=req.model,
            is_confidential=req.is_confidential,
        )
    except ProviderCallError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    add_message(
        conversation_id=conv_id,
        role="assistant",
        content=llm_out["answer"],
        sources=visible_sources,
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
            "fallback_used": llm_out["fallback_used"],
        }
    )

    return {
        "conversation_id": conv_id,
        "conversation_title": conv["title"],
        "department": dept_cfg.name,
        "provider": llm_out["provider"],
        "provider_id": llm_out["provider_id"],
        "model": llm_out["model"],
        "answer": llm_out["answer"],
        "sources": visible_sources,
        "attachments": new_att_meta,
        "tool_result": None,
        "fallback_used": llm_out["fallback_used"],
        "fallback_notice": llm_out["fallback_notice"],
        "usage": {
            "total_tokens": llm_out["total_tokens"],
            "estimated_cost_usd": llm_out["estimated_cost_usd"],
        },
    }


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, user: dict[str, Any] = Depends(require_authenticated_user)) -> StreamingResponse:
    dept_cfg = DEPARTMENTS.get(req.department)
    if not dept_cfg:
        raise HTTPException(status_code=400, detail=f"Unknown department: {req.department}")

    query_text = req.query.strip()
    if not query_text and not req.attachment_ids:
        raise HTTPException(status_code=400, detail="Please enter a message or attach a document.")

    effective_query = query_text or "Please analyze, summarize, and highlight key findings from the attached document(s)."
    user_id = user["user_id"]

    conv = get_conversation(user_id, req.conversation_id) if req.conversation_id else None
    if not conv:
        title_seed = query_text or "Document Analysis"
        conv = create_conversation(user_id, title_seed[:52], req.department)
        conv["messages"] = []
    conv_id = conv["id"]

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
    prior_history = [{"role": m["role"], "text": m["text"]} for m in conv.get("messages", [])[-20:]]

    add_message(
        conversation_id=conv_id,
        role="user",
        content=query_text or f"Uploaded {len(new_att_meta)} file(s) for analysis.",
        attachments=new_att_meta,
    )

    async def event_generator():
        def _sse(event_name: str, data_obj: dict[str, Any]) -> str:
            return f"event: {event_name}\ndata: {json.dumps(data_obj, ensure_ascii=False)}\n\n"

        if not req.attachment_ids and IMAGE_GEN_RE.search(effective_query):
            tool_result = await generate_ai_image(effective_query)
            if not tool_result.get("image_data_url") and not tool_result.get("svg"):
                svg_fallback = execute_mcp_tool("create_graphic_design", req.department, {"title": "Intermass Visual", "subtitle": effective_query[:60]})
                tool_result["svg"] = svg_fallback["svg"]
            answer_text = f"Here is your generated design for **{tool_result.get('prompt', effective_query)}**. You can download it below."
            provider_name = tool_result.get("provider", "image-gen")
            add_message(conversation_id=conv_id, role="assistant", content=answer_text, tool_result=tool_result, provider=provider_name)
            yield _sse("done", {
                "conversation_id": conv_id,
                "conversation_title": conv["title"],
                "department": dept_cfg.name,
                "provider": provider_name,
                "answer": answer_text,
                "sources": [],
                "tool_result": tool_result,
                "fallback_notice": None,
            })
            return

        is_casual = (not req.attachment_ids) and bool(CASUAL_GREETING_RE.match(effective_query))
        rag_hits = [] if is_casual else rag_engine.search(effective_query, department_id=req.department, top_k=6)
        visible_sources = rag_hits if (rag_hits and REF_REQUEST_RE.search(effective_query)) else []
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
        elif _should_auto_search_web(effective_query, is_casual, bool(all_attachments), rag_hits):
            ws_out = await search_web(effective_query, max_results=5)
            web_results.extend(ws_out.get("results") or [])

        yield _sse("meta", {"conversation_id": conv_id, "sources": visible_sources})

        try:
            final_out: dict[str, Any] | None = None
            async for ev in route_chat_stream(
                system_prompt=dept_cfg.system_prompt,
                user_query=effective_query,
                user_email=user["email"],
                rag_chunks=rag_hits,
                web_results=web_results,
                history=prior_history,
                attachments=all_attachments,
                requested_provider_id=req.provider_id,
                requested_model=req.model,
                is_confidential=req.is_confidential,
            ):
                if ev["type"] == "delta":
                    yield _sse("delta", {"text": ev["text"]})
                elif ev["type"] == "done":
                    final_out = ev["result"]

            assert final_out is not None
            add_message(
                conversation_id=conv_id,
                role="assistant",
                content=final_out["answer"],
                sources=visible_sources,
                provider=final_out["provider"],
            )
            _write_audit_log(
                {
                    "user_email": user["email"],
                    "department": req.department,
                    "conversation_id": conv_id,
                    "query": effective_query[:200],
                    "attachments": [a["filename"] for a in new_att_meta],
                    "sources": [h["doc_id"] for h in rag_hits],
                    "provider": final_out["provider"],
                    "fallback_used": final_out["fallback_used"],
                }
            )
            yield _sse("done", {
                "conversation_id": conv_id,
                "conversation_title": conv["title"],
                "department": dept_cfg.name,
                "provider": final_out["provider"],
                "provider_id": final_out.get("provider_id"),
                "model": final_out.get("model"),
                "answer": final_out["answer"],
                "sources": visible_sources,
                "tool_result": None,
                "fallback_used": final_out.get("fallback_used", False),
                "fallback_notice": final_out.get("fallback_notice"),
            })
        except Exception as exc:
            yield _sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
