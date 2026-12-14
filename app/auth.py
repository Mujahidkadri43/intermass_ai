from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

from fastapi import HTTPException, Request

SESSION_COOKIE_NAME = "intermass_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def _get_auth_secret() -> bytes:
    raw = (
        os.getenv("AUTH_SECRET", "").strip()
        or os.getenv("ADMIN_PIN", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
        or "intermass-local-dev-secret"
    )
    return hashlib.sha256(f"intermass-auth:{raw}".encode("utf-8")).digest()


def is_microsoft_sso_enabled() -> bool:
    return bool(
        os.getenv("MICROSOFT_CLIENT_ID", "").strip()
        and os.getenv("MICROSOFT_CLIENT_SECRET", "").strip()
        and os.getenv("MICROSOFT_TENANT_ID", "").strip()
    )


def is_passcode_login_enabled() -> bool:
    return bool(os.getenv("TEAM_PASSCODE", "").strip())


def is_auth_required() -> bool:
    return is_microsoft_sso_enabled() or is_passcode_login_enabled()


def _b64_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def sign_session(payload: dict[str, Any]) -> str:
    body = dict(payload)
    body["exp"] = int(time.time()) + SESSION_TTL_SECONDS
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = _b64_encode(raw)
    sig = _b64_encode(hmac.new(_get_auth_secret(), b64.encode("ascii"), hashlib.sha256).digest())
    return f"{b64}.{sig}"


def verify_session(token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    try:
        b64, sig = token.split(".", 1)
        expected = _b64_encode(hmac.new(_get_auth_secret(), b64.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected):
            return None
        data = json.loads(_b64_decode(b64).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        if not data.get("email"):
            return None
        return data
    except Exception:
        return None


def get_current_user(request: Request) -> dict[str, Any] | None:
    return verify_session(request.cookies.get(SESSION_COOKIE_NAME))


def require_authenticated_user(request: Request) -> dict[str, Any] | None:
    if not is_auth_required():
        return None
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in with your Intermass Microsoft 365 email.")
    return user


def is_email_allowed(email: str) -> bool:
    clean = email.strip().lower()
    if "@" not in clean:
        return False

    allowed_emails_raw = os.getenv("ALLOWED_EMAILS", "").strip()
    if allowed_emails_raw:
        allowed_set = {e.strip().lower() for e in allowed_emails_raw.split(",") if e.strip()}
        if clean in allowed_set:
            return True

    allowed_domains_raw = os.getenv("ALLOWED_EMAIL_DOMAINS", "").strip()
    if allowed_domains_raw:
        domain = clean.split("@", 1)[1]
        domain_set = {d.strip().lower().lstrip("@") for d in allowed_domains_raw.split(",") if d.strip()}
        return domain in domain_set

    # If neither ALLOWED_EMAILS nor ALLOWED_EMAIL_DOMAINS is restricted,
    # any email authenticated by the company's Microsoft 365 tenant or Team Passcode is permitted.
    return not allowed_emails_raw


def generate_oauth_state() -> str:
    return sign_session({"email": "oauth-state", "nonce": secrets.token_urlsafe(12)})
