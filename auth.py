from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import smtplib
import time
from email.message import EmailMessage
from typing import Any

from fastapi import HTTPException, Request

SESSION_COOKIE_NAME = "intermass_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days
CODE_TTL_SECONDS = 15 * 60  # 15 minutes
REQUIRED_EMAIL_DOMAIN = "intermass.ae"
EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")


def _get_auth_secret() -> bytes:
    raw = (
        os.getenv("AUTH_SECRET", "").strip()
        or os.getenv("ADMIN_PIN", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
        or "intermass-local-dev-secret-v3"
    )
    return hashlib.sha256(f"intermass-auth:{raw}".encode("utf-8")).digest()


def is_microsoft_sso_enabled() -> bool:
    return bool(
        os.getenv("MICROSOFT_CLIENT_ID", "").strip()
        and os.getenv("MICROSOFT_CLIENT_SECRET", "").strip()
        and os.getenv("MICROSOFT_TENANT_ID", "").strip()
    )


def validate_intermass_email(email: str) -> str:
    clean = (email or "").strip().lower()
    if not EMAIL_RE.match(clean):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if not clean.endswith(f"@{REQUIRED_EMAIL_DOMAIN}"):
        raise HTTPException(
            status_code=403,
            detail=f"Access is restricted exclusively to official @{REQUIRED_EMAIL_DOMAIN} email accounts.",
        )
    return clean


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 150_000)
    return f"pbkdf2_sha256${base64.b64encode(salt).decode('ascii')}${base64.b64encode(dk).decode('ascii')}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt_b64, dk_b64 = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(dk_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 150_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def generate_otp_code() -> tuple[str, int]:
    code = f"{secrets.randbelow(900000) + 100000}"
    return code, int(time.time()) + CODE_TTL_SECONDS


def send_auth_email(to_email: str, subject: str, body: str) -> bool:
    host = os.getenv("SMTP_HOST", "").strip()
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").strip()
    port = int(os.getenv("SMTP_PORT", "587") or "587")
    sender = os.getenv("SMTP_FROM", "").strip() or user
    if not (host and user and password and sender):
        return False
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = to_email
        msg.set_content(body)
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.starttls()
            server.login(user, password)
            server.send_message(msg)
        return True
    except Exception:
        return False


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
    session = verify_session(request.cookies.get(SESSION_COOKIE_NAME))
    if not session:
        return None
    email = str(session.get("email", "")).lower()
    if not email.endswith(f"@{REQUIRED_EMAIL_DOMAIN}"):
        return None
    return session


def require_authenticated_user(request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    if not user or not user.get("user_id"):
        raise HTTPException(
            status_code=401,
            detail="Please sign in with your verified @intermass.ae account to continue.",
        )
    return user


def generate_oauth_state() -> str:
    return sign_session({"email": "oauth-state@intermass.ae", "nonce": secrets.token_urlsafe(12)})
