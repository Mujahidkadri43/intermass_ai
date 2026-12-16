from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets

ENC_PREFIX = "enc:v1:"


def _derive_keys() -> tuple[bytes, bytes]:
    master = (
        os.getenv("SECRET_ENCRYPTION_KEY", "").strip()
        or os.getenv("AUTH_SECRET", "").strip()
        or os.getenv("ADMIN_PIN", "").strip()
        or "intermass-ai-default-encryption-seed-v4"
    )
    dk = hashlib.pbkdf2_hmac("sha256", master.encode("utf-8"), b"intermass-secret-store-v1", 100_000, dklen=64)
    return dk[:32], dk[32:]


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_secret(plaintext: str) -> str:
    clean = (plaintext or "").strip()
    if not clean:
        return ""
    if clean.startswith(ENC_PREFIX):
        return clean
    enc_key, mac_key = _derive_keys()
    nonce = secrets.token_bytes(16)
    pt = clean.encode("utf-8")
    ks = _keystream(enc_key, nonce, len(pt))
    ct = bytes(a ^ b for a, b in zip(pt, ks))
    tag = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
    blob = base64.urlsafe_b64encode(nonce + tag + ct).decode("ascii")
    return f"{ENC_PREFIX}{blob}"


def decrypt_secret(stored: str | None) -> str:
    if not stored:
        return ""
    if not stored.startswith(ENC_PREFIX):
        return stored.strip()
    try:
        enc_key, mac_key = _derive_keys()
        raw = base64.urlsafe_b64decode(stored[len(ENC_PREFIX) :])
        nonce, tag, ct = raw[:16], raw[16:48], raw[48:]
        expected = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            return ""
        ks = _keystream(enc_key, nonce, len(ct))
        pt = bytes(a ^ b for a, b in zip(ct, ks))
        return pt.decode("utf-8").strip()
    except Exception:
        return ""


def mask_secret(secret: str | None) -> str:
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"
