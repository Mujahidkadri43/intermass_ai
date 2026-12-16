from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import BASE_DIR
from app.crypto_store import decrypt_secret, encrypt_secret, mask_secret

DB_PATH = BASE_DIR / "data" / "intermass.db"

DEFAULT_PROVIDERS_SEED: list[dict[str, Any]] = [
    {
        "id": "openrouter",
        "name": "OpenRouter",
        "protocol": "openrouter",
        "api_endpoint": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "default_model": "openrouter/free",
        "models": [
            {"id": "openrouter/free", "name": "OpenRouter Free Auto-Router", "capabilities": ["text", "documents"], "free": True},
            {"id": "google/gemini-2.5-flash", "name": "Gemini 2.5 Flash (via OpenRouter)", "capabilities": ["text", "vision", "documents"], "free": False},
            {"id": "anthropic/claude-sonnet-4", "name": "Claude Sonnet 4 (via OpenRouter)", "capabilities": ["text", "vision", "documents"], "free": False},
            {"id": "meta-llama/llama-3.3-70b-instruct:free", "name": "Llama 3.3 70B Instruct (Free)", "capabilities": ["text", "documents"], "free": True},
        ],
        "is_enabled": True,
        "approved_for_confidential": False,
        "tier_type": "free_tier_and_paid",
        "privacy_policy_note": "OpenRouter does not train on data; free (:free) upstream providers may retain/train. Enable ZDR & paid endpoints before approving for confidential company documents.",
    },
    {
        "id": "gemini",
        "name": "Google Gemini",
        "protocol": "gemini",
        "api_endpoint": "https://generativelanguage.googleapis.com/v1beta",
        "env_key": "GEMINI_API_KEY",
        "default_model": "gemini-2.5-flash",
        "models": [
            {"id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash", "capabilities": ["text", "vision", "documents"], "free": True},
            {"id": "gemini-2.5-pro", "name": "Gemini 2.5 Pro", "capabilities": ["text", "vision", "documents"], "free": True},
            {"id": "gemini-2.5-flash-lite", "name": "Gemini 2.5 Flash-Lite", "capabilities": ["text", "vision", "documents"], "free": True},
        ],
        "is_enabled": True,
        "approved_for_confidential": False,
        "tier_type": "free_tier_and_paid",
        "privacy_policy_note": "AI Studio Free Tier data may be used by Google to improve products. Paid Tier / Vertex AI does not train on prompts—approve for confidential docs only on Paid Tier.",
    },
    {
        "id": "groq",
        "name": "Groq",
        "protocol": "openai_compat",
        "api_endpoint": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
        "models": [
            {"id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B Versatile", "capabilities": ["text", "documents"], "free": True},
            {"id": "openai/gpt-oss-120b", "name": "GPT-OSS 120B", "capabilities": ["text", "documents"], "free": True},
            {"id": "qwen/qwen3-32b", "name": "Qwen 3 32B", "capabilities": ["text", "documents"], "free": True},
        ],
        "is_enabled": True,
        "approved_for_confidential": False,
        "tier_type": "free_tier_and_paid",
        "privacy_policy_note": "Fast inference with rate-limited free plan (RPM/RPD/TPM). Review Groq Developer/Enterprise data retention terms before confidential document use.",
    },
    {
        "id": "cloudflare",
        "name": "Cloudflare Workers AI",
        "protocol": "cloudflare",
        "api_endpoint": "https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/v1",
        "env_key": "CLOUDFLARE_API_TOKEN",
        "default_model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "models": [
            {"id": "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "name": "Llama 3.3 70B FP8 Fast", "capabilities": ["text", "documents"], "free": True},
            {"id": "@cf/meta/llama-3.2-11b-vision-instruct", "name": "Llama 3.2 11B Vision", "capabilities": ["text", "vision"], "free": True},
            {"id": "@cf/meta/llama-3.1-8b-instruct-fp8-fast", "name": "Llama 3.1 8B Fast", "capabilities": ["text", "documents"], "free": True},
        ],
        "is_enabled": False,
        "approved_for_confidential": False,
        "tier_type": "free_tier_and_paid",
        "privacy_policy_note": "10,000 Neurons/day permanent free allocation; $0.011 per 1,000 Neurons on Paid. Replace {ACCOUNT_ID} in endpoint URL.",
    },
    {
        "id": "nvidia",
        "name": "NVIDIA NIM",
        "protocol": "openai_compat",
        "api_endpoint": "https://integrate.api.nvidia.com/v1",
        "env_key": "NVIDIA_API_KEY",
        "default_model": "meta/llama-3.3-70b-instruct",
        "models": [
            {"id": "meta/llama-3.3-70b-instruct", "name": "Llama 3.3 70B Instruct (NIM)", "capabilities": ["text", "documents"], "free": True},
            {"id": "deepseek-ai/deepseek-r1", "name": "DeepSeek R1 (NIM)", "capabilities": ["text", "documents"], "free": True},
        ],
        "is_enabled": False,
        "approved_for_confidential": False,
        "tier_type": "promotional_credits",
        "privacy_policy_note": "Hosted NIM API offers limited prototyping credits (~1,000–5,000 credits, ~40 RPM). Intended for prototyping unless self-hosted via NVIDIA AI Enterprise.",
    },
    {
        "id": "cerebras",
        "name": "Cerebras",
        "protocol": "openai_compat",
        "api_endpoint": "https://api.cerebras.ai/v1",
        "env_key": "CEREBRAS_API_KEY",
        "default_model": "llama-3.3-70b",
        "models": [
            {"id": "llama-3.3-70b", "name": "Llama 3.3 70B (Ultra-Fast)", "capabilities": ["text", "documents"], "free": True},
            {"id": "llama3.1-8b", "name": "Llama 3.1 8B", "capabilities": ["text", "documents"], "free": True},
        ],
        "is_enabled": False,
        "approved_for_confidential": False,
        "tier_type": "free_tier_and_paid",
        "privacy_policy_note": "Ultra-low latency OpenAI-compatible inference with daily free-tier token caps; upgrade to paid tier for production SLAs.",
    },
    {
        "id": "meta-muse",
        "name": "Meta Model API (Muse Ember 1.1)",
        "protocol": "openai_compat",
        "api_endpoint": "https://api.meta.ai/v1",
        "env_key": "META_API_KEY",
        "default_model": "muse-ember-1.1",
        "models": [
            {"id": "muse-ember-1.1", "name": "Muse Ember 1.1 (1M Context)", "capabilities": ["text", "vision", "documents"], "free": True},
            {"id": "muse-spark-1.3", "name": "Muse Spark 1.3", "capabilities": ["text", "vision", "documents"], "free": False},
            {"id": "muse-wonder-1.0", "name": "Muse Wonder 1.0", "capabilities": ["text", "vision", "documents"], "free": False},
        ],
        "is_enabled": False,
        "approved_for_confidential": False,
        "tier_type": "free_tier_and_paid",
        "privacy_policy_note": "Meta Model API (dev.meta.ai) OpenAI-compatible endpoint. Supports 1M-token context, documents, and multimodal inputs.",
    },
    {
        "id": "ollama",
        "name": "Self-Hosted Ollama / vLLM",
        "protocol": "ollama",
        "api_endpoint": "http://localhost:11434",
        "env_key": "",
        "default_model": "llama3.1:8b",
        "models": [
            {"id": "llama3.1:8b", "name": "Llama 3.1 8B (Local)", "capabilities": ["text", "documents"], "free": True},
            {"id": "qwen2.5:14b", "name": "Qwen 2.5 14B (Local)", "capabilities": ["text", "documents"], "free": True},
        ],
        "is_enabled": False,
        "approved_for_confidential": True,
        "tier_type": "self_hosted",
        "privacy_policy_note": "100% private on-premise / self-hosted endpoint. Data never leaves Intermass infrastructure. Approved for confidential documents.",
    },
]

DEFAULT_APP_SETTINGS: dict[str, Any] = {
    "default_provider_id": "openrouter",
    "fallback_enabled": True,
    "fallback_order": ["openrouter", "gemini", "groq", "cloudflare", "cerebras", "meta-muse"],
    "strict_confidential_mode": False,
    "monthly_budget_usd": 0.0,
    "alert_threshold_pct": 80,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.OperationalError:
            pass
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                is_verified INTEGER NOT NULL DEFAULT 0,
                is_admin INTEGER NOT NULL DEFAULT 0,
                verification_code TEXT,
                verification_expires INTEGER,
                reset_code TEXT,
                reset_expires INTEGER,
                auth_method TEXT NOT NULL DEFAULT 'password',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                department TEXT NOT NULL DEFAULT 'bim',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                attachments_json TEXT NOT NULL DEFAULT '[]',
                sources_json TEXT NOT NULL DEFAULT '[]',
                tool_result_json TEXT,
                provider TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attachments (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                conversation_id TEXT,
                filename TEXT NOT NULL,
                ext TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_kind TEXT NOT NULL,
                extracted_text TEXT NOT NULL DEFAULT '',
                image_b64 TEXT,
                summary_meta TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ai_providers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                protocol TEXT NOT NULL,
                api_endpoint TEXT NOT NULL,
                encrypted_api_key TEXT NOT NULL DEFAULT '',
                env_key TEXT NOT NULL DEFAULT '',
                default_model TEXT NOT NULL,
                models_json TEXT NOT NULL DEFAULT '[]',
                is_enabled INTEGER NOT NULL DEFAULT 1,
                approved_for_confidential INTEGER NOT NULL DEFAULT 0,
                tier_type TEXT NOT NULL DEFAULT 'free_tier_and_paid',
                privacy_policy_note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS api_usage_logs (
                id TEXT PRIMARY KEY,
                provider_id TEXT NOT NULL,
                provider_name TEXT NOT NULL,
                model TEXT NOT NULL,
                user_email TEXT NOT NULL,
                status TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                fallback_used INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                error_message TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, created_at ASC);
            CREATE INDEX IF NOT EXISTS idx_att_user_conv ON attachments(user_id, conversation_id);
            CREATE INDEX IF NOT EXISTS idx_usage_created ON api_usage_logs(created_at DESC);
            """
        )

        # Safe migration for existing v3 databases missing is_admin
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
        if "is_admin" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")

        # Seed default providers if not present
        now = _now_iso()
        for seed in DEFAULT_PROVIDERS_SEED:
            exists = conn.execute("SELECT 1 FROM ai_providers WHERE id = ?", (seed["id"],)).fetchone()
            if not exists:
                env_val = os.getenv(seed["env_key"], "").strip() if seed["env_key"] else ""
                enc_key = encrypt_secret(env_val) if env_val else ""
                conn.execute(
                    """
                    INSERT INTO ai_providers (
                        id, name, protocol, api_endpoint, encrypted_api_key, env_key,
                        default_model, models_json, is_enabled, approved_for_confidential,
                        tier_type, privacy_policy_note, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seed["id"],
                        seed["name"],
                        seed["protocol"],
                        seed["api_endpoint"],
                        enc_key,
                        seed["env_key"],
                        seed["default_model"],
                        json.dumps(seed["models"], ensure_ascii=False),
                        1 if (seed["is_enabled"] or env_val) else 0,
                        1 if seed["approved_for_confidential"] else 0,
                        seed["tier_type"],
                        seed["privacy_policy_note"],
                        now,
                        now,
                    ),
                )

        # Seed default app settings (OpenRouter is ALWAYS initial global default)
        for k, v in DEFAULT_APP_SETTINGS.items():
            exists = conn.execute("SELECT 1 FROM app_settings WHERE key = ?", (k,)).fetchone()
            if not exists:
                conn.execute(
                    "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                    (k, json.dumps(v), now),
                )


# ---- Users ----
def _is_env_admin(email: str) -> bool:
    raw = os.getenv("ADMIN_EMAILS", "").strip()
    if not raw:
        return False
    return email.strip().lower() in {e.strip().lower() for e in raw.split(",") if e.strip()}


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE lower(email) = lower(?)", (email.strip(),)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["is_admin"] = bool(d.get("is_admin")) or _is_env_admin(d["email"])
        return d


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["is_admin"] = bool(d.get("is_admin")) or _is_env_admin(d["email"])
        return d


def create_user(
    email: str,
    full_name: str,
    password_hash: str,
    is_verified: bool = False,
    verification_code: str | None = None,
    verification_expires: int | None = None,
    auth_method: str = "password",
) -> dict[str, Any]:
    uid = str(uuid.uuid4())
    now = _now_iso()
    clean_email = email.strip().lower()
    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        is_admin = 1 if (count == 0 or _is_env_admin(clean_email)) else 0
        conn.execute(
            """
            INSERT INTO users (id, email, full_name, password_hash, is_verified, is_admin, verification_code, verification_expires, auth_method, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                clean_email,
                full_name.strip() or clean_email.split("@", 1)[0],
                password_hash,
                1 if is_verified else 0,
                is_admin,
                verification_code,
                verification_expires,
                auth_method,
                now,
            ),
        )
    return get_user_by_id(uid)  # type: ignore[return-value]


def mark_user_verified(user_id: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET is_verified = 1, verification_code = NULL, verification_expires = NULL WHERE id = ?",
            (user_id,),
        )


def set_verification_code(user_id: str, code: str, expires: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET verification_code = ?, verification_expires = ? WHERE id = ?",
            (code, expires, user_id),
        )


def set_reset_code(user_id: str, code: str, expires: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET reset_code = ?, reset_expires = ? WHERE id = ?",
            (code, expires, user_id),
        )


def update_user_password(user_id: str, password_hash: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET password_hash = ?, reset_code = NULL, reset_expires = NULL, is_verified = 1 WHERE id = ?",
            (password_hash, user_id),
        )


# ---- App Global Settings ----
def get_app_settings() -> dict[str, Any]:
    out = dict(DEFAULT_APP_SETTINGS)
    with get_conn() as conn:
        rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        for r in rows:
            try:
                out[r["key"]] = json.loads(r["value_json"])
            except Exception:
                pass
    return out


def update_app_settings(updates: dict[str, Any]) -> dict[str, Any]:
    now = _now_iso()
    with get_conn() as conn:
        for k, v in updates.items():
            if k not in DEFAULT_APP_SETTINGS:
                continue
            conn.execute(
                "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
                (k, json.dumps(v), now),
            )
    return get_app_settings()


# ---- AI Providers ----
def _hydrate_provider(row: sqlite3.Row, include_secret: bool = False) -> dict[str, Any]:
    d = dict(row)
    dec_key = decrypt_secret(d.get("encrypted_api_key", ""))
    if not dec_key and d.get("env_key"):
        dec_key = os.getenv(d["env_key"], "").strip()
    models = json.loads(d.get("models_json") or "[]")
    out: dict[str, Any] = {
        "id": d["id"],
        "name": d["name"],
        "protocol": d["protocol"],
        "api_endpoint": d["api_endpoint"],
        "default_model": d["default_model"],
        "models": models,
        "is_enabled": bool(d["is_enabled"]),
        "approved_for_confidential": bool(d["approved_for_confidential"]),
        "tier_type": d["tier_type"],
        "privacy_policy_note": d["privacy_policy_note"],
        "has_api_key": bool(dec_key) or d["protocol"] == "ollama",
        "masked_api_key": mask_secret(dec_key),
        "updated_at": d["updated_at"],
    }
    if include_secret:
        out["api_key"] = dec_key
    return out


def list_providers(include_secret: bool = False, only_enabled: bool = False) -> list[dict[str, Any]]:
    with get_conn() as conn:
        q = "SELECT * FROM ai_providers" + (" WHERE is_enabled = 1" if only_enabled else "") + " ORDER BY CASE WHEN id='openrouter' THEN 0 ELSE 1 END, name ASC"
        rows = conn.execute(q).fetchall()
        return [_hydrate_provider(r, include_secret=include_secret) for r in rows]


def get_provider(provider_id: str, include_secret: bool = False) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM ai_providers WHERE id = ?", (provider_id.strip().lower(),)).fetchone()
        return _hydrate_provider(row, include_secret=include_secret) if row else None


def upsert_provider(
    provider_id: str,
    name: str,
    protocol: str,
    api_endpoint: str,
    default_model: str,
    models: list[dict[str, Any]],
    api_key: str | None = None,
    is_enabled: bool = True,
    approved_for_confidential: bool = False,
    tier_type: str = "custom",
    privacy_policy_note: str = "",
) -> dict[str, Any]:
    pid = provider_id.strip().lower()
    now = _now_iso()
    with get_conn() as conn:
        existing = conn.execute("SELECT encrypted_api_key, env_key, created_at FROM ai_providers WHERE id = ?", (pid,)).fetchone()
        if api_key is not None and api_key.strip():
            enc = encrypt_secret(api_key.strip())
        elif existing:
            enc = existing["encrypted_api_key"]
        else:
            enc = ""
        env_key = existing["env_key"] if existing else ""
        created = existing["created_at"] if existing else now
        conn.execute(
            """
            INSERT INTO ai_providers (
                id, name, protocol, api_endpoint, encrypted_api_key, env_key,
                default_model, models_json, is_enabled, approved_for_confidential,
                tier_type, privacy_policy_note, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                protocol = excluded.protocol,
                api_endpoint = excluded.api_endpoint,
                encrypted_api_key = excluded.encrypted_api_key,
                default_model = excluded.default_model,
                models_json = excluded.models_json,
                is_enabled = excluded.is_enabled,
                approved_for_confidential = excluded.approved_for_confidential,
                tier_type = excluded.tier_type,
                privacy_policy_note = excluded.privacy_policy_note,
                updated_at = excluded.updated_at
            """,
            (
                pid,
                name.strip(),
                protocol.strip().lower(),
                api_endpoint.strip().rstrip("/"),
                enc,
                env_key,
                default_model.strip(),
                json.dumps(models, ensure_ascii=False),
                1 if is_enabled else 0,
                1 if approved_for_confidential else 0,
                tier_type,
                privacy_policy_note.strip(),
                created,
                now,
            ),
        )
    return get_provider(pid, include_secret=False)  # type: ignore[return-value]


def delete_provider(provider_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM ai_providers WHERE id = ?", (provider_id.strip().lower(),))
        return cur.rowcount > 0


# ---- API Usage Monitoring ----
def log_api_usage(
    provider_id: str,
    provider_name: str,
    model: str,
    user_email: str,
    status: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    fallback_used: bool = False,
    latency_ms: int = 0,
    error_message: str = "",
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO api_usage_logs (
                id, provider_id, provider_name, model, user_email, status,
                prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd,
                fallback_used, latency_ms, error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                provider_id,
                provider_name,
                model,
                user_email,
                status,
                prompt_tokens,
                completion_tokens,
                total_tokens or (prompt_tokens + completion_tokens),
                round(float(estimated_cost_usd), 6),
                1 if fallback_used else 0,
                int(latency_ms),
                (error_message or "")[:400],
                _now_iso(),
            ),
        )


def get_usage_summary(period: str = "monthly") -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    if period == "daily":
        since = (now - timedelta(days=1)).isoformat()
    elif period == "weekly":
        since = (now - timedelta(days=7)).isoformat()
    else:
        period = "monthly"
        since = (now - timedelta(days=30)).isoformat()

    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT provider_id, provider_name, model,
                   COUNT(*) AS total_requests,
                   SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS successful_requests,
                   SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END) AS failed_requests,
                   SUM(CASE WHEN status = 'rate_limited' THEN 1 ELSE 0 END) AS rate_limit_errors,
                   SUM(total_tokens) AS total_tokens,
                   SUM(estimated_cost_usd) AS estimated_cost_usd,
                   AVG(latency_ms) AS avg_latency_ms
            FROM api_usage_logs
            WHERE created_at >= ?
            GROUP BY provider_id, model
            ORDER BY total_requests DESC
            """,
            (since,),
        ).fetchall()

        errors = conn.execute(
            """
            SELECT provider_name, model, status, error_message, created_at
            FROM api_usage_logs
            WHERE status != 'success' AND created_at >= ?
            ORDER BY created_at DESC LIMIT 20
            """,
            (since,),
        ).fetchall()

    by_provider = [dict(r) for r in rows]
    totals = {
        "total_requests": sum(r["total_requests"] for r in by_provider),
        "successful_requests": sum(r["successful_requests"] for r in by_provider),
        "failed_requests": sum(r["failed_requests"] for r in by_provider),
        "rate_limit_errors": sum(r["rate_limit_errors"] for r in by_provider),
        "total_tokens": sum(r["total_tokens"] or 0 for r in by_provider),
        "estimated_cost_usd": round(sum(r["estimated_cost_usd"] or 0.0 for r in by_provider), 4),
    }
    return {
        "period": period,
        "since": since,
        "totals": totals,
        "by_provider": by_provider,
        "recent_errors": [dict(e) for e in errors],
    }


# ---- Conversations & Messages ----
def list_conversations(user_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, department, created_at, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC LIMIT 60",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def create_conversation(user_id: str, title: str, department: str = "bim") -> dict[str, Any]:
    cid = str(uuid.uuid4())
    now = _now_iso()
    clean_title = (title.strip() or "New conversation")[:80]
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO conversations (id, user_id, title, department, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (cid, user_id, clean_title, department, now, now),
        )
    return {"id": cid, "user_id": user_id, "title": clean_title, "department": department, "created_at": now, "updated_at": now}


def get_conversation(user_id: str, conversation_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, user_id, title, department, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not row:
            return None
        conv = dict(row)
        msg_rows = conn.execute(
            "SELECT id, role, content, attachments_json, sources_json, tool_result_json, provider, created_at FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
            (conversation_id,),
        ).fetchall()
        messages: list[dict[str, Any]] = []
        for m in msg_rows:
            messages.append(
                {
                    "id": m["id"],
                    "role": m["role"],
                    "text": m["content"],
                    "attachments": json.loads(m["attachments_json"] or "[]"),
                    "sources": json.loads(m["sources_json"] or "[]"),
                    "tool_result": json.loads(m["tool_result_json"]) if m["tool_result_json"] else None,
                    "provider": m["provider"],
                    "created_at": m["created_at"],
                }
            )
        conv["messages"] = messages
        return conv


def rename_conversation(user_id: str, conversation_id: str, title: str) -> dict[str, Any] | None:
    clean_title = (title.strip() or "Untitled conversation")[:80]
    now = _now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
            (clean_title, now, conversation_id, user_id),
        )
        if cur.rowcount == 0:
            return None
    return {"id": conversation_id, "title": clean_title, "updated_at": now}


def delete_conversation(user_id: str, conversation_id: str) -> bool:
    with get_conn() as conn:
        conn.execute("DELETE FROM attachments WHERE user_id = ? AND conversation_id = ?", (user_id, conversation_id))
        cur = conn.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id))
        return cur.rowcount > 0


def delete_all_conversations(user_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM attachments WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    attachments: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    tool_result: dict[str, Any] | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    mid = str(uuid.uuid4())
    now = _now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, content, attachments_json, sources_json, tool_result_json, provider, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mid,
                conversation_id,
                role,
                content,
                json.dumps(attachments or [], ensure_ascii=False),
                json.dumps(sources or [], ensure_ascii=False),
                json.dumps(tool_result, ensure_ascii=False) if tool_result is not None else None,
                provider,
                now,
            ),
        )
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
    return {"id": mid, "created_at": now}


# ---- Attachments ----
def save_attachment(
    user_id: str,
    filename: str,
    ext: str,
    mime_type: str,
    file_size: int,
    file_kind: str,
    extracted_text: str,
    image_b64: str | None = None,
    summary_meta: str = "",
    conversation_id: str | None = None,
) -> dict[str, Any]:
    aid = str(uuid.uuid4())
    now = _now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO attachments (id, user_id, conversation_id, filename, ext, mime_type, file_size, file_kind, extracted_text, image_b64, summary_meta, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (aid, user_id, conversation_id, filename, ext, mime_type, file_size, file_kind, extracted_text, image_b64, summary_meta, now),
        )
    return {
        "id": aid,
        "filename": filename,
        "ext": ext,
        "mime_type": mime_type,
        "file_size": file_size,
        "file_kind": file_kind,
        "summary_meta": summary_meta,
    }


def bind_attachments_to_conversation(user_id: str, attachment_ids: list[str], conversation_id: str) -> None:
    if not attachment_ids:
        return
    placeholders = ",".join("?" for _ in attachment_ids)
    with get_conn() as conn:
        conn.execute(
            f"UPDATE attachments SET conversation_id = ? WHERE user_id = ? AND id IN ({placeholders})",
            [conversation_id, user_id, *attachment_ids],
        )


def get_attachments_for_conversation(user_id: str, conversation_id: str, extra_ids: list[str] | None = None) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM attachments WHERE user_id = ? AND conversation_id = ? ORDER BY created_at ASC",
            (user_id, conversation_id),
        ).fetchall()
        by_id = {r["id"]: dict(r) for r in rows}
        if extra_ids:
            placeholders = ",".join("?" for _ in extra_ids)
            extra_rows = conn.execute(
                f"SELECT * FROM attachments WHERE user_id = ? AND id IN ({placeholders}) ORDER BY created_at ASC",
                [user_id, *extra_ids],
            ).fetchall()
            for r in extra_rows:
                by_id[r["id"]] = dict(r)
        return list(by_id.values())


def delete_attachment(user_id: str, attachment_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM attachments WHERE id = ? AND user_id = ?", (attachment_id, user_id))
        return cur.rowcount > 0
