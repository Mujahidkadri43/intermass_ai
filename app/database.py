from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import BASE_DIR

DB_PATH = BASE_DIR / "data" / "intermass.db"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                is_verified INTEGER NOT NULL DEFAULT 0,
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

            CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, created_at ASC);
            CREATE INDEX IF NOT EXISTS idx_att_user_conv ON attachments(user_id, conversation_id);
            """
        )


# ---- Users ----
def get_user_by_email(email: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE lower(email) = lower(?)", (email.strip(),)).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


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
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO users (id, email, full_name, password_hash, is_verified, verification_code, verification_expires, auth_method, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                email.strip().lower(),
                full_name.strip() or email.split("@", 1)[0],
                password_hash,
                1 if is_verified else 0,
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
