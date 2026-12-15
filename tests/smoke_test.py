from __future__ import annotations

import base64
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.database import DB_PATH, init_db
from app.main import app


def _reset_db() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
    init_db()


def run_smoke_tests() -> None:
    _reset_db()
    client = TestClient(app)

    # 1. Health & OpenRouter default
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    h = r.json()
    assert h["version"] == "4.0.0", h
    assert h["default_provider"] == "openrouter", h
    assert h["required_domain"] == "intermass.ae", h

    # 2. Reject non-@intermass.ae email
    r = client.post(
        "/auth/register",
        json={"full_name": "External User", "email": "outsider@gmail.com", "password": "Password123!"},
    )
    assert r.status_code == 403, f"Expected 403 for gmail, got {r.status_code}"

    # 3. Register & verify User 1 (becomes Admin automatically)
    r = client.post(
        "/auth/register",
        json={"full_name": "Mujahid Admin", "email": "mujahid@intermass.ae", "password": "Password123!"},
    )
    assert r.status_code == 200, r.text
    code1 = r.json()["verification_code_preview"]
    r = client.post("/auth/verify-email", json={"email": "mujahid@intermass.ae", "code": code1})
    assert r.status_code == 200, r.text
    assert r.json()["user"]["is_admin"] is True

    # 4. Verify OpenRouter is permanent global default & employee-safe endpoint hides keys
    r = client.get("/api/providers/available")
    assert r.status_code == 200, r.text
    avail = r.json()
    assert avail["default_provider_id"] == "openrouter"
    for p in avail["providers"]:
        assert "api_key" not in p
        assert "masked_api_key" not in p
        assert "encrypted_api_key" not in p

    # 5. Admin stores OpenRouter key -> verify encrypted in SQLite & masked in API response
    fake_or_key = "sk-or-v1-supersecretkey123456789999"
    r = client.put(
        "/api/admin/providers/openrouter",
        json={"api_key": fake_or_key},
    )
    assert r.status_code == 200, r.text
    updated_or = r.json()
    assert "api_key" not in updated_or
    assert updated_or["masked_api_key"] == "sk-o...9999", updated_or
    assert updated_or["has_api_key"] is True

    conn = sqlite3.connect(str(DB_PATH))
    enc_val = conn.execute("SELECT encrypted_api_key FROM ai_providers WHERE id='openrouter'").fetchone()[0]
    conn.close()
    assert enc_val.startswith("enc:v1:"), f"Expected encrypted key, got {enc_val}"
    assert fake_or_key not in enc_val

    # 6. Admin CRUD: create custom OpenAI-compatible provider, update, delete; block deleting default
    r = client.post(
        "/api/admin/providers",
        json={
            "id": "vllm-local",
            "name": "Intermass vLLM",
            "protocol": "openai_compat",
            "api_endpoint": "http://10.0.0.50:8000/v1",
            "default_model": "qwen2.5-32b",
            "approved_for_confidential": True,
        },
    )
    assert r.status_code == 200, r.text
    r = client.delete("/api/admin/providers/openrouter")
    assert r.status_code == 400, "Must block deleting active global default provider"
    r = client.delete("/api/admin/providers/vllm-local")
    assert r.status_code == 200, r.text

    # 7. Upload CSV attachment & verify Confidential Document Guard blocks unapproved provider
    csv_b64 = base64.b64encode(b"Item,Qty,Unit\nConcrete,120,m3\nSteel,15,ton\n").decode("ascii")
    r = client.post(
        "/api/attachments/upload_json",
        json={"filename": "boq_sample.csv", "content_base64": csv_b64, "mime_type": "text/csv"},
    )
    assert r.status_code == 200, r.text
    att_id = r.json()["id"]

    # Enable strict confidential mode & verify chat with attachment to unapproved OpenRouter is blocked (403)
    r = client.put("/api/admin/settings", json={"strict_confidential_mode": True})
    assert r.status_code == 200, r.text
    r = client.post(
        "/api/chat",
        json={"query": "Summarize this BOQ", "department": "tendering_qs", "attachment_ids": [att_id]},
    )
    assert r.status_code == 403, f"Expected 403 Confidential Guard, got {r.status_code}: {r.text}"

    # Verify usage monitoring logged the blocked confidential attempt
    r = client.get("/api/admin/usage?period=daily")
    assert r.status_code == 200, r.text
    usage = r.json()
    assert usage["totals"]["failed_requests"] >= 1, usage

    # Disable strict confidential mode & clear OpenRouter key to test Demo fallback chat + conversation persistence
    client.put("/api/admin/settings", json={"strict_confidential_mode": False})
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("UPDATE ai_providers SET encrypted_api_key='' WHERE id='openrouter'")
    conn.commit()
    conn.close()

    r = client.post(
        "/api/chat",
        json={"query": "Summarize BOQ", "department": "tendering_qs", "attachment_ids": [att_id], "provider_id": "groq"},
    )
    assert r.status_code == 200, r.text
    chat_data = r.json()
    conv_id = chat_data["conversation_id"]
    assert "boq_sample.csv" in chat_data["answer"]

    # Verify temporary provider_id='groq' did NOT change global default (still openrouter)
    r = client.get("/api/providers/available")
    assert r.json()["default_provider_id"] == "openrouter"

    # 8. Register & verify User 2 (regular non-admin employee)
    client2 = TestClient(app)
    r = client2.post(
        "/auth/register",
        json={"full_name": "Engineer Two", "email": "eng2@intermass.ae", "password": "Password123!"},
    )
    assert r.status_code == 200, r.text
    code2 = r.json()["verification_code_preview"]
    r = client2.post("/auth/verify-email", json={"email": "eng2@intermass.ae", "code": code2})
    assert r.status_code == 200, r.text
    assert r.json()["user"]["is_admin"] is False

    # Verify strict Admin RBAC: non-admin receives 403 on all admin routes
    assert client2.get("/api/admin/providers").status_code == 403
    assert client2.put("/api/admin/settings", json={"default_provider_id": "groq"}).status_code == 403
    assert client2.get("/api/admin/usage").status_code == 403

    # Verify private conversation isolation: User 2 cannot read User 1's conversation
    assert client2.get(f"/api/conversations/{conv_id}").status_code == 404

    print("ALL INTERMASS AI v4.0.0 SMOKE TESTS PASSED!")


if __name__ == "__main__":
    run_smoke_tests()
