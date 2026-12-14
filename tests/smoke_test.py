from __future__ import annotations

import base64
import os
from pathlib import Path
from fastapi.testclient import TestClient

from app.image_gen import strip_image_trigger
from app.main import app
from app.url_ingestor import normalize_cloud_url
from app.web_search import parse_ddg_html


def run_tests() -> None:
    client = TestClient(app)

    # 1. Health check
    health = client.get("/api/health")
    assert health.status_code == 200, health.text
    assert health.json()["indexed_chunks"] >= 4

    # 2. RBAC isolation: site_qaqc must NOT retrieve tendering_qs commercial docs
    qa_resp = client.post(
        "/api/chat",
        json={"query": "tender unit rates margin", "department": "site_qaqc"},
    )
    assert qa_resp.status_code == 200, qa_resp.text
    for src in qa_resp.json()["sources"]:
        assert src["department"] != "tendering_qs", "RBAC leak detected!"

    # 3. Tendering QS CAN retrieve tendering_qs commercial docs
    qs_resp = client.post(
        "/api/chat",
        json={"query": "tender unit rates margin BOQ", "department": "tendering_qs"},
    )
    assert qs_resp.status_code == 200, qs_resp.text
    assert any(s["department"] == "tendering_qs" for s in qs_resp.json()["sources"])

    # 4. MCP tool execution & Graphic Design SVG tool
    bim_tool = client.post(
        "/api/chat",
        json={
            "query": "Audit Revit model 3008-S420",
            "department": "bim",
            "tool_name": "audit_revit_model",
            "tool_params": {"project_code": "3008-S420"},
        },
    )
    assert bim_tool.status_code == 200, bim_tool.text
    assert bim_tool.json()["tool_result"]["checks"]["workset_compliance"] == "PASS"

    gfx_tool = client.post(
        "/api/chat",
        json={
            "query": "Create org chart",
            "department": "bim",
            "tool_name": "create_graphic_design",
            "history": [{"role": "user", "text": "hello"}],
        },
    )
    assert gfx_tool.status_code == 200, gfx_tool.text
    assert "<svg" in gfx_tool.json()["tool_result"]["svg"]

    forbidden_tool = client.post(
        "/api/chat",
        json={
            "query": "Check BOQ",
            "department": "site_qaqc",
            "tool_name": "check_boq_vs_spec",
        },
    )
    assert forbidden_tool.status_code == 403

    # 5. Base64 JSON upload test (CSV)
    csv_b64 = base64.b64encode(b"Tag,Width,Height\nAL-02,900,3200\n").decode("ascii")
    up_resp = client.post(
        "/api/upload_json",
        json={"department": "bim", "filename": "test_doors.csv", "content_base64": csv_b64},
    )
    assert up_resp.status_code == 200, up_resp.text
    assert up_resp.json()["added_chunks"] >= 1

    # 6. Web search HTML parser check
    sample_html = (
        '<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fuae-code">UAE Code</a>'
        '<a class="result__snippet">Fire &amp; Life Safety Guide</a>'
    )
    parsed = parse_ddg_html(sample_html)
    assert len(parsed) == 1 and parsed[0]["url"] == "https://example.com/uae-code"

    # 7. Cloud URL normalizer checks
    gd_url, _ = normalize_cloud_url("https://drive.google.com/file/d/abc123XYZ/view?usp=sharing")
    assert gd_url == "https://drive.google.com/uc?export=download&id=abc123XYZ"
    gdoc_url, ext = normalize_cloud_url("https://docs.google.com/document/d/doc999/edit")
    assert gdoc_url == "https://docs.google.com/document/d/doc999/export?format=txt" and ext == ".txt"
    od_url, _ = normalize_cloud_url("https://contoso.sharepoint.com/:b:/s/eng/file.pdf?e=123")
    assert "download=1" in od_url

    # 8. Image trigger stripping & Gemini provider guard
    assert strip_image_trigger("create image of a flat 2D vector logo") == "a flat 2D vector logo"
    prev_provider = os.environ.get("LLM_PROVIDER")
    prev_key = os.environ.get("GEMINI_API_KEY")
    try:
        os.environ["LLM_PROVIDER"] = "gemini"
        os.environ["GEMINI_API_KEY"] = ""
        try:
            client.post("/api/chat", json={"query": "hello", "department": "bim"})
            assert False, "Expected RuntimeError when GEMINI_API_KEY is missing"
        except RuntimeError as exc:
            assert "GEMINI_API_KEY" in str(exc)
    finally:
        if prev_provider is None:
            os.environ.pop("LLM_PROVIDER", None)
        else:
            os.environ["LLM_PROVIDER"] = prev_provider
        if prev_key is None:
            os.environ.pop("GEMINI_API_KEY", None)
        else:
            os.environ["GEMINI_API_KEY"] = prev_key


    # 9. In-app AI settings API check
    env_file = Path(".env")
    had_env = env_file.exists()
    old_env_text = env_file.read_text(encoding="utf-8") if had_env else ""
    try:
        s_get = client.get("/api/settings")
        assert s_get.status_code == 200, s_get.text
        s_post = client.post(
            "/api/settings",
            json={
                "provider": "gemini",
                "gemini_api_key": "AIzaSyTestKey12345678",
                "gemini_model": "gemini-2.5-flash",
                "gemini_image_model": "gemini-2.5-flash-image",
            },
        )
        assert s_post.status_code == 200, s_post.text
        assert s_post.json()["masked_gemini_key"] == "AIza...5678"
    finally:
        if had_env:
            env_file.write_text(old_env_text, encoding="utf-8")
        elif env_file.exists():
            env_file.unlink()
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("LLM_PROVIDER", None)

    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    run_tests()
