from __future__ import annotations

import os
import time
import json
from typing import Any, AsyncIterator

import httpx

from app.database import (
    get_app_settings,
    get_provider,
    list_providers,
    log_api_usage,
)

# Published per-1M-token USD rates for known paid models (input, output).
# Free models (:free, openrouter/free, ollama, etc.) and unverified custom models record $0.00.

_SHARED_HTTP_CLIENT: httpx.AsyncClient | None = None


def get_shared_http_client() -> httpx.AsyncClient:
    global _SHARED_HTTP_CLIENT
    if _SHARED_HTTP_CLIENT is None or _SHARED_HTTP_CLIENT.is_closed:
        _SHARED_HTTP_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(90.0, connect=10.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=30.0),
        )
    return _SHARED_HTTP_CLIENT

KNOWN_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "google/gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
    "muse-ember-1.1": (0.07, 0.35),
}


def estimate_cost_usd(provider_id: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    m = (model or "").strip().lower()
    if provider_id == "ollama" or m == "openrouter/free" or ":free" in m:
        return 0.0
    rates = KNOWN_MODEL_PRICING_PER_1M.get(m)
    if not rates:
        return 0.0
    in_rate, out_rate = rates
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 6)


def _build_prompt_and_images(
    user_query: str,
    rag_chunks: list[dict[str, Any]],
    tool_result: dict[str, Any] | None = None,
    web_results: list[dict[str, str]] | None = None,
    attachments: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    context_blocks: list[str] = []
    image_attachments: list[dict[str, str]] = []

    if attachments:
        for att in attachments:
            fname = att.get("filename", "document")
            meta = att.get("summary_meta", "")
            if att.get("file_kind") == "image" and att.get("image_b64"):
                image_attachments.append(
                    {
                        "filename": fname,
                        "mime_type": att.get("mime_type", "image/png"),
                        "b64": att["image_b64"],
                    }
                )
                context_blocks.append(f"[Attached Image: {fname} | {meta}] (Visual content provided directly to you.)")
            else:
                extracted = (att.get("extracted_text") or "").strip()
                if extracted:
                    context_blocks.append(f"[Uploaded Document: {fname} | {meta}]\n{extracted}")

    if rag_chunks:
        for c in rag_chunks:
            context_blocks.append(f"[Internal Knowledge Base: {c['doc_id']} | Score: {c['score']}]\n{c['excerpt']}")
    if web_results:
        for idx, w in enumerate(web_results, start=1):
            context_blocks.append(f"[Web Source {idx}: {w['title']} | {w['url']}]\n{w['snippet']}")
    if tool_result:
        if "svg" in tool_result:
            context_blocks.append("[Graphic Design Tool] An SVG graphic has already been generated and rendered visually below your message.")
        else:
            context_blocks.append(f"[Tool Output]\n{tool_result}")

    context_section = "Relevant Context & Uploaded Documents:\n" + "\n\n".join(context_blocks) + "\n\n" if context_blocks else ""
    q_low = user_query.lower()
    wants_refs = any(
        k in q_low
        for k in (
            "source", "sources", "reference", "references", "cite", "citation",
            "which file", "which document", "which page", "where did you get",
            "where is this from", "where does it say", "show me the ref",
        )
    )
    if (attachments or rag_chunks) and wants_refs:
        citation_rule = (
            "The user explicitly asked for references/sources. Provide the exact document name, page, sheet, or section "
            "from the provided context without inventing any citation."
        )
    elif attachments or rag_chunks:
        citation_rule = (
            "Use the provided document/knowledge context internally for full accuracy, but DO NOT display document filenames, "
            "file references, page numbers, source citations, internal file paths, or document links in your response."
        )
    else:
        citation_rule = "Respond naturally with the exact level of detail needed for the user's request."
    return f"{context_section}User Request:\n{user_query}\n\n{citation_rule}", image_attachments


def _build_history(history: list[dict[str, str]] | None) -> list[dict[str, Any]]:
    chat_messages: list[dict[str, Any]] = []
    for msg in (history or [])[-20:]:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("text", "")).strip()
        if text:
            chat_messages.append({"role": role, "content": text})
    return chat_messages


class ProviderCallError(RuntimeError):
    def __init__(self, message: str, status_code: int = 500, rate_limited: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.rate_limited = rate_limited


async def _call_single_provider(
    provider: dict[str, Any],
    model: str,
    system_prompt: str,
    augmented_prompt: str,
    chat_messages: list[dict[str, Any]],
    image_attachments: list[dict[str, str]],
    enforce_zdr: bool = False,
) -> dict[str, Any]:
    protocol = provider["protocol"]
    endpoint = provider["api_endpoint"].rstrip("/")
    api_key = (provider.get("api_key") or "").strip()

    if protocol != "ollama" and not api_key:
        raise ProviderCallError(f"{provider['name']} API key is not configured.", status_code=401)
    if "{ACCOUNT_ID}" in endpoint:
        raise ProviderCallError(
            f"{provider['name']} endpoint still contains {{ACCOUNT_ID}}. Update it in Admin Settings.",
            status_code=400,
        )

    if protocol == "gemini":
        gemini_contents: list[dict[str, Any]] = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in chat_messages
        ]
        user_parts: list[dict[str, Any]] = [{"text": augmented_prompt}]
        for img in image_attachments[:5]:
            user_parts.append({"inlineData": {"mimeType": img["mime_type"], "data": img["b64"]}})
        gemini_contents.append({"role": "user", "parts": user_parts})

        url = f"{endpoint}/models/{model}:generateContent"
        client = get_shared_http_client()
        if True:
            resp = await client.post(
                url,
                headers={"x-goog-api-key": api_key, "content-type": "application/json"},
                json={
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": gemini_contents,
                    "generationConfig": {"temperature": 0.3, "maxOutputTokens": 4096},
                },
            )
        if resp.status_code >= 400:
            raise ProviderCallError(
                f"{provider['name']} error ({resp.status_code}): {resp.text[:260]}",
                status_code=resp.status_code,
                rate_limited=(resp.status_code == 429),
            )
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderCallError(f"{provider['name']} returned no candidates.", status_code=502)
        parts = candidates[0].get("content", {}).get("parts", [])
        answer_text = "".join(p.get("text", "") for p in parts if "text" in p).strip()
        usage = data.get("usageMetadata") or {}
        pt = int(usage.get("promptTokenCount") or 0)
        ct = int(usage.get("candidatesTokenCount") or 0)
        tt = int(usage.get("totalTokenCount") or (pt + ct))
        if not answer_text:
            raise ProviderCallError(f"{provider['name']} returned an empty response.", status_code=502)
        return {"answer": answer_text, "used_model": model, "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}

    if protocol in {"openrouter", "openai_compat", "cloudflare"}:
        if image_attachments:
            user_content: Any = [{"type": "text", "text": augmented_prompt}]
            for img in image_attachments[:4]:
                user_content.append({"type": "image_url", "image_url": {"url": f"data:{img['mime_type']};base64,{img['b64']}"}})
        else:
            user_content = augmented_prompt

        messages_payload = [{"role": "system", "content": system_prompt}, *chat_messages, {"role": "user", "content": user_content}]
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {"model": model, "messages": messages_payload, "temperature": 0.3}
        if protocol == "openrouter":
            headers["HTTP-Referer"] = os.getenv("PUBLIC_BASE_URL", "https://ai.intermass.ae").strip() or "https://ai.intermass.ae"
            headers["X-Title"] = "Intermass AI"
            if enforce_zdr and ":free" not in model and model != "openrouter/free":
                body["provider"] = {"zdr": True, "data_collection": "deny"}

        chat_url = endpoint if endpoint.endswith("/chat/completions") else f"{endpoint}/chat/completions"
        client = get_shared_http_client()
        if True:
            resp = await client.post(chat_url, headers=headers, json=body)
        if resp.status_code >= 400:
            raise ProviderCallError(
                f"{provider['name']} error ({resp.status_code}): {resp.text[:260]}",
                status_code=resp.status_code,
                rate_limited=(resp.status_code == 429),
            )
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderCallError(f"{provider['name']} returned no choices.", status_code=502)
        answer_text = (choices[0].get("message", {}).get("content") or "").strip()
        used_model = str(data.get("model") or model)
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        if not answer_text:
            raise ProviderCallError(f"{provider['name']} returned an empty response.", status_code=502)
        return {"answer": answer_text, "used_model": used_model, "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}

    if protocol == "claude":
        if image_attachments:
            user_blocks: list[dict[str, Any]] = [
                {"type": "image", "source": {"type": "base64", "media_type": img["mime_type"], "data": img["b64"]}}
                for img in image_attachments[:4]
            ]
            user_blocks.append({"type": "text", "text": augmented_prompt})
            claude_messages = [*chat_messages, {"role": "user", "content": user_blocks}]
        else:
            claude_messages = [*chat_messages, {"role": "user", "content": augmented_prompt}]
        client = get_shared_http_client()
        if True:
            resp = await client.post(
                f"{endpoint}/messages" if not endpoint.endswith("/messages") else endpoint,
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={"model": model, "max_tokens": 2048, "system": system_prompt, "messages": claude_messages},
            )
        if resp.status_code >= 400:
            raise ProviderCallError(
                f"{provider['name']} error ({resp.status_code}): {resp.text[:260]}",
                status_code=resp.status_code,
                rate_limited=(resp.status_code == 429),
            )
        data = resp.json()
        usage = data.get("usage") or {}
        pt = int(usage.get("input_tokens") or 0)
        ct = int(usage.get("output_tokens") or 0)
        return {
            "answer": data["content"][0]["text"],
            "used_model": model,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        }

    if protocol == "ollama":
        user_msg: dict[str, Any] = {"role": "user", "content": augmented_prompt}
        if image_attachments:
            user_msg["images"] = [img["b64"] for img in image_attachments[:3]]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        client = get_shared_http_client()
        if True:
            resp = await client.post(
                f"{endpoint}/api/chat",
                headers=headers,
                json={"model": model, "stream": False, "messages": [{"role": "system", "content": system_prompt}, *chat_messages, user_msg]},
            )
        if resp.status_code >= 400:
            raise ProviderCallError(f"{provider['name']} error ({resp.status_code}): {resp.text[:260]}", status_code=resp.status_code)
        data = resp.json()
        pt = int(data.get("prompt_eval_count") or 0)
        ct = int(data.get("eval_count") or 0)
        return {
            "answer": data.get("message", {}).get("content", "").strip() or "(Empty response)",
            "used_model": model,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        }

    raise ProviderCallError(f"Unsupported protocol: {protocol}", status_code=400)


def _offline_demo_answer(
    attachments: list[dict[str, Any]] | None,
    rag_chunks: list[dict[str, Any]],
    tool_result: dict[str, Any] | None,
    provider_label: str = "demo (offline — configure OpenRouter key in Admin Settings)",
) -> dict[str, Any]:
    lines = ["**Intermass AI (Demo Mode — No Active API Key Configured Yet)**"]
    lines.append("Open **Settings → Admin Settings → AI API Management** to add your **OpenRouter** API key (or another provider).")
    if attachments:
        lines.append("\nUploaded document(s) processed:")
        for att in attachments:
            preview = (att.get("extracted_text") or "").splitlines()[:3]
            snippet = " ".join(preview)[:220]
            lines.append(f"- **{att['filename']}** ({att.get('summary_meta', '')}): {snippet}")
    if rag_chunks:
        lines.append("\nRelevant internal knowledge:")
        for c in rag_chunks[:3]:
            snippet = c["excerpt"].splitlines()[0][:180]
            lines.append(f"- **{c['doc_id']}**: {snippet}")
    if tool_result and "svg" in tool_result:
        lines.append("\nGenerated an Intermass SVG graphic design below.")
    return {
        "provider": provider_label,
        "provider_id": "demo",
        "model": "demo",
        "answer": "\n".join(lines),
        "fallback_used": False,
        "fallback_notice": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
    }


async def route_chat_request(
    system_prompt: str,
    user_query: str,
    user_email: str,
    rag_chunks: list[dict[str, Any]],
    tool_result: dict[str, Any] | None = None,
    web_results: list[dict[str, str]] | None = None,
    history: list[dict[str, str]] | None = None,
    attachments: list[dict[str, Any]] | None = None,
    requested_provider_id: str | None = None,
    requested_model: str | None = None,
    is_confidential: bool = False,
) -> dict[str, Any]:
    settings = get_app_settings()
    global_default_id = str(settings.get("default_provider_id") or "openrouter").strip().lower()
    fallback_enabled = bool(settings.get("fallback_enabled", False))
    fallback_order = list(settings.get("fallback_order") or ["openrouter", "gemini", "groq"])
    strict_confidential = bool(settings.get("strict_confidential_mode", False))
    requires_confidential = bool(is_confidential or (strict_confidential and attachments))

    primary_id = (requested_provider_id or global_default_id or "openrouter").strip().lower()
    primary = get_provider(primary_id, include_secret=True)
    if not primary or not primary["is_enabled"]:
        primary = get_provider(global_default_id, include_secret=True) or get_provider("openrouter", include_secret=True)

    # Build ordered candidate list (primary first, then configured fallbacks if enabled)
    candidates: list[tuple[dict[str, Any], str]] = []
    if primary and primary["is_enabled"]:
        chosen_model = (requested_model or "").strip() if (requested_provider_id and requested_provider_id == primary["id"]) else (
            (requested_model or "").strip() if not requested_provider_id else ""
        )
        candidates.append((primary, chosen_model or primary["default_model"]))

    if fallback_enabled:
        seen = {c[0]["id"] for c in candidates}
        for fid in fallback_order:
            fid_clean = str(fid).strip().lower()
            if fid_clean in seen:
                continue
            fp = get_provider(fid_clean, include_secret=True)
            if fp and fp["is_enabled"] and fp["has_api_key"]:
                candidates.append((fp, fp["default_model"]))
                seen.add(fid_clean)

    # Enforce confidential document policy
    if requires_confidential:
        approved_candidates = [(p, m) for (p, m) in candidates if p["approved_for_confidential"]]
        if not approved_candidates:
            blocked_name = candidates[0][0]["name"] if candidates else primary_id
            log_api_usage(
                provider_id=primary_id,
                provider_name=blocked_name,
                model=requested_model or (candidates[0][1] if candidates else ""),
                user_email=user_email,
                status="blocked_confidential",
                error_message="Blocked by Confidential Document Guard: provider not approved for confidential documents.",
            )
            raise ProviderCallError(
                f"Confidential Document Guard: '{blocked_name}' is not approved for confidential Intermass documents. "
                "Please switch to an admin-approved provider (such as Paid ZDR or Self-Hosted Ollama) or update approval in Admin Settings.",
                status_code=403,
            )
        candidates = approved_candidates

    # If no candidate has an API key configured at all, gracefully return Demo Mode
    configured_candidates = [(p, m) for (p, m) in candidates if p["has_api_key"]]
    if not configured_candidates:
        return _offline_demo_answer(attachments, rag_chunks, tool_result)

    augmented_prompt, image_attachments = _build_prompt_and_images(
        user_query=user_query,
        rag_chunks=rag_chunks,
        tool_result=tool_result,
        web_results=web_results,
        attachments=attachments,
    )
    chat_messages = _build_history(history)

    first_provider_name = configured_candidates[0][0]["name"]
    first_error_summary = ""

    for idx, (prov, model) in enumerate(configured_candidates):
        is_fallback = idx > 0
        start_ts = time.perf_counter()
        last_exc: Exception | None = None

        # Retry once on transient timeout/network error
        for attempt in range(2):
            try:
                res = await _call_single_provider(
                    provider=prov,
                    model=model,
                    system_prompt=system_prompt,
                    augmented_prompt=augmented_prompt,
                    chat_messages=chat_messages,
                    image_attachments=image_attachments,
                    enforce_zdr=requires_confidential,
                )
                latency_ms = int((time.perf_counter() - start_ts) * 1000)
                cost = estimate_cost_usd(prov["id"], res["used_model"], res["prompt_tokens"], res["completion_tokens"])
                log_api_usage(
                    provider_id=prov["id"],
                    provider_name=prov["name"],
                    model=res["used_model"],
                    user_email=user_email,
                    status="success",
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    total_tokens=res["total_tokens"],
                    estimated_cost_usd=cost,
                    fallback_used=is_fallback,
                    latency_ms=latency_ms,
                )
                notice = None
                if is_fallback:
                    notice = f"{first_provider_name} was unavailable ({first_error_summary}) — automatically completed via {prov['name']} ({res['used_model']})."
                return {
                    "provider": f"{prov['name']} ({res['used_model']})",
                    "provider_id": prov["id"],
                    "model": res["used_model"],
                    "answer": res["answer"],
                    "fallback_used": is_fallback,
                    "fallback_notice": notice,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["total_tokens"],
                    "estimated_cost_usd": cost,
                }
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_exc = ProviderCallError(f"Network/timeout error: {exc}", status_code=504)
                if attempt == 0:
                    continue
            except ProviderCallError as exc:
                last_exc = exc
                break
            except Exception as exc:
                last_exc = ProviderCallError(str(exc), status_code=500)
                break

        latency_ms = int((time.perf_counter() - start_ts) * 1000)
        err_msg = str(last_exc or "Unknown provider error")
        is_rl = isinstance(last_exc, ProviderCallError) and last_exc.rate_limited
        log_api_usage(
            provider_id=prov["id"],
            provider_name=prov["name"],
            model=model,
            user_email=user_email,
            status="rate_limited" if is_rl else "error",
            fallback_used=is_fallback,
            latency_ms=latency_ms,
            error_message=err_msg,
        )
        if idx == 0:
            first_error_summary = "rate limit 429" if is_rl else f"HTTP {getattr(last_exc, 'status_code', 502)}"

    raise ProviderCallError(
        f"All configured AI providers failed. Primary ({first_provider_name}): {first_error_summary}.",
        status_code=502,
    )


async def test_provider_connection(provider_id: str) -> dict[str, Any]:
    prov = get_provider(provider_id, include_secret=True)
    if not prov:
        return {"ok": False, "message": f"Provider '{provider_id}' not found.", "models": []}

    protocol = prov["protocol"]
    endpoint = prov["api_endpoint"].rstrip("/")
    api_key = (prov.get("api_key") or "").strip()

    if protocol != "ollama" and not api_key:
        return {"ok": False, "message": "No API key saved for this provider yet.", "models": []}
    if "{ACCOUNT_ID}" in endpoint:
        return {"ok": False, "message": "Replace {ACCOUNT_ID} in the endpoint URL with your Cloudflare Account ID.", "models": []}

    start_ts = time.perf_counter()
    discovered_models: list[str] = []
    quota_info: dict[str, Any] | None = None

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            if protocol == "gemini":
                resp = await client.get(f"{endpoint}/models", headers={"x-goog-api-key": api_key})
                if resp.status_code >= 400:
                    return {"ok": False, "message": f"Gemini returned HTTP {resp.status_code}: {resp.text[:180]}", "models": []}
                raw_models = resp.json().get("models") or []
                discovered_models = [
                    str(m.get("name", "")).replace("models/", "")
                    for m in raw_models
                    if "generateContent" in (m.get("supportedGenerationMethods") or [])
                ][:25]

            elif protocol == "ollama":
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                resp = await client.get(f"{endpoint}/api/tags", headers=headers)
                if resp.status_code >= 400:
                    return {"ok": False, "message": f"Ollama returned HTTP {resp.status_code}", "models": []}
                discovered_models = [str(m.get("name", "")) for m in (resp.json().get("models") or []) if m.get("name")][:25]

            elif protocol == "claude":
                resp = await client.get(
                    f"{endpoint}/models",
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                )
                if resp.status_code >= 400:
                    return {"ok": False, "message": f"Claude returned HTTP {resp.status_code}: {resp.text[:180]}", "models": []}
                discovered_models = [str(m.get("id", "")) for m in (resp.json().get("data") or []) if m.get("id")][:25]

            elif protocol == "cloudflare":
                # Cloudflare Workers AI does not support GET /ai/v1/models (returns HTTP 405).
                # Use GET /ai/models/search (with /v1 stripped) to verify token + list models,
                # and fall back to a minimal POST /chat/completions probe if needed.
                cf_base = endpoint.replace("/chat/completions", "").rstrip("/")
                if cf_base.endswith("/ai/v1"):
                    search_url = cf_base[:-3] + "/models/search?per_page=25"
                else:
                    search_url = cf_base + "/models/search?per_page=25"
                resp = await client.get(search_url, headers={"Authorization": f"Bearer {api_key}"})
                if resp.status_code == 200:
                    raw_cf = resp.json().get("result") or []
                    discovered_models = [str(m.get("name", "")) for m in raw_cf if isinstance(m, dict) and m.get("name")][:25]
                else:
                    # Fallback: minimal chat completion test
                    chat_url = endpoint if endpoint.endswith("/chat/completions") else f"{endpoint}/chat/completions"
                    probe = await client.post(
                        chat_url,
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            "model": prov["default_model"],
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 5,
                        },
                    )
                    if probe.status_code >= 400:
                        return {"ok": False, "message": f"Cloudflare Workers AI returned HTTP {probe.status_code}: {probe.text[:180]}", "models": []}
                    discovered_models = [prov["default_model"]]

            else:
                # openrouter, openai_compat, cloudflare
                models_url = endpoint.replace("/chat/completions", "") + "/models"
                resp = await client.get(models_url, headers={"Authorization": f"Bearer {api_key}"})
                if resp.status_code >= 400:
                    return {"ok": False, "message": f"{prov['name']} returned HTTP {resp.status_code}: {resp.text[:180]}", "models": []}
                data = resp.json()
                raw_list = data.get("data") or data.get("models") or []
                discovered_models = [str(m.get("id") or m.get("name") or "") for m in raw_list if isinstance(m, dict) and (m.get("id") or m.get("name"))][:30]

                if protocol == "openrouter":
                    try:
                        key_resp = await client.get(
                            "https://openrouter.ai/api/v1/key",
                            headers={"Authorization": f"Bearer {api_key}"},
                        )
                        if key_resp.status_code == 200:
                            kd = key_resp.json().get("data") or {}
                            quota_info = {
                                "usage_usd": kd.get("usage"),
                                "limit_usd": kd.get("limit"),
                                "limit_remaining_usd": kd.get("limit_remaining"),
                                "is_free_tier": kd.get("is_free_tier"),
                            }
                    except Exception:
                        pass

        latency_ms = int((time.perf_counter() - start_ts) * 1000)
        return {
            "ok": True,
            "message": f"Connected to {prov['name']} in {latency_ms} ms ({len(discovered_models)} models retrieved).",
            "latency_ms": latency_ms,
            "models": discovered_models,
            "quota": quota_info,
        }
    except Exception as exc:
        return {"ok": False, "message": f"Connection failed: {exc}", "models": []}


async def fetch_openrouter_live_quota() -> dict[str, Any] | None:
    prov = get_provider("openrouter", include_secret=True)
    if not prov or not prov.get("api_key"):
        return None
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                "https://openrouter.ai/api/v1/key",
                headers={"Authorization": f"Bearer {prov['api_key']}"},
            )
            if resp.status_code == 200:
                kd = resp.json().get("data") or {}
                return {
                    "usage_usd": kd.get("usage"),
                    "limit_usd": kd.get("limit"),
                    "limit_remaining_usd": kd.get("limit_remaining"),
                    "is_free_tier": kd.get("is_free_tier"),
                }
    except Exception:
        return None
    return None


async def _stream_openai_compat(
    provider: dict[str, Any],
    model: str,
    system_prompt: str,
    augmented_prompt: str,
    chat_messages: list[dict[str, Any]],
    image_attachments: list[dict[str, str]],
    enforce_zdr: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    endpoint = (provider.get("api_endpoint") or "").strip().rstrip("/")
    api_key = (provider.get("api_key") or "").strip()
    protocol = (provider.get("protocol") or "openai_compat").strip().lower()

    if image_attachments:
        user_content: Any = [{"type": "text", "text": augmented_prompt}]
        for img in image_attachments[:4]:
            user_content.append({"type": "image_url", "image_url": {"url": f"data:{img['mime_type']};base64,{img['b64']}"}})
    else:
        user_content = augmented_prompt

    messages_payload = [{"role": "system", "content": system_prompt}, *chat_messages, {"role": "user", "content": user_content}]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if protocol == "openrouter":
        headers["HTTP-Referer"] = os.getenv("PUBLIC_BASE_URL", "https://ai.intermass.ae").strip() or "https://ai.intermass.ae"
        headers["X-Title"] = "Intermass AI Enterprise Portal"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages_payload,
        "temperature": 0.3,
        "max_tokens": 4096,
        "stream": True,
    }
    if protocol == "openrouter":
        payload["stream_options"] = {"include_usage": True}
        if enforce_zdr and ":free" not in model and model != "openrouter/free":
            payload["provider"] = {"zdr": True, "data_collection": "deny"}

    chat_url = endpoint if endpoint.endswith("/chat/completions") else f"{endpoint}/chat/completions"
    client = get_shared_http_client()
    full_chunks: list[str] = []
    used_model = model
    pt = ct = tt = 0

    async with client.stream("POST", chat_url, headers=headers, json=payload) as resp:
        if resp.status_code >= 400:
            err_body = (await resp.aread()).decode("utf-8", errors="ignore")[:260]
            raise ProviderCallError(
                f"{provider['name']} error ({resp.status_code}): {err_body}",
                status_code=resp.status_code,
                rate_limited=(resp.status_code == 429),
            )
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw_data = line[5:].strip()
            if raw_data == "[DONE]":
                break
            try:
                evt = json.loads(raw_data)
            except Exception:
                continue
            if isinstance(evt.get("error"), dict):
                err_msg = evt["error"].get("message") or str(evt["error"])
                raise ProviderCallError(f"{provider['name']} stream error: {err_msg}", status_code=502)
            if evt.get("model"):
                used_model = evt["model"]
            usage = evt.get("usage")
            if isinstance(usage, dict):
                pt = int(usage.get("prompt_tokens") or pt)
                ct = int(usage.get("completion_tokens") or ct)
                tt = int(usage.get("total_tokens") or (pt + ct))
            choices = evt.get("choices") or []
            if choices:
                choice0 = choices[0]
                delta_obj = choice0.get("delta") or {}
                delta = delta_obj.get("content")
                if not delta and isinstance(choice0.get("message"), dict):
                    delta = choice0["message"].get("content")
                if isinstance(delta, list):
                    delta = "".join(
                        p.get("text", "") for p in delta if isinstance(p, dict) and p.get("text")
                    )
                if delta:
                    full_chunks.append(delta)
                    yield {"type": "delta", "text": delta}

    answer_text = "".join(full_chunks).strip()
    if not answer_text:
        raise ProviderCallError(f"{provider['name']} returned an empty stream.", status_code=502)
    if tt == 0:
        tt = pt + ct
    yield {
        "type": "provider_done",
        "result": {
            "answer": answer_text,
            "used_model": used_model,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": tt,
        },
    }


async def route_chat_stream(
    system_prompt: str,
    user_query: str,
    user_email: str,
    rag_chunks: list[dict[str, Any]],
    tool_result: dict[str, Any] | None = None,
    web_results: list[dict[str, str]] | None = None,
    history: list[dict[str, str]] | None = None,
    attachments: list[dict[str, Any]] | None = None,
    requested_provider_id: str | None = None,
    requested_model: str | None = None,
    is_confidential: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    settings = get_app_settings()
    all_provs = {p["id"]: p for p in list_providers(include_secret=True)}

    primary_id = (requested_provider_id or "").strip() or settings.get("default_provider_id") or "openrouter"
    if primary_id not in all_provs:
        primary_id = "openrouter"

    candidates: list[tuple[dict[str, Any], str]] = []
    seen_ids: set[str] = set()
    primary_prov = all_provs.get(primary_id)
    if primary_prov and primary_prov["is_enabled"]:
        chosen_model = (requested_model or "").strip() or primary_prov["default_model"]
        candidates.append((primary_prov, chosen_model))
        seen_ids.add(primary_id)

    if settings.get("fallback_enabled"):
        for fb_id in settings.get("fallback_order") or []:
            if fb_id in seen_ids:
                continue
            fb_prov = all_provs.get(fb_id)
            if fb_prov and fb_prov["is_enabled"] and fb_prov["has_api_key"]:
                candidates.append((fb_prov, fb_prov["default_model"]))
                seen_ids.add(fb_id)

    requires_confidential = bool(is_confidential or attachments) and bool(settings.get("strict_confidential_mode"))
    if requires_confidential:
        approved_candidates = [(p, m) for (p, m) in candidates if p.get("approved_for_confidential")]
        if not approved_candidates:
            blocked_name = candidates[0][0]["name"] if candidates else primary_id
            raise ProviderCallError(
                f"Confidential Document Guard: '{blocked_name}' is not approved for confidential Intermass documents.",
                status_code=403,
            )
        candidates = approved_candidates

    configured_candidates = [(p, m) for (p, m) in candidates if p["has_api_key"]]
    if not configured_candidates:
        demo = _offline_demo_answer(attachments, rag_chunks, tool_result)
        yield {"type": "delta", "text": demo["answer"]}
        yield {"type": "done", "result": demo}
        return

    augmented_prompt, image_attachments = _build_prompt_and_images(
        user_query=user_query,
        rag_chunks=rag_chunks,
        tool_result=tool_result,
        web_results=web_results,
        attachments=attachments,
    )
    chat_messages = _build_history(history)
    first_provider_name = configured_candidates[0][0]["name"]
    first_error_summary = ""

    for idx, (prov, model) in enumerate(configured_candidates):
        is_fallback = idx > 0
        start_ts = time.perf_counter()
        protocol = (prov.get("protocol") or "").lower()
        emitted_any = False
        try:
            res: dict[str, Any] | None = None
            if protocol in {"openrouter", "openai_compat"}:
                try:
                    async for ev in _stream_openai_compat(
                        provider=prov,
                        model=model,
                        system_prompt=system_prompt,
                        augmented_prompt=augmented_prompt,
                        chat_messages=chat_messages,
                        image_attachments=image_attachments,
                        enforce_zdr=requires_confidential,
                    ):
                        if ev["type"] == "delta":
                            emitted_any = True
                            yield ev
                        elif ev["type"] == "provider_done":
                            res = ev["result"]
                except Exception:
                    if emitted_any:
                        raise
                    # Auto-retry once via non-streaming call (handles free reasoning models that drop SSE)
                    res = await _call_single_provider(
                        provider=prov,
                        model=model,
                        system_prompt=system_prompt,
                        augmented_prompt=augmented_prompt,
                        chat_messages=chat_messages,
                        image_attachments=image_attachments,
                        enforce_zdr=requires_confidential,
                    )
                    yield {"type": "delta", "text": res["answer"]}
            else:
                res = await _call_single_provider(
                    provider=prov,
                    model=model,
                    system_prompt=system_prompt,
                    augmented_prompt=augmented_prompt,
                    chat_messages=chat_messages,
                    image_attachments=image_attachments,
                    enforce_zdr=requires_confidential,
                )
                yield {"type": "delta", "text": res["answer"]}

            assert res is not None
            latency_ms = int((time.perf_counter() - start_ts) * 1000)
            cost = estimate_cost_usd(prov["id"], res["used_model"], res["prompt_tokens"], res["completion_tokens"])
            log_api_usage(
                provider_id=prov["id"],
                provider_name=prov["name"],
                model=res["used_model"],
                user_email=user_email,
                status="success",
                prompt_tokens=res["prompt_tokens"],
                completion_tokens=res["completion_tokens"],
                total_tokens=res["total_tokens"],
                estimated_cost_usd=cost,
                fallback_used=is_fallback,
                latency_ms=latency_ms,
            )
            notice = None
            if is_fallback:
                notice = f"{first_provider_name} was unavailable ({first_error_summary}) — automatically completed via {prov['name']} ({res['used_model']})."
            yield {
                "type": "done",
                "result": {
                    "provider": f"{prov['name']} ({res['used_model']})",
                    "provider_id": prov["id"],
                    "model": res["used_model"],
                    "answer": res["answer"],
                    "fallback_used": is_fallback,
                    "fallback_notice": notice,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["total_tokens"],
                    "estimated_cost_usd": cost,
                },
            }
            return
        except Exception as exc:
            err_msg = str(exc)
            if idx == 0:
                first_error_summary = f"HTTP {getattr(exc, 'status_code', 502)}"
            log_api_usage(
                provider_id=prov["id"],
                provider_name=prov["name"],
                model=model,
                user_email=user_email,
                status="error",
                error_message=err_msg[:300],
                fallback_used=is_fallback,
                latency_ms=int((time.perf_counter() - start_ts) * 1000),
            )
            if idx == len(configured_candidates) - 1:
                raise ProviderCallError(
                    f"All configured AI providers failed. Primary ({first_provider_name}): {err_msg}",
                    status_code=getattr(exc, "status_code", 502),
                ) from exc
