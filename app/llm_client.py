from __future__ import annotations

import os
from typing import Any

import httpx

from app.config import get_llm_provider


async def generate_answer(
    system_prompt: str,
    user_query: str,
    rag_chunks: list[dict[str, Any]],
    tool_result: dict[str, Any] | None = None,
    web_results: list[dict[str, str]] | None = None,
    history: list[dict[str, str]] | None = None,
    attachments: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    provider = get_llm_provider()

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
    citation_rule = (
        "When answering from uploaded documents or internal files, clearly cite the document name and exact page, sheet, or slide (e.g., 'Budget.xlsx — Sheet: Summary' or 'Report.pdf — Page 3')."
        if (attachments or rag_chunks)
        else "Answer clearly, concisely, and helpfully."
    )
    augmented_prompt = f"{context_section}User Request:\n{user_query}\n\n{citation_rule}"

    chat_messages: list[dict[str, Any]] = []
    for msg in (history or [])[-10:]:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("text", "")).strip()
        if text:
            chat_messages.append({"role": role, "content": text})

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        gemini_contents: list[dict[str, Any]] = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in chat_messages
        ]
        user_parts: list[dict[str, Any]] = [{"text": augmented_prompt}]
        for img in image_attachments[:5]:
            user_parts.append({"inlineData": {"mimeType": img["mime_type"], "data": img["b64"]}})
        gemini_contents.append({"role": "user", "parts": user_parts})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        async with httpx.AsyncClient(timeout=90.0) as client:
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
                raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {str(data)[:300]}")
            parts = candidates[0].get("content", {}).get("parts", [])
            answer_text = "".join(p.get("text", "") for p in parts if "text" in p).strip()
            return {"provider": f"gemini ({model})", "answer": answer_text or "(Empty response from Gemini)"}

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        model = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free"
        if image_attachments:
            user_content: Any = [{"type": "text", "text": augmented_prompt}]
            for img in image_attachments[:4]:
                user_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:{img['mime_type']};base64,{img['b64']}"}}
                )
        else:
            user_content = augmented_prompt

        messages_payload = [{"role": "system", "content": system_prompt}, *chat_messages, {"role": "user", "content": user_content}]
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://intermass-ai.onrender.com",
                    "X-Title": "Intermass AI",
                },
                json={"model": model, "messages": messages_payload, "temperature": 0.3},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenRouter API error ({resp.status_code}): {resp.text[:300]}")
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"OpenRouter returned no choices: {str(data)[:300]}")
            answer_text = (choices[0].get("message", {}).get("content") or "").strip()
            used_model = data.get("model") or model
            return {"provider": f"openrouter ({used_model})", "answer": answer_text or "(Empty response from OpenRouter)"}

    if provider == "claude":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        model = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
        if image_attachments:
            user_blocks: list[dict[str, Any]] = [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": img["mime_type"], "data": img["b64"]},
                }
                for img in image_attachments[:4]
            ]
            user_blocks.append({"type": "text", "text": augmented_prompt})
            claude_messages = [*chat_messages, {"role": "user", "content": user_blocks}]
        else:
            claude_messages = [*chat_messages, {"role": "user", "content": augmented_prompt}]

        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={"model": model, "max_tokens": 2048, "system": system_prompt, "messages": claude_messages},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Claude API error ({resp.status_code}): {resp.text[:300]}")
            data = resp.json()
            return {"provider": f"claude ({model})", "answer": data["content"][0]["text"]}

    if provider == "azure":
        api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
        if not api_key or not endpoint:
            raise RuntimeError("AZURE_OPENAI_API_KEY or AZURE_OPENAI_ENDPOINT is not set.")
        url = f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
        if image_attachments:
            user_content = [{"type": "text", "text": augmented_prompt}] + [
                {"type": "image_url", "image_url": {"url": f"data:{img['mime_type']};base64,{img['b64']}"}}
                for img in image_attachments[:4]
            ]
        else:
            user_content = augmented_prompt
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                url,
                headers={"api-key": api_key, "content-type": "application/json"},
                json={
                    "messages": [{"role": "system", "content": system_prompt}, *chat_messages, {"role": "user", "content": user_content}],
                    "temperature": 0.25,
                },
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Azure OpenAI error ({resp.status_code}): {resp.text[:300]}")
            data = resp.json()
            return {"provider": f"azure-uae-north ({deployment})", "answer": data["choices"][0]["message"]["content"]}

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        user_msg: dict[str, Any] = {"role": "user", "content": augmented_prompt}
        if image_attachments:
            user_msg["images"] = [img["b64"] for img in image_attachments[:3]]
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{base_url}/api/chat",
                json={"model": model, "stream": False, "messages": [{"role": "system", "content": system_prompt}, *chat_messages, user_msg]},
            )
            resp.raise_for_status()
            data = resp.json()
            return {"provider": f"ollama ({model})", "answer": data["message"]["content"]}

    # Offline / Demo Mode summary (also demonstrates uploaded document reading cleanly)
    lines = ["**Intermass AI (Demo Mode)**"]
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
    return {"provider": "demo (offline)", "answer": "\n".join(lines)}
