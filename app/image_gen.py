from __future__ import annotations

import base64
import os
import re
from typing import Any
from urllib.parse import quote

import httpx

_TRIGGER_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?(?:create|generate|make|draw|render)\s+(?:an?\s+)?(?:image|picture|photo|graphic|illustration)\s+(?:of\s+)?",
    re.IGNORECASE,
)


def strip_image_trigger(prompt: str) -> str:
    cleaned = _TRIGGER_PREFIX_RE.sub("", prompt.strip()).strip()
    return cleaned or prompt.strip() or "Modern architectural engineering building in Dubai, photorealistic"


def _extract_svg(text: str) -> str:
    m = re.search(r"<svg[\s\S]*?</svg>", text, re.IGNORECASE)
    return m.group(0).strip() if m else ""


def _build_logo_or_graphic_svg(prompt: str) -> str:
    low = prompt.lower()
    if "logo" in low or "im" in low:
        return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0b192c"/>
      <stop offset="100%" stop-color="#143a5e"/>
    </linearGradient>
    <linearGradient id="gold" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#f59e0b"/>
      <stop offset="100%" stop-color="#d97706"/>
    </linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#bg)"/>
  <polygon points="400,65 555,155 555,335 400,425 245,335 245,155" fill="none" stroke="url(#gold)" stroke-width="6"/>
  <rect x="315" y="165" width="32" height="155" rx="6" fill="#ffffff"/>
  <polygon points="365,320 365,165 398,165 430,242 462,165 495,165 495,320 465,320 465,222 430,295 395,222 395,320" fill="url(#gold)"/>
  <text x="400" y="462" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="600" letter-spacing="4">INTERMASS ENGINEERING &amp; CONTRACTING</text>
</svg>"""
    return ""


async def _generate_gemini_svg(gemini_key: str, chat_model: str, clean_prompt: str) -> str:
    svg_instruction = (
        "You are an expert graphic designer and SVG engineer. "
        "Output ONLY a single, complete, self-contained <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 420\" width=\"1200\" height=\"420\">...</svg> "
        "with crisp geometry, exact text spelling, exact colors, and clean alignment matching the user's request. "
        "Do NOT include markdown fences or explanations—output raw <svg>...</svg> only."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{chat_model}:generateContent"
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            url,
            headers={"x-goog-api-key": gemini_key, "Content-Type": "application/json"},
            json={
                "system_instruction": {"parts": [{"text": svg_instruction}]},
                "contents": [{"role": "user", "parts": [{"text": clean_prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        parts = data["candidates"][0]["content"].get("parts", [])
        raw_text = "".join(p.get("text", "") for p in parts if "text" in p)
        return _extract_svg(raw_text)


async def _generate_openrouter_svg(or_key: str, model: str, clean_prompt: str) -> str:
    svg_instruction = (
        "You are an expert graphic designer and SVG engineer. "
        "Output ONLY a single, complete, self-contained <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 420\" width=\"1200\" height=\"420\">...</svg> "
        "with crisp geometry, exact text spelling, exact colors, and clean alignment matching the user's request. "
        "Do NOT include markdown fences or explanations—output raw <svg>...</svg> only."
    )
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {or_key}",
                "Content-Type": "application/json",
                "X-Title": "Intermass AI",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": svg_instruction},
                    {"role": "user", "content": clean_prompt},
                ],
                "temperature": 0.2,
            },
        )
        resp.raise_for_status()
        raw_text = resp.json()["choices"][0]["message"]["content"]
        return _extract_svg(raw_text)


async def generate_ai_image(prompt: str) -> dict[str, Any]:
    """Generate an AI image via Google Gemini/Imagen (with Gemini SVG fallback), OpenAI DALL-E, local SD, or Pollinations."""
    clean_prompt = strip_image_trigger(prompt)

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        gemini_err = ""
        image_model = os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image").strip() or "gemini-2.5-flash-image"
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{image_model}:generateContent",
                    headers={"x-goog-api-key": gemini_key, "Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": clean_prompt}]}],
                        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                for cand in data.get("candidates", []):
                    for part in cand.get("content", {}).get("parts", []):
                        inline = part.get("inlineData") or part.get("inline_data")
                        if inline and inline.get("data"):
                            mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                            return {
                                "tool": "generate_image",
                                "provider": f"gemini ({image_model})",
                                "prompt": clean_prompt,
                                "image_data_url": f"data:{mime};base64,{inline['data']}",
                            }
        except Exception as exc:
            gemini_err = str(exc)

        try:
            imagen_model = os.getenv("IMAGEN_MODEL", "imagen-3.0-generate-002").strip() or "imagen-3.0-generate-002"
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{imagen_model}:predict",
                    headers={"x-goog-api-key": gemini_key, "Content-Type": "application/json"},
                    json={
                        "instances": [{"prompt": clean_prompt}],
                        "parameters": {"sampleCount": 1},
                    },
                )
                resp.raise_for_status()
                preds = resp.json().get("predictions", [])
                if preds and preds[0].get("bytesBase64Encoded"):
                    mime = preds[0].get("mimeType", "image/png")
                    return {
                        "tool": "generate_image",
                        "provider": f"google ({imagen_model})",
                        "prompt": clean_prompt,
                        "image_data_url": f"data:{mime};base64,{preds[0]['bytesBase64Encoded']}",
                    }
        except Exception as exc:
            gemini_err = gemini_err or str(exc)

        # Free-tier Google AI Studio keys often restrict raster image models; use Gemini Pro/Flash to craft crisp SVG
        chat_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        try:
            svg_code = await _generate_gemini_svg(gemini_key, chat_model, clean_prompt)
            if svg_code:
                return {
                    "tool": "generate_image",
                    "provider": f"gemini-svg ({chat_model})",
                    "prompt": clean_prompt,
                    "svg": svg_code,
                    "note": "Generated crisp Gemini vector graphic (Google AI Studio raster image models require billing).",
                }
        except Exception as exc:
            gemini_err = f"{gemini_err} | SVG fallback: {exc}"

        return {
            "tool": "generate_image",
            "provider": f"gemini-error ({image_model})",
            "prompt": clean_prompt,
            "svg": _build_logo_or_graphic_svg(clean_prompt),
            "error": f"Gemini image generation failed: {gemini_err}",
        }

    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if or_key and any(w in clean_prompt.lower() for w in ("logo", "vector", "svg", "diagram", "chart", "wordmark", "icon")):
        or_model = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free"
        try:
            svg_code = await _generate_openrouter_svg(or_key, or_model, clean_prompt)
            if svg_code:
                return {
                    "tool": "generate_image",
                    "provider": f"openrouter-svg ({or_model})",
                    "prompt": clean_prompt,
                    "svg": svg_code,
                }
        except Exception:
            pass

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/images/generations",
                    headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                    json={"model": "dall-e-3", "prompt": clean_prompt, "size": "1024x1024", "response_format": "b64_json"},
                )
                resp.raise_for_status()
                b64 = resp.json()["data"][0]["b64_json"]
                return {
                    "tool": "generate_image",
                    "provider": "dall-e-3",
                    "prompt": clean_prompt,
                    "image_data_url": f"data:image/png;base64,{b64}",
                }
        except Exception:
            pass

    sd_url = os.getenv("SD_API_URL", "").strip().rstrip("/")
    if sd_url:
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(
                    f"{sd_url}/sdapi/v1/txt2img",
                    json={"prompt": clean_prompt, "steps": 24, "width": 768, "height": 512},
                )
                resp.raise_for_status()
                b64 = resp.json()["images"][0]
                return {
                    "tool": "generate_image",
                    "provider": "local-stable-diffusion",
                    "prompt": clean_prompt,
                    "image_data_url": f"data:image/png;base64,{b64}",
                }
        except Exception:
            pass

    encoded = quote(clean_prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=640&nologo=true"
    try:
        async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "IntermassAI/1.0"})
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
            b64 = base64.b64encode(resp.content).decode("ascii")
            return {
                "tool": "generate_image",
                "provider": "pollinations-free",
                "prompt": clean_prompt,
                "image_data_url": f"data:{ctype};base64,{b64}",
            }
    except Exception as exc:
        logo_svg = _build_logo_or_graphic_svg(clean_prompt)
        return {
            "tool": "generate_image",
            "provider": "svg-studio",
            "prompt": clean_prompt,
            "svg": logo_svg,
            "error": f"Cloud image generator unavailable ({exc}); rendered vector design instead.",
        }
