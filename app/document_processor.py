from __future__ import annotations

import base64
import csv
import html
import io
import json
import mimetypes
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from pypdf import PdfReader

MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB per file
MAX_EXTRACTED_CHARS = 60_000

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
OFFICE_EXTENSIONS = {".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx"}
TEXT_EXTENSIONS = {".txt", ".csv", ".json", ".xml", ".md", ".html", ".htm", ".rtf", ".log", ".yaml", ".yml"}
PDF_EXTENSIONS = {".pdf"}

ALLOWED_UPLOAD_EXTENSIONS = IMAGE_EXTENSIONS | OFFICE_EXTENSIONS | TEXT_EXTENSIONS | PDF_EXTENSIONS
BLOCKED_EXTENSIONS = {".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".msi", ".vbs", ".js", ".jar", ".scr", ".com"}


def _safe_filename(name: str) -> str:
    base = Path(name or "document").name
    cleaned = re.sub(r"[^a-zA-Z0-9._\-\s()]+", "_", base).strip()
    return cleaned or "document"


def _strip_html(raw_html: str) -> str:
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"</(p|div|li|h[1-6]|tr|br)[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return "\n".join(re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines() if ln.strip())


def _extract_pdf(raw: bytes) -> tuple[str, str]:
    try:
        reader = PdfReader(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError("Could not read this PDF file. It may be corrupted or password-protected.") from exc
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(f"[Page {idx}]\n{txt}")
    total_pages = len(reader.pages)
    if not pages:
        return (
            f"[PDF contains {total_pages} page(s) with no selectable text—likely a scanned image PDF.]",
            f"PDF • {total_pages} page(s) (scanned/no text layer)",
        )
    return "\n\n".join(pages), f"PDF • {total_pages} page(s)"


def _extract_docx(raw: bytes) -> tuple[str, str]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            xml_bytes = zf.read("word/document.xml")
    except Exception as exc:
        raise ValueError("Could not read this Word (.docx) file. Please verify the file is not corrupted.") from exc

    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    blocks: list[str] = []

    body = root.find("w:body", ns)
    if body is not None:
        for child in body:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                texts = [t.text for t in child.findall(".//w:t", ns) if t.text]
                line = "".join(texts).strip()
                if line:
                    blocks.append(line)
            elif tag == "tbl":
                rows_out: list[str] = []
                for tr in child.findall(".//w:tr", ns):
                    cells: list[str] = []
                    for tc in tr.findall(".//w:tc", ns):
                        ctext = "".join(t.text for t in tc.findall(".//w:t", ns) if t.text).strip()
                        cells.append(ctext)
                    if any(cells):
                        rows_out.append(" | ".join(cells))
                if rows_out:
                    blocks.append("[Table]\n" + "\n".join(rows_out))

    text = "\n\n".join(blocks).strip()
    return text or "[Empty Word document]", f"Word Document • {len(blocks)} section(s)"


def _extract_xlsx(raw: bytes) -> tuple[str, str]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root.iter():
                    if si.tag.endswith("}si") or si.tag == "si":
                        shared_strings.append("".join(el.text or "" for el in si.iter() if el.tag.endswith("}t")))

            sheet_names: list[str] = []
            if "xl/workbook.xml" in zf.namelist():
                wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
                for sh in wb_root.iter():
                    if sh.tag.endswith("}sheet") and sh.attrib.get("name"):
                        sheet_names.append(sh.attrib["name"])

            sheet_files = sorted(
                [n for n in zf.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)],
                key=lambda s: int(re.search(r"sheet(\d+)\.xml$", s).group(1)),  # type: ignore[union-attr]
            )
            sections: list[str] = []
            total_rows = 0
            for idx, sfile in enumerate(sheet_files):
                sname = sheet_names[idx] if idx < len(sheet_names) else f"Sheet {idx + 1}"
                sroot = ET.fromstring(zf.read(sfile))
                row_lines: list[str] = []
                for row in sroot.iter():
                    if not row.tag.endswith("}row"):
                        continue
                    vals: list[str] = []
                    for cell in row:
                        if not cell.tag.endswith("}c"):
                            continue
                        ctype = cell.attrib.get("t", "")
                        v_el = next((c for c in cell if c.tag.endswith("}v")), None)
                        is_el = next((c for c in cell if c.tag.endswith("}is")), None)
                        val = ""
                        if ctype == "s" and v_el is not None and v_el.text and v_el.text.isdigit():
                            pos = int(v_el.text)
                            val = shared_strings[pos] if pos < len(shared_strings) else ""
                        elif ctype == "inlineStr" and is_el is not None:
                            val = "".join(el.text or "" for el in is_el.iter() if el.tag.endswith("}t"))
                        elif v_el is not None and v_el.text is not None:
                            val = v_el.text
                        vals.append(val.strip())
                    if any(vals):
                        row_lines.append(" | ".join(vals))
                total_rows += len(row_lines)
                if row_lines:
                    sections.append(f"[Sheet: {sname}]\n" + "\n".join(row_lines[:400]))
    except Exception as exc:
        raise ValueError("Could not read this Excel (.xlsx) workbook. Please verify the file is valid.") from exc

    return ("\n\n".join(sections) or "[Empty Excel workbook]"), f"Excel • {len(sheet_files)} sheet(s), {total_rows} row(s)"


def _extract_pptx(raw: bytes) -> tuple[str, str]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            slide_files = sorted(
                [n for n in zf.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)],
                key=lambda s: int(re.search(r"slide(\d+)\.xml$", s).group(1)),  # type: ignore[union-attr]
            )
            slides_out: list[str] = []
            for idx, sfile in enumerate(slide_files, start=1):
                root = ET.fromstring(zf.read(sfile))
                texts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text and el.text.strip()]
                if texts:
                    slides_out.append(f"[Slide {idx}]\n" + "\n".join(texts))
    except Exception as exc:
        raise ValueError("Could not read this PowerPoint (.pptx) file. Please verify the file is valid.") from exc

    return ("\n\n".join(slides_out) or "[Empty presentation]"), f"PowerPoint • {len(slide_files)} slide(s)"


def _extract_legacy_binary_office(raw: bytes, label: str) -> tuple[str, str]:
    # Extract readable UTF-16LE and ASCII runs from legacy .doc/.xls/.ppt OLE files
    utf16_runs = re.findall(rb"(?:[\x20-\x7e]\x00){6,}", raw)
    ascii_runs = re.findall(rb"[\x20-\x7e]{8,}", raw)
    pieces: list[str] = []
    for run in utf16_runs[:250]:
        try:
            s = run.decode("utf-16le", errors="ignore").strip()
            if len(s) >= 6:
                pieces.append(s)
        except Exception:
            pass
    if len(pieces) < 5:
        for run in ascii_runs[:250]:
            s = run.decode("ascii", errors="ignore").strip()
            if len(s) >= 8 and not s.startswith(("Root Entry", "Microsoft")):
                pieces.append(s)
    text = "\n".join(dict.fromkeys(pieces))
    if not text:
        text = f"[Legacy {label} binary file detected. For best accuracy, re-save as modern .docx/.xlsx/.pptx.]"
    return text, f"Legacy {label} document"


def _extract_text_file(raw: bytes, ext: str) -> tuple[str, str]:
    text = raw.decode("utf-8", errors="replace")
    if ext == ".csv":
        rows = list(csv.reader(io.StringIO(text)))
        formatted = "\n".join(" | ".join(c.strip() for c in r) for r in rows[:500] if any(c.strip() for c in r))
        return formatted or text, f"CSV • {len(rows)} row(s)"
    if ext == ".json":
        try:
            parsed = json.loads(text)
            pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
            return pretty, "JSON data"
        except Exception:
            return text, "JSON text"
    if ext in {".html", ".htm"}:
        return _strip_html(text), "HTML document"
    if ext == ".rtf":
        cleaned = re.sub(r"\\[a-z]+\d* ?|[{}]", " ", text)
        return re.sub(r"\s+", " ", cleaned).strip(), "RTF document"
    return text, f"{ext.lstrip('.').upper()} file"


def _validate_image_bytes(raw: bytes, ext: str) -> None:
    if len(raw) < 12:
        raise ValueError("Uploaded image appears empty or corrupted.")
    sig = raw[:12]
    valid = (
        sig.startswith(b"\xff\xd8\xff")  # JPEG
        or sig.startswith(b"\x89PNG\r\n\x1a\n")  # PNG
        or sig.startswith((b"GIF87a", b"GIF89a"))  # GIF
        or (sig[:4] == b"RIFF" and sig[8:12] == b"WEBP")  # WEBP
        or sig.startswith(b"BM")  # BMP
        or sig.startswith((b"II*\x00", b"MM\x00*"))  # TIFF
    )
    if not valid:
        raise ValueError(f"File does not appear to be a valid {ext.lstrip('.').upper()} image.")


def process_uploaded_file(filename: str, raw: bytes, content_type: str | None = None) -> dict[str, Any]:
    safe_name = _safe_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext in BLOCKED_EXTENSIONS:
        raise ValueError(f"Executable or script files ('{ext}') are blocked for security.")
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Supported formats: PDF, Word, Excel, PowerPoint, Images (JPG/PNG/WEBP/GIF/BMP/TIFF), and TXT/CSV/JSON/XML/MD/HTML."
        )
    if not raw:
        raise ValueError(f"'{safe_name}' is empty (0 bytes).")
    if len(raw) > MAX_FILE_SIZE_BYTES:
        mb = round(len(raw) / (1024 * 1024), 1)
        raise ValueError(f"'{safe_name}' is {mb} MB, which exceeds the 20 MB per-file upload limit.")

    guessed_mime = content_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream"

    if ext in IMAGE_EXTENSIONS:
        _validate_image_bytes(raw, ext)
        if ext in {".jpg", ".jpeg"}:
            mime = "image/jpeg"
        elif ext == ".png":
            mime = "image/png"
        elif ext == ".webp":
            mime = "image/webp"
        elif ext == ".gif":
            mime = "image/gif"
        elif ext == ".bmp":
            mime = "image/bmp"
        else:
            mime = "image/tiff"
        b64 = base64.b64encode(raw).decode("ascii")
        kb = max(1, round(len(raw) / 1024))
        return {
            "filename": safe_name,
            "ext": ext,
            "mime_type": mime,
            "file_size": len(raw),
            "file_kind": "image",
            "extracted_text": f"[Attached Image: {safe_name} ({mime}, {kb} KB)]",
            "image_b64": b64,
            "summary_meta": f"Image • {ext.lstrip('.').upper()} • {kb} KB",
        }

    if ext == ".pdf":
        text, meta = _extract_pdf(raw)
        kind = "pdf"
    elif ext == ".docx":
        text, meta = _extract_docx(raw)
        kind = "word"
    elif ext == ".doc":
        text, meta = _extract_legacy_binary_office(raw, "Word (.doc)")
        kind = "word"
    elif ext == ".xlsx":
        text, meta = _extract_xlsx(raw)
        kind = "excel"
    elif ext == ".xls":
        text, meta = _extract_legacy_binary_office(raw, "Excel (.xls)")
        kind = "excel"
    elif ext == ".pptx":
        text, meta = _extract_pptx(raw)
        kind = "powerpoint"
    elif ext == ".ppt":
        text, meta = _extract_legacy_binary_office(raw, "PowerPoint (.ppt)")
        kind = "powerpoint"
    else:
        text, meta = _extract_text_file(raw, ext)
        kind = "text"

    truncated = False
    if len(text) > MAX_EXTRACTED_CHARS:
        text = text[:MAX_EXTRACTED_CHARS] + "\n\n[Document truncated at 60,000 characters for optimal AI context.]"
        truncated = True

    return {
        "filename": safe_name,
        "ext": ext,
        "mime_type": guessed_mime,
        "file_size": len(raw),
        "file_kind": kind,
        "extracted_text": text,
        "image_b64": None,
        "summary_meta": f"{meta}{' (excerpted)' if truncated else ''}",
    }
