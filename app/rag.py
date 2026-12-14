from __future__ import annotations

import csv
import io
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from app.config import DEPARTMENTS, KNOWLEDGE_BASE_DIR

TOKEN_RE = re.compile(r"[a-z0-9_]+")
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx", ".xlsx", ".csv"}


@dataclass
class DocumentChunk:
    doc_id: str
    department: str
    filename: str
    chunk_index: int
    text: str
    tokens: Counter[str]


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _chunk_text(text: str, chunk_size: int = 750, overlap: int = 120) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            newline_pos = cleaned.rfind("\n", start, end)
            if newline_pos > start + chunk_size // 2:
                end = newline_pos
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def _read_docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p"):
            texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
            if texts:
                paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def _read_xlsx_text(path: Path) -> str:
    lines: list[str] = []
    with zipfile.ZipFile(path) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si"):
                    parts = [t.text for t in si.iter() if t.tag.endswith("}t") and t.text]
                    shared_strings.append("".join(parts))

        sheet_names = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        for sname in sheet_names:
            lines.append(f"--- {Path(sname).stem} ---")
            s_root = ET.fromstring(zf.read(sname))
            for row in s_root.iter():
                if row.tag.endswith("}row"):
                    row_vals: list[str] = []
                    for cell in row:
                        if not cell.tag.endswith("}c"):
                            continue
                        ctype = cell.attrib.get("t", "")
                        val_el = next((c for c in cell if c.tag.endswith("}v")), None)
                        if val_el is not None and val_el.text is not None:
                            raw = val_el.text
                            if ctype == "s" and raw.isdigit() and int(raw) < len(shared_strings):
                                row_vals.append(shared_strings[int(raw)])
                            else:
                                row_vals.append(raw)
                    if row_vals:
                        lines.append(" | ".join(row_vals))
    return "\n".join(lines)


def _read_csv_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.reader(io.StringIO(raw))
    return "\n".join(" | ".join(cell.strip() for cell in row) for row in reader if any(row))


def _read_file_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        return _read_docx_text(path)
    if suffix == ".xlsx":
        return _read_xlsx_text(path)
    if suffix == ".csv":
        return _read_csv_text(path)
    return ""


class LocalRAGEngine:
    """Zero-external-dependency TF-IDF RAG engine with strict department RBAC."""

    def __init__(self, kb_dir: Path = KNOWLEDGE_BASE_DIR) -> None:
        self.kb_dir = kb_dir
        self.chunks: list[DocumentChunk] = []
        self.idf: dict[str, float] = {}
        self.rebuild_index()

    def rebuild_index(self) -> int:
        self.chunks.clear()
        if not self.kb_dir.exists():
            self.kb_dir.mkdir(parents=True, exist_ok=True)

        for dept_dir in sorted(self.kb_dir.iterdir()):
            if not dept_dir.is_dir():
                continue
            dept = dept_dir.name
            for file_path in sorted(dept_dir.rglob("*")):
                if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                content = _read_file_text(file_path)
                for idx, chunk in enumerate(_chunk_text(content)):
                    toks = Counter(_tokenize(chunk))
                    if toks:
                        self.chunks.append(
                            DocumentChunk(
                                doc_id=f"{dept}/{file_path.name}#{idx + 1}",
                                department=dept,
                                filename=file_path.name,
                                chunk_index=idx + 1,
                                text=chunk,
                                tokens=toks,
                            )
                        )

        doc_freq: Counter[str] = Counter()
        for chunk in self.chunks:
            doc_freq.update(chunk.tokens.keys())

        total_docs = max(len(self.chunks), 1)
        self.idf = {
            term: math.log((1 + total_docs) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        return len(self.chunks)

    def _cosine_score(self, query_counts: Counter[str], chunk: DocumentChunk) -> float:
        dot = 0.0
        q_norm = 0.0
        c_norm = 0.0
        for term, q_tf in query_counts.items():
            w_q = q_tf * self.idf.get(term, 1.0)
            q_norm += w_q * w_q
            if term in chunk.tokens:
                w_c = chunk.tokens[term] * self.idf.get(term, 1.0)
                dot += w_q * w_c
        for term, c_tf in chunk.tokens.items():
            w_c = c_tf * self.idf.get(term, 1.0)
            c_norm += w_c * w_c
        if q_norm == 0.0 or c_norm == 0.0:
            return 0.0
        return dot / (math.sqrt(q_norm) * math.sqrt(c_norm))

    def search(self, query: str, department_id: str, top_k: int = 4, min_score: float = 0.12) -> list[dict]:
        dept_cfg = DEPARTMENTS.get(department_id)
        if not dept_cfg:
            raise ValueError(f"Unknown department: {department_id}")

        allowed: Iterable[str] = set(dept_cfg.allowed_kb_folders)
        q_counts = Counter(_tokenize(query))
        scored: list[tuple[float, DocumentChunk]] = []

        for chunk in self.chunks:
            if chunk.department not in allowed:
                continue
            score = self._cosine_score(q_counts, chunk)
            if score >= min_score:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "doc_id": chunk.doc_id,
                "department": chunk.department,
                "filename": chunk.filename,
                "score": round(score, 4),
                "excerpt": chunk.text,
            }
            for score, chunk in scored[:top_k]
        ]
