from __future__ import annotations

import csv
import io
import math
import re
import sqlite3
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


STOP_WORDS = {
    "hi", "hey", "hello", "ok", "okay", "yes", "no", "thanks", "thank", "you",
    "please", "pls", "the", "and", "for", "with", "from", "that", "this", "what",
    "how", "are", "was", "were", "can", "could", "would", "should", "about", "into",
}
SHORT_ALLOW = {"qa", "qc", "hr", "it", "ai", "3d", "4d", "5d"}


def _tokenize(text: str) -> list[str]:
    return [
        t for t in TOKEN_RE.findall(text.lower())
        if t not in STOP_WORDS and (len(t) >= 3 or t in SHORT_ALLOW)
    ]


def _chunk_text(text: str, chunk_size: int = 1400, overlap: int = 200) -> list[str]:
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
    """High-speed SQLite FTS5 + TF-IDF hybrid RAG engine with incremental file cache & department RBAC."""

    def __init__(self, kb_dir: Path = KNOWLEDGE_BASE_DIR) -> None:
        self.kb_dir = kb_dir
        self.chunks: list[DocumentChunk] = []
        self.idf: dict[str, float] = {}
        self._file_cache: dict[str, tuple[float, int, list[DocumentChunk]]] = {}
        self._fts_conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._fts_conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(doc_id UNINDEXED, department UNINDEXED, filename UNINDEXED, body, tokenize='porter unicode61')"
        )
        self.rebuild_index()

    def rebuild_index(self) -> int:
        self.chunks.clear()
        if not self.kb_dir.exists():
            self.kb_dir.mkdir(parents=True, exist_ok=True)

        seen_keys: set[str] = set()
        for dept_dir in sorted(self.kb_dir.iterdir()):
            if not dept_dir.is_dir():
                continue
            dept = dept_dir.name
            for file_path in sorted(dept_dir.rglob("*")):
                if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                cache_key = str(file_path.resolve())
                seen_keys.add(cache_key)
                st = file_path.stat()
                cached = self._file_cache.get(cache_key)
                if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
                    file_chunks = cached[2]
                else:
                    content = _read_file_text(file_path)
                    file_chunks = []
                    for idx, chunk in enumerate(_chunk_text(content)):
                        toks = Counter(_tokenize(chunk))
                        if toks:
                            file_chunks.append(
                                DocumentChunk(
                                    doc_id=f"{dept}/{file_path.name}#{idx + 1}",
                                    department=dept,
                                    filename=file_path.name,
                                    chunk_index=idx + 1,
                                    text=chunk,
                                    tokens=toks,
                                )
                            )
                    self._file_cache[cache_key] = (st.st_mtime, st.st_size, file_chunks)
                self.chunks.extend(file_chunks)

        # Prune deleted files from cache
        for stale in list(self._file_cache.keys()):
            if stale not in seen_keys:
                self._file_cache.pop(stale, None)

        # Refresh in-memory FTS5 index
        self._fts_conn.execute("DELETE FROM kb_fts")
        self._fts_conn.executemany(
            "INSERT INTO kb_fts (doc_id, department, filename, body) VALUES (?, ?, ?, ?)",
            [(c.doc_id, c.department, c.filename, c.text) for c in self.chunks],
        )
        self._fts_conn.commit()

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

    def search(self, query: str, department_id: str, top_k: int = 5, min_score: float = 0.10) -> list[dict]:
        dept_cfg = DEPARTMENTS.get(department_id)
        if not dept_cfg:
            raise ValueError(f"Unknown department: {department_id}")

        allowed = list(set(dept_cfg.allowed_kb_folders))
        tokens = _tokenize(query)
        results: list[dict] = []
        seen_doc_ids: set[str] = set()

        # Fast FTS5 BM25 pass first
        if tokens and allowed:
            fts_terms = " OR ".join(dict.fromkeys(tokens[:16]))
            placeholders = ",".join("?" for _ in allowed)
            try:
                rows = self._fts_conn.execute(
                    f"""
                    SELECT doc_id, department, filename, body, bm25(kb_fts) AS rank
                    FROM kb_fts
                    WHERE kb_fts MATCH ? AND department IN ({placeholders})
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (fts_terms, *allowed, top_k),
                ).fetchall()
                for doc_id, dept, fname, body, rank in rows:
                    score = round(1.0 / (1.0 + abs(float(rank or 0.0))), 4)
                    results.append(
                        {
                            "doc_id": doc_id,
                            "department": dept,
                            "filename": fname,
                            "score": score,
                            "excerpt": body,
                        }
                    )
                    seen_doc_ids.add(doc_id)
            except sqlite3.OperationalError:
                pass

        if len(results) >= top_k:
            return results[:top_k]

        # TF-IDF fallback for remaining slots
        allowed_set = set(allowed)
        q_counts = Counter(tokens)
        scored: list[tuple[float, DocumentChunk]] = []
        for chunk in self.chunks:
            if chunk.department not in allowed_set or chunk.doc_id in seen_doc_ids:
                continue
            score = self._cosine_score(q_counts, chunk)
            if score >= min_score:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        for score, chunk in scored[: top_k - len(results)]:
            results.append(
                {
                    "doc_id": chunk.doc_id,
                    "department": chunk.department,
                    "filename": chunk.filename,
                    "score": round(score, 4),
                    "excerpt": chunk.text,
                }
            )
        return results
