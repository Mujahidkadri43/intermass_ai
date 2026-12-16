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

from pypdf import PdfReader

from app.config import DEPARTMENTS, KNOWLEDGE_BASE_DIR

TOKEN_RE = re.compile(r"[a-z0-9_]+")
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx", ".xlsx", ".csv"}

STOP_WORDS = {
    "hi", "hey", "hello", "ok", "okay", "yes", "no", "thanks", "thank", "you",
    "please", "pls", "the", "and", "for", "with", "from", "that", "this", "what",
    "how", "are", "was", "were", "can", "could", "would", "should", "about", "into",
    "tell", "give", "show", "find", "more", "info", "information", "details", "know",
    "your", "our", "their", "have", "has", "had", "does", "did", "who", "where", "when",
    "why", "which", "any", "all", "some", "there", "here", "been", "being", "will",
}
SHORT_ALLOW = {"qa", "qc", "hr", "it", "ai", "3d", "4d", "5d", "qs", "mp"}


@dataclass
class DocumentChunk:
    doc_id: str
    department: str
    filename: str
    chunk_index: int
    text: str
    tokens: Counter[str]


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
    n = len(cleaned)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer breaking on newline, then space, so we never split mid-word
            nl = cleaned.rfind("\n", start + chunk_size // 2, end)
            if nl > start:
                end = nl
            else:
                sp = cleaned.rfind(" ", start + chunk_size // 2, end)
                if sp > start:
                    end = sp
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        # Snap overlap start forward to a clean word/line boundary
        if next_start < n and cleaned[next_start - 1] not in (" ", "\n"):
            sp = cleaned.find(" ", next_start, end)
            if sp != -1:
                next_start = sp + 1
        start = next_start
    return chunks


def _read_docx_text(path: Path) -> str:
    """Extract paragraphs AND tables cleanly (row-by-row with ' | ' separators) in document order."""
    with zipfile.ZipFile(path) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = None
    for el in root:
        if el.tag.endswith("}body"):
            body = el
            break
    if body is None:
        return ""

    lines: list[str] = []
    for child in body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            txt = "".join(t.text for t in child.iter() if t.tag.endswith("}t") and t.text).strip()
            if txt:
                lines.append(txt)
        elif tag == "tbl":
            for tr in child:
                if tr.tag.split("}")[-1] != "tr":
                    continue
                row_cells: list[str] = []
                for tc in tr:
                    if tc.tag.split("}")[-1] != "tc":
                        continue
                    cell_txt = " ".join(
                        "".join(t.text for t in p.iter() if t.tag.endswith("}t") and t.text).strip()
                        for p in tc
                        if p.tag.split("}")[-1] == "p"
                    ).strip()
                    if cell_txt:
                        row_cells.append(cell_txt)
                if row_cells:
                    lines.append(" | ".join(row_cells))
    return "\n".join(lines)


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
                        v_el = next((c for c in cell if c.tag.endswith("}v")), None)
                        if v_el is None or v_el.text is None:
                            continue
                        raw = v_el.text.strip()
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
    """High-accuracy SQLite FTS5 + keyword-coverage + TF-IDF hybrid RAG engine with department RBAC."""

    def __init__(self, kb_dir: Path = KNOWLEDGE_BASE_DIR) -> None:
        self.kb_dir = kb_dir
        self.chunks: list[DocumentChunk] = []
        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self.idf: dict[str, float] = {}
        self._file_cache: dict[str, tuple[float, int, list[DocumentChunk]]] = {}
        self._fts_conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._fts_conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(doc_id UNINDEXED, department UNINDEXED, filename UNINDEXED, body, tokenize='porter unicode61')"
        )
        self.rebuild_index()

    def rebuild_index(self) -> int:
        self.chunks.clear()
        self._chunks_by_id.clear()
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

        for stale in list(self._file_cache.keys()):
            if stale not in seen_keys:
                self._file_cache.pop(stale, None)

        for c in self.chunks:
            self._chunks_by_id[c.doc_id] = c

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

    def search(self, query: str, department_id: str, top_k: int = 6, min_score: float = 0.12) -> list[dict]:
        dept_cfg = DEPARTMENTS.get(department_id)
        if not dept_cfg:
            raise ValueError(f"Unknown department: {department_id}")

        allowed = list(set(dept_cfg.allowed_kb_folders))
        tokens = list(dict.fromkeys(_tokenize(query)))
        if not tokens or not allowed:
            return []

        q_counts = Counter(tokens)
        candidate_ids: set[str] = set()
        fts_bm25: dict[str, float] = {}
        placeholders = ",".join("?" for _ in allowed)

        # 1) High-precision AND query first (chunks containing ALL query keywords)
        if len(tokens) >= 2:
            and_q = " AND ".join(tokens[:10])
            try:
                rows = self._fts_conn.execute(
                    f"SELECT doc_id, bm25(kb_fts) AS rank FROM kb_fts WHERE kb_fts MATCH ? AND department IN ({placeholders}) ORDER BY rank ASC LIMIT ?",
                    (and_q, *allowed, top_k * 2),
                ).fetchall()
                for doc_id, rank in rows:
                    candidate_ids.add(doc_id)
                    fts_bm25[doc_id] = max(fts_bm25.get(doc_id, 0.0), abs(float(rank or 0.0)) + 2.0)
            except sqlite3.OperationalError:
                pass

        # 2) Recall OR query
        or_q = " OR ".join(tokens[:16])
        try:
            rows = self._fts_conn.execute(
                f"SELECT doc_id, bm25(kb_fts) AS rank FROM kb_fts WHERE kb_fts MATCH ? AND department IN ({placeholders}) ORDER BY rank ASC LIMIT ?",
                (or_q, *allowed, top_k * 4),
            ).fetchall()
            for doc_id, rank in rows:
                candidate_ids.add(doc_id)
                fts_bm25[doc_id] = max(fts_bm25.get(doc_id, 0.0), abs(float(rank or 0.0)))
        except sqlite3.OperationalError:
            pass

        # 3) Score every candidate by exact keyword coverage + TF-IDF cosine + FTS5 BM25
        scored: list[tuple[float, DocumentChunk]] = []
        allowed_set = set(allowed)
        pool = [self._chunks_by_id[cid] for cid in candidate_ids if cid in self._chunks_by_id]
        if not pool:
            pool = [c for c in self.chunks if c.department in allowed_set]

        for chunk in pool:
            text_low = chunk.text.lower()
            matched_terms = sum(1 for t in tokens if (t in chunk.tokens or t in text_low))
            if matched_terms == 0:
                continue
            coverage = matched_terms / len(tokens)
            cos = self._cosine_score(q_counts, chunk)
            bm25_boost = min(fts_bm25.get(chunk.doc_id, 0.0) / 10.0, 0.5)
            # Penalize Table-of-Contents-only chunks so real content wins
            toc_penalty = 0.25 if ("table of contents" in text_low and chunk.chunk_index <= 2) else 0.0
            final_score = (coverage * 0.55) + (cos * 0.35) + (bm25_boost * 0.20) - toc_penalty
            if final_score >= min_score:
                scored.append((final_score, chunk))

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
