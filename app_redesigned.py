"""Meridian: a retrieval-augmented question answering workspace (Streamlit + Groq), single-file edition.

Run:   pip install streamlit groq scikit-learn numpy pandas pypdf python-docx
       streamlit run app.py
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable
from typing import Iterator
import csv
import html
import importlib.util
import io
import json
import math
import os
import re
import time
import uuid

import numpy as np
import pandas as pd
import streamlit as st


CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');

:root {
  --paper: #F2F4F6;
  --surface: #FFFFFF;
  --ink: #16202A;
  --muted: #5B6875;
  --rule: #D5DBE1;
  --navy: #0F2237;
  --steel: #1D4E89;
  --brass: #B07D1E;
  --brass-soft: #F3E2B3;
  --ok: #2E7D5B;
}

.stApp { font-family: 'IBM Plex Sans', system-ui, sans-serif; color: var(--ink); }
.block-container { padding-top: 1.4rem; padding-bottom: 6rem; max-width: 1480px; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* ---- application header ---- */
.mer-header { display: flex; align-items: flex-end; justify-content: space-between; gap: 1.5rem;
  padding-bottom: 0.9rem; border-bottom: 1px solid var(--rule); margin-bottom: 0.9rem; flex-wrap: wrap; }
.mer-title { font-size: 1.65rem; font-weight: 600; letter-spacing: -0.01em; line-height: 1.1; }
.mer-sub { color: var(--muted); font-size: 0.92rem; margin-top: 0.3rem; }
.mer-chips { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.chip { display: inline-flex; align-items: center; gap: 0.45rem; background: var(--surface); border: 1px solid var(--rule);
  border-radius: 999px; padding: 0.28rem 0.75rem; font-size: 0.82rem; color: var(--ink); white-space: nowrap; }
.chip i { width: 0.5rem; height: 0.5rem; border-radius: 50%; background: #9AA6B2; display: inline-block; }
.chip.ok i { background: var(--ok); }
.chip b { font-weight: 600; }

/* ---- sidebar ---- */
.side-brand { font-size: 1.15rem; font-weight: 600; letter-spacing: -0.005em; margin-bottom: 0.1rem; }
.side-note { font-size: 0.82rem; opacity: 0.72; margin-bottom: 0.6rem; }
.side-h { font-size: 0.86rem; font-weight: 600; margin: 1.1rem 0 0.35rem 0; padding-bottom: 0.3rem;
  border-bottom: 1px solid rgba(255,255,255,0.14); }

/* ---- conversation ---- */
[data-testid="stChatMessage"] { background: transparent; padding: 0.55rem 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stMarkdownContainer"] li {
  font-family: 'Source Serif 4', Georgia, serif; font-size: 1.06rem; line-height: 1.68; max-width: 74ch; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p {
  font-weight: 500; }

/* ---- evidence panel ---- */
.ev-panel-title { font-size: 1rem; font-weight: 600; margin-bottom: 0.1rem; }
.ev-panel-sub { font-size: 0.83rem; color: var(--muted); margin-bottom: 0.7rem; }
.ev { background: var(--surface); border: 1px solid var(--rule); border-left: 3px solid var(--rule); border-radius: 4px;
  padding: 0.7rem 0.85rem 0.6rem; margin-bottom: 0.7rem; }
.ev.cited { border-left-color: var(--brass); }
.ev-head { display: flex; align-items: center; gap: 0.55rem; }
.ev-n { background: var(--navy); color: #fff; font-size: 0.74rem; font-weight: 600; min-width: 1.35rem; height: 1.35rem;
  display: inline-flex; align-items: center; justify-content: center; border-radius: 3px; }
.ev-src { font-weight: 600; font-size: 0.9rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
.ev-tag { font-size: 0.74rem; color: var(--brass); font-weight: 600; border: 1px solid var(--brass); border-radius: 3px; padding: 0 0.35rem; }
.ev-section { font-size: 0.8rem; color: var(--muted); margin: 0.3rem 0 0 1.9rem; }
.ev-bar { height: 3px; background: #E3E8EC; margin: 0.55rem 0 0.55rem 0; border-radius: 2px; overflow: hidden; }
.ev-bar span { display: block; height: 100%; background: var(--steel); }
.ev-text { font-size: 0.88rem; line-height: 1.55; max-height: 11.5rem; overflow-y: auto; color: #26323E; }
.ev-text mark { background: var(--brass-soft); color: inherit; padding: 0 2px; border-radius: 2px; }
.ev-foot { display: flex; gap: 1rem; flex-wrap: wrap; margin-top: 0.5rem; font-size: 0.78rem; color: var(--muted); }
.ev-foot b { color: var(--ink); font-weight: 600; }
.ev-empty { border: 1px dashed var(--rule); border-radius: 4px; padding: 1.1rem 1rem; color: var(--muted); font-size: 0.9rem; line-height: 1.55; }

/* ---- onboarding ---- */
.step { display: flex; gap: 0.8rem; align-items: flex-start; padding: 0.55rem 0; border-bottom: 1px solid var(--rule); }
.step:last-child { border-bottom: none; }
.step-state { font-size: 0.78rem; font-weight: 600; min-width: 4.6rem; padding-top: 0.12rem; color: var(--muted); }
.step.done .step-state { color: var(--ok); }
.step-title { font-weight: 600; font-size: 0.95rem; }
.step-text { color: var(--muted); font-size: 0.87rem; }

/* ---- general controls ---- */
[data-testid="stMetricValue"] { font-weight: 600; }
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--rule); border-radius: 4px; padding: 0.7rem 0.9rem; }
.stButton > button { border-radius: 4px; font-weight: 500; }
:focus-visible { outline: 2px solid var(--steel) !important; outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

"""

THEME_TOML = """
[theme]
base = "light"
primaryColor = "#1D4E89"
backgroundColor = "#F2F4F6"
secondaryBackgroundColor = "#E7EBEF"
textColor = "#16202A"
font = "sans serif"

[theme.sidebar]
backgroundColor = "#0F2237"
secondaryBackgroundColor = "#183350"
textColor = "#E6ECF2"
primaryColor = "#D9A441"

[client]
toolbarMode = "minimal"

[server]
maxUploadSize = 50

[browser]
gatherUsageStats = false
"""



# ==========================================================================
# rag/text.py
# ==========================================================================
STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being below between
    both but by can could did do does doing down during each few for from further had has have having he her here
    hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other
    our out over own same she should so some such than that the their them then there these they this those through
    to too under until up very was we were what when where which while who whom why will with would you your""".split()
)

_WORD = re.compile(r"[A-Za-z0-9]+(?:'[a-z]+)?")


def stem(word: str) -> str:
    """Light suffix stripper: consistent across index and query, not linguistically exact."""
    w = word.lower()
    if len(w) <= 3:
        return w
    for suffix in ("ingly", "edly", "ing", "ed", "ies", "es", "ly", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            if suffix == "s" and w.endswith("ss"):
                continue
            w = w[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords, stem."""
    out = []
    for raw in _WORD.findall(text):
        t = raw.lower().split("'")[0]
        if t and t not in STOPWORDS:
            out.append(stem(t))
    return out


# ==========================================================================
# rag/ingest.py
# ==========================================================================
SUPPORTED_TYPES = ["pdf", "txt", "md", "docx", "csv"]


@dataclass
class Chunk:
    cid: int
    doc_id: str
    source: str
    text: str
    page: int | None = None
    section: str = ""

    @property
    def index_text(self) -> str:
        return f"{self.section}. {self.text}" if self.section else self.text

    @property
    def label(self) -> str:
        parts = [self.source]
        if self.page is not None:
            parts.append(f"page {self.page}")
        return ", ".join(parts)


@dataclass
class Document:
    doc_id: str
    name: str
    kind: str
    pages: int
    characters: int
    segments: list[tuple[int | None, str]] = field(repr=False, default_factory=list)
    added: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    chunks: int = 0


class IngestError(Exception):
    """Raised with a user-readable message when a file cannot be read."""


def _read_pdf(data: bytes) -> list[tuple[int | None, str]]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
    except Exception as exc:
        raise IngestError(f"The PDF could not be parsed ({exc.__class__.__name__}).") from exc
    pages = [(n, t) for n, t in pages if t]
    if not pages:
        raise IngestError("No extractable text found. Scanned PDFs need OCR before they can be indexed.")
    return pages


def _read_docx(data: bytes) -> list[tuple[int | None, str]]:
    import docx

    try:
        d = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise IngestError(f"The Word file could not be parsed ({exc.__class__.__name__}).") from exc
    lines = []
    for para in d.paragraphs:
        text = para.text.strip()
        if not text:
            lines.append("")
            continue
        style = (para.style.name or "") if para.style is not None else ""
        if style.lower().startswith("heading") or style.lower() == "title":
            lines.append(f"# {text}")
        else:
            lines.append(text)
    for table in d.tables:
        lines.append("")
        for row in table.rows:
            lines.append(" | ".join(c.text.strip() for c in row.cells))
    text = "\n".join(lines).strip()
    if not text:
        raise IngestError("The Word file contains no text.")
    return [(None, text)]


def _read_csv(data: bytes) -> list[tuple[int | None, str]]:
    text = data.decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        raise IngestError("The CSV needs a header row and at least one data row.")
    header = [h.strip() or f"column_{i + 1}" for i, h in enumerate(rows[0])]
    out = []
    for row in rows[1:]:
        if not any(cell.strip() for cell in row):
            continue
        out.append("; ".join(f"{h}: {v.strip()}" for h, v in zip(header, row) if v.strip()))
    return [(None, "\n\n".join(out))]


def read_file(name: str, data: bytes) -> Document:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext == "pdf":
        segments = _read_pdf(data)
    elif ext == "docx":
        segments = _read_docx(data)
    elif ext == "csv":
        segments = _read_csv(data)
    elif ext in ("txt", "md"):
        text = data.decode("utf-8", errors="replace").strip()
        if not text:
            raise IngestError("The file is empty.")
        segments = [(None, text)]
    else:
        raise IngestError(f"Unsupported file type '.{ext}'. Supported: {', '.join(SUPPORTED_TYPES)}.")
    return make_document(name, ext, segments)


def make_document(name: str, kind: str, segments: list[tuple[int | None, str]]) -> Document:
    pages = len([p for p, _ in segments if p is not None]) or 1
    return Document(
        doc_id=uuid.uuid4().hex[:10],
        name=name,
        kind=kind,
        pages=pages,
        characters=sum(len(t) for _, t in segments),
        segments=segments,
    )


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")


def _units(paragraph: str, limit: int) -> list[str]:
    """Split a paragraph into sentences, hard-splitting any that exceed the limit."""
    units = []
    for sentence in _SENTENCE.split(paragraph):
        sentence = sentence.strip()
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            units.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            units.append(sentence)
    return units


def chunk_document(doc: Document, start_cid: int, size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Pack sentences into chunks of roughly `size` characters, carrying `overlap` characters forward.

    Chunks never cross a page boundary, and markdown or Word headings are kept as section metadata.
    """
    size = max(200, size)
    overlap = max(0, min(overlap, size // 2))
    chunks: list[Chunk] = []
    cid = start_cid

    for page, text in doc.segments:
        section = ""
        buffer: list[str] = []
        buffer_len = 0
        buffer_section = ""

        def flush(carry: bool) -> None:
            nonlocal buffer, buffer_len, cid
            body = " ".join(buffer).strip()
            if body:
                chunks.append(Chunk(cid, doc.doc_id, doc.name, body, page, buffer_section))
                cid += 1
            if carry and overlap:
                kept, total = [], 0
                for unit in reversed(buffer):
                    if total + len(unit) > overlap:
                        break
                    kept.insert(0, unit)
                    total += len(unit) + 1
                buffer, buffer_len = kept, total
            else:
                buffer, buffer_len = [], 0

        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            heading = _HEADING.match(paragraph.splitlines()[0])
            if heading:
                flush(carry=False)
                section = heading.group(1).strip()
                paragraph = "\n".join(paragraph.splitlines()[1:]).strip()
                if not paragraph:
                    continue
            paragraph = re.sub(r"\s*\n\s*", " ", paragraph)
            for unit in _units(paragraph, size):
                if buffer and buffer_len + len(unit) + 1 > size:
                    flush(carry=True)
                if not buffer:
                    buffer_section = section
                buffer.append(unit)
                buffer_len += len(unit) + 1
        flush(carry=False)
    return chunks


# ==========================================================================
# rag/index.py
# ==========================================================================
MODES = {
    "hybrid": "Hybrid (recommended)",
    "bm25": "Keyword (BM25)",
    "tfidf": "Phrase statistics (TF-IDF)",
    "semantic": "Semantic (dense vectors)",
}


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    cited: bool = False


class HybridIndex:
    RRF_K = 60

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._dirty = True
        self._embedder: Callable[[list[str]], np.ndarray] | None = None
        self._tokens: list[list[str]] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()
        self._avgdl = 0.0
        self._tfidf = None
        self._matrix = None
        self._dense: np.ndarray | None = None

    # ---- corpus management -------------------------------------------------
    def next_cid(self) -> int:
        return max((c.cid for c in self.chunks), default=-1) + 1

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._dirty = True

    def remove_document(self, doc_id: str) -> None:
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self._dirty = True

    def clear(self) -> None:
        self.chunks = []
        self._dirty = True

    def set_embedder(self, embedder: Callable[[list[str]], np.ndarray] | None) -> None:
        if embedder is not self._embedder:
            self._embedder = embedder
            self._dirty = True

    @property
    def has_dense(self) -> bool:
        return self._embedder is not None

    def __len__(self) -> int:
        return len(self.chunks)

    # ---- index construction ------------------------------------------------
    def _build(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tokens = [tokenize(c.index_text) for c in self.chunks]
        self._tf = [Counter(t) for t in self._tokens]
        self._df = Counter()
        for tf in self._tf:
            self._df.update(tf.keys())
        total = sum(len(t) for t in self._tokens)
        self._avgdl = total / len(self._tokens) if self._tokens else 0.0

        self._tfidf, self._matrix = None, None
        if any(self._tokens):
            self._tfidf = TfidfVectorizer(
                analyzer=lambda s: self._ngrams(tokenize(s)), sublinear_tf=True, norm="l2"
            )
            try:
                self._matrix = self._tfidf.fit_transform([c.index_text for c in self.chunks])
            except ValueError:
                self._tfidf, self._matrix = None, None

        self._dense = None
        if self._embedder is not None and self.chunks:
            self._dense = np.asarray(self._embedder([c.index_text for c in self.chunks]), dtype=np.float32)
        self._dirty = False

    @staticmethod
    def _ngrams(tokens: list[str]) -> list[str]:
        return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]

    # ---- individual rankers ------------------------------------------------
    def _bm25(self, q_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n = len(self.chunks)
        scores = np.zeros(n, dtype=np.float64)
        for term in set(q_tokens):
            df = self._df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self._tf):
                f = tf.get(term)
                if f:
                    dl = len(self._tokens[i])
                    scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / (self._avgdl or 1)))
        return scores

    def _tfidf_scores(self, query: str) -> np.ndarray:
        if self._tfidf is None or self._matrix is None:
            return np.zeros(len(self.chunks))
        vec = self._tfidf.transform([query])
        return np.asarray((self._matrix @ vec.T).todense()).ravel()

    def _dense_scores(self, query: str) -> np.ndarray:
        if self._dense is None or self._embedder is None:
            return np.zeros(len(self.chunks))
        q = np.asarray(self._embedder([query]), dtype=np.float32)[0]
        return self._dense @ q

    # ---- public search -----------------------------------------------------
    def search(self, query: str, k: int = 5, mode: str = "hybrid", diversity: float = 0.0) -> list[Hit]:
        if not self.chunks or not query.strip():
            return []
        if self._dirty:
            self._build()

        q_tokens = tokenize(query)
        raw: dict[str, np.ndarray] = {}
        if mode in ("hybrid", "bm25"):
            raw["bm25"] = self._bm25(q_tokens)
        if mode in ("hybrid", "tfidf"):
            raw["tfidf"] = self._tfidf_scores(query)
        if mode in ("hybrid", "semantic") and self._dense is not None:
            raw["semantic"] = self._dense_scores(query)

        pool = max(k * 4, 20)
        ranks: dict[str, dict[int, int]] = {}
        for name, scores in raw.items():
            floor = 0.0 if name != "semantic" else 0.15
            order = [int(i) for i in np.argsort(-scores)[:pool] if scores[i] > floor]
            ranks[name] = {idx: r + 1 for r, idx in enumerate(order)}

        fused: Counter = Counter()
        for rank_map in ranks.values():
            for idx, r in rank_map.items():
                fused[idx] += 1.0 / (self.RRF_K + r)
        if not fused:
            return []

        candidates = [idx for idx, _ in fused.most_common(pool)]
        selected = self._mmr(candidates, fused, k, diversity) if diversity > 0 else candidates[:k]

        hits = []
        for idx in selected:
            hits.append(
                Hit(
                    chunk=self.chunks[idx],
                    score=fused[idx],
                    ranks={n: m[idx] for n, m in ranks.items() if idx in m},
                    scores={n: float(s[idx]) for n, s in raw.items()},
                )
            )
        return hits

    def max_fused(self, mode: str) -> float:
        rankers = 3 if (mode == "hybrid" and self.has_dense) else 2 if mode == "hybrid" else 1
        return rankers / (self.RRF_K + 1)

    def _mmr(self, candidates: list[int], fused: Counter, k: int, diversity: float) -> list[int]:
        """Maximal marginal relevance: trade relevance against similarity to already chosen passages."""
        lam = 1.0 - min(max(diversity, 0.0), 1.0)
        top = max(fused[i] for i in candidates) or 1.0
        if self._dense is not None:
            vectors = self._dense[candidates]
        elif self._matrix is not None:
            vectors = self._matrix[candidates].toarray()
        else:
            return candidates[:k]
        sim = vectors @ vectors.T
        remaining = list(range(len(candidates)))
        chosen: list[int] = []
        while remaining and len(chosen) < k:
            best, best_val = None, -1e9
            for r in remaining:
                redundancy = max((sim[r][c] for c in chosen), default=0.0)
                val = lam * (fused[candidates[r]] / top) - (1 - lam) * redundancy
                if val > best_val:
                    best, best_val = r, val
            chosen.append(best)
            remaining.remove(best)
        return [candidates[c] for c in chosen]


# ==========================================================================
# rag/llm.py
# ==========================================================================
BANNED_KEYWORDS = ("whisper", "vision", "guard", "safeguard", "tts", "playai", "orpheus", "embed")
PREFERRED = ("llama-3.3-70b", "gpt-oss-120b", "qwen", "gpt-oss-20b", "llama-3.1-8b")

STYLES = {
    "Concise": "Answer in at most five sentences. Lead with the direct answer.",
    "Balanced": "Answer in a short, well-organised response. Use a brief list only when the content is a list.",
    "Detailed": "Give a thorough, structured answer with short headed sections and bullet points where useful.",
}

SYSTEM_PROMPT = """You are a careful document analyst working inside a retrieval system.

Rules:
1. Use only the numbered context passages supplied with the question. Do not use outside knowledge.
2. Cite every claim with the passage number in square brackets, for example [1] or [2][3]. Cite only passages you actually used.
3. If the passages do not contain enough information, say so plainly and state what is missing. Do not guess.
4. If passages disagree, report the disagreement and cite both.
5. Write in a professional, neutral tone. Do not use emojis.
6. {style}"""


def make_client(api_key: str):
    from groq import Groq

    return Groq(api_key=api_key, timeout=60.0, max_retries=2)


def list_models(client) -> list[str]:
    """Conversational models available to this key, best candidates first."""
    ids = [m.id for m in client.models.list().data]
    text_models = [m for m in ids if not any(k in m.lower() for k in BANNED_KEYWORDS)] or ids
    if not text_models:
        raise ValueError("No compatible text models are available for this key.")

    def rank(model_id: str) -> tuple[int, str]:
        for i, key in enumerate(PREFERRED):
            if key in model_id.lower():
                return (i, model_id)
        return (len(PREFERRED), model_id)

    return sorted(text_models, key=rank)


def friendly_error(exc: Exception) -> str:
    name = exc.__class__.__name__
    status = getattr(exc, "status_code", None)
    if name == "AuthenticationError" or status == 401:
        return "The API key was rejected. Check that it is correct and active."
    if name == "RateLimitError" or status == 429:
        return "The rate limit was reached. Wait a moment and retry, or choose a smaller model."
    if name in ("APIConnectionError", "APITimeoutError"):
        return "The Groq API could not be reached. Check the network connection and retry."
    if status == 413 or "context" in str(exc).lower() and "length" in str(exc).lower():
        return "The request was too large for this model. Lower the passage count or pick a larger-context model."
    if status == 404 or name == "NotFoundError":
        return "The selected model is not available for this key. Choose another model."
    return f"The request failed ({name}): {str(exc)[:200]}"


def rewrite_query(client, model: str, question: str, history: list[dict]) -> str:
    """Turn a follow-up into a standalone search query. Falls back to the original on any failure."""
    recent = [m for m in history if m["role"] in ("user", "assistant")][-4:]
    if not recent:
        return question
    transcript = "\n".join(f"{m['role'].title()}: {m['content'][:400]}" for m in recent)
    try:
        out = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=80,
            messages=[
                {
                    "role": "system",
                    "content": "Rewrite the final user question as one standalone search query, resolving pronouns "
                    "and references using the conversation. Output only the query, nothing else.",
                },
                {"role": "user", "content": f"{transcript}\n\nFinal question: {question}"},
            ],
        )
        text = (out.choices[0].message.content or "").strip().strip('"')
        return text if 3 <= len(text) <= 300 else question
    except Exception:
        return question


def build_messages(question: str, hits: list[Hit], history: list[dict], style: str, turns: int = 6) -> list[dict]:
    blocks = []
    for n, h in enumerate(hits, 1):
        meta = h.chunk.label + (f", section: {h.chunk.section}" if h.chunk.section else "")
        blocks.append(f"[{n}] ({meta})\n{h.chunk.text}")
    context = "\n\n".join(blocks)
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(style=STYLES[style])}]
    for m in [m for m in history if m["role"] in ("user", "assistant")][-turns:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": f"Context passages:\n\n{context}\n\nQuestion: {question}"})
    return messages


def stream_answer(client, model: str, messages: list[dict], temperature: float, max_tokens: int, meta: dict) -> Iterator[str]:
    """Yield text deltas. Fills `meta` with latency, token usage and finish reason."""
    started = time.perf_counter()
    first = None
    stream = client.chat.completions.create(
        model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, stream=True
    )
    for chunk in stream:
        usage = getattr(getattr(chunk, "x_groq", None), "usage", None)
        if usage is not None:
            meta["prompt_tokens"] = getattr(usage, "prompt_tokens", None)
            meta["completion_tokens"] = getattr(usage, "completion_tokens", None)
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason:
            meta["finish_reason"] = choice.finish_reason
        delta = choice.delta.content
        if delta:
            if first is None:
                first = time.perf_counter() - started
            yield delta
    meta["first_token_s"] = first
    meta["total_s"] = time.perf_counter() - started


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)}


def badge_citations(answer: str) -> str:
    """Render [n] markers as inline badges using Streamlit's markdown badge syntax."""
    return re.sub(r"\[(\d{1,2})\]", r":blue-badge[\1]", answer)


def sentence_transformer_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Optional dense embedder. Returns None when sentence-transformers is not installed."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    model = SentenceTransformer(model_name)

    def embed(texts: list[str]):
        return model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    return embed


# ==========================================================================
# rag/sample.py
# ==========================================================================
SAMPLE_NAME = "rag_primer.md"

SAMPLE_TEXT = """# Retrieval-Augmented Generation: A Practical Primer

## What retrieval-augmented generation is

Retrieval-augmented generation, usually shortened to RAG, combines a search step with a language model. Instead of asking the model to answer from its training data alone, the system first retrieves passages from a private or current document collection and places them in the prompt. The model then writes an answer that is grounded in those passages. This reduces fabricated answers, allows citations, and lets an organisation keep knowledge outside the model so it can be updated without retraining.

## Chunking

Documents are split into chunks before indexing because retrieval works on passages, not whole files. Chunks that are too large dilute the signal and waste prompt space. Chunks that are too small lose the context needed to interpret them. A common starting point is 600 to 1,000 characters with an overlap of 10 to 20 percent, so a sentence that straddles a boundary still appears intact in at least one chunk. Splitting at sentence and heading boundaries preserves meaning better than cutting at a fixed character count. Page numbers and section titles should be stored as metadata so answers can point back to their origin.

## Keyword and semantic retrieval

Keyword retrieval, such as BM25, scores passages by how often rare query terms appear in them, adjusted for passage length. It is precise for names, identifiers, error codes and exact phrases, but it misses passages that express the same idea in different words. Semantic retrieval converts text to dense vectors and compares meaning, so it finds paraphrases, but it can overlook exact identifiers and rare terms. Each method fails in cases where the other succeeds.

## Hybrid retrieval and rank fusion

Hybrid retrieval runs several rankers and merges their results. Reciprocal rank fusion, or RRF, is a simple and robust way to merge them: each passage receives a score of one divided by a constant plus its rank in each list, and the scores are summed. Because RRF uses ranks rather than raw scores, it needs no calibration between rankers whose scores are on different scales. Hybrid retrieval outperforms keyword search alone because passages that appear near the top of several lists are very likely to be relevant, while a strong match in only one list is still preserved.

## Diversity with maximal marginal relevance

Plain top-k retrieval often returns several near-duplicate passages, which wastes the limited context window. Maximal marginal relevance, or MMR, selects passages one at a time, balancing relevance to the query against similarity to passages already chosen. A diversity setting near 0.3 usually removes redundancy without discarding the best matches.

## Grounded prompting

A grounded prompt tells the model to use only the supplied passages, to cite each claim with a passage number, and to state plainly when the passages do not contain the answer. Numbering passages makes citations checkable. Follow-up questions such as "what about its cost?" should be rewritten into standalone search queries using the conversation history, otherwise retrieval receives a question with no subject.

## Evaluation

Retrieval quality is measured separately from answer quality. Recall at k asks whether a passage that contains the answer appears in the top k results. Faithfulness asks whether every claim in the answer is supported by the retrieved passages. Answer relevance asks whether the response addresses the question. A small hand-written set of 30 to 50 question and answer pairs is enough to detect most regressions when settings change.

## Common failure modes

Frequent failures include chunks that split a table or list across boundaries, queries that use different vocabulary from the documents, outdated documents that conflict with newer ones, and prompts that allow the model to fill gaps from memory. Scanned documents without a text layer produce empty indexes. Very long contexts can bury the relevant passage, so retrieving fewer, better passages is usually preferable to retrieving many.
"""

STARTER_QUESTIONS = [
    "Why does hybrid retrieval outperform keyword search alone?",
    "How should chunk size and overlap be chosen?",
    "What are the common failure modes of RAG systems?",
]


# ==========================================================================
# ui.py
# ==========================================================================
RANK_LABELS = {"bm25": "BM25", "tfidf": "TF-IDF", "semantic": "Semantic"}


def load_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def header(model: str | None, documents: int, passages: int) -> None:
    status = "ok" if model else ""
    model_text = html.escape(model) if model else "Not connected"
    st.markdown(
        f"""
        <div class="mer-header">
          <div>
            <div class="mer-title">Meridian</div>
            <div class="mer-sub">Grounded answers from your documents, with the evidence beside every claim.</div>
          </div>
          <div class="mer-chips">
            <span class="chip {status}"><i></i>{model_text}</span>
            <span class="chip"><b>{documents}</b> documents</span>
            <span class="chip"><b>{passages}</b> passages indexed</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_heading(text: str) -> None:
    st.markdown(f'<div class="side-h">{html.escape(text)}</div>', unsafe_allow_html=True)


def highlight(text: str, terms: set[str]) -> str:
    """Escape text and wrap words whose stem matches a query term in <mark>."""
    if not terms:
        return html.escape(text)
    out, last = [], 0
    for m in re.finditer(r"[A-Za-z0-9]+", text):
        out.append(html.escape(text[last : m.start()]))
        word = m.group(0)
        out.append(f"<mark>{html.escape(word)}</mark>" if stem(word) in terms else html.escape(word))
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def evidence_card(n: int, ev: dict, terms: set[str], max_fused: float) -> str:
    pct = max(4, min(100, round(100 * ev["score"] / max_fused))) if max_fused else 0
    label = ev["source"] + (f", page {ev['page']}" if ev.get("page") else "")
    section = f'<div class="ev-section">{html.escape(ev["section"])}</div>' if ev.get("section") else ""
    cited = '<span class="ev-tag">Cited</span>' if ev.get("cited") else ""
    ranks = "".join(
        f'<span>{RANK_LABELS.get(k, k)} rank <b>{v}</b></span>' for k, v in ev.get("ranks", {}).items()
    )
    return (
        f'<div class="ev {"cited" if ev.get("cited") else ""}">'
        f'<div class="ev-head"><span class="ev-n">{n}</span>'
        f'<span class="ev-src" title="{html.escape(label)}">{html.escape(label)}</span>{cited}</div>'
        f"{section}"
        f'<div class="ev-bar"><span style="width:{pct}%"></span></div>'
        f'<div class="ev-text">{highlight(ev["text"], terms)}</div>'
        f'<div class="ev-foot">{ranks}</div></div>'
    )


def evidence_panel(evidence: list[dict], terms: set[str], max_fused: float, subtitle: str) -> None:
    st.markdown(
        f'<div class="ev-panel-title">Evidence</div><div class="ev-panel-sub">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )
    if not evidence:
        st.markdown(
            '<div class="ev-empty">Retrieved passages appear here, with the words that matched your question '
            "highlighted. Passages the answer cites are marked.</div>",
            unsafe_allow_html=True,
        )
        return
    st.markdown("".join(evidence_card(i, e, terms, max_fused) for i, e in enumerate(evidence, 1)), unsafe_allow_html=True)


def onboarding(steps: list[tuple[bool, str, str]]) -> None:
    rows = "".join(
        f'<div class="step {"done" if done else ""}"><div class="step-state">{"Complete" if done else "Pending"}</div>'
        f'<div><div class="step-title">{html.escape(title)}</div><div class="step-text">{html.escape(text)}</div></div></div>'
        for done, title, text in steps
    )
    st.markdown(rows, unsafe_allow_html=True)


# ==========================================================================
# app.py
# ==========================================================================
st.set_page_config(page_title="Meridian", page_icon=":material/menu_book:", layout="wide", initial_sidebar_state="expanded")

VIEWS = ["Ask", "Library", "Inspector", "Session"]
USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/auto_stories:"
NO_MATCH = (
    "No passage in the library matches this question, so no answer was generated. "
    "Try different wording, add a relevant document, or raise the number of passages in Retrieval settings."
)


# --------------------------------------------------------------------------- state
def init_state() -> None:
    ss = st.session_state
    defaults = {
        "index": HybridIndex(),
        "docs": [],
        "messages": [],
        "client": None,
        "models": [],
        "connect_error": "",
        "processed_files": set(),
        "ingest_log": [],
        "selected": None,
        "probe": None,
        "view": "Ask",
        "uploader_nonce": 0,
        "auto_tried": False,
        "queued": None,
    }
    for key, value in defaults.items():
        ss.setdefault(key, value)


def stored_key() -> str:
    try:
        value = st.secrets.get("GROQ_API_KEY")
        if value:
            return str(value)
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


def connect(key: str) -> None:
    ss = st.session_state
    key = (key or "").strip()
    if not key:
        ss.connect_error = "Enter a Groq API key to connect."
        return
    try:
        client = make_client(key)
        models = list_models(client)
    except Exception as exc:
        ss.client, ss.models = None, []
        ss.connect_error = friendly_error(exc)
        return
    ss.client, ss.models, ss.connect_error = client, models, ""
    ss["model"] = models[0]


def disconnect() -> None:
    ss = st.session_state
    ss.client, ss.models = None, []
    ss.pop("model", None)
    ss.pop("key_input", None)


# --------------------------------------------------------------------------- documents
def ingest_document(doc) -> None:
    ss = st.session_state
    chunks = chunk_document(doc, ss.index.next_cid(), ss.get("chunk_size", 900), ss.get("overlap", 150))
    doc.chunks = len(chunks)
    ss.index.add(chunks)
    ss.docs.append(doc)


def add_sample() -> None:
    if any(d.name == SAMPLE_NAME for d in st.session_state.docs):
        return
    ingest_document(make_document(SAMPLE_NAME, "md", [(None, SAMPLE_TEXT)]))


def remove_document(doc_id: str) -> None:
    ss = st.session_state
    ss.index.remove_document(doc_id)
    ss.docs = [d for d in ss.docs if d.doc_id != doc_id]


def remove_all() -> None:
    ss = st.session_state
    ss.index.clear()
    ss.docs = []


def reindex_all() -> None:
    ss = st.session_state
    docs = list(ss.docs)
    ss.index.clear()
    ss.docs = []
    for doc in docs:
        ingest_document(doc)


def process_uploads(files) -> None:
    ss = st.session_state
    log = []
    for f in files or []:
        if f.file_id in ss.processed_files:
            continue
        ss.processed_files.add(f.file_id)
        try:
            doc = read_file(f.name, f.getvalue())
            if any(d.name == doc.name and d.characters == doc.characters for d in ss.docs):
                log.append(("info", f"{f.name} is already in the library."))
                continue
            ingest_document(doc)
            log.append(("ok", f"{f.name}: {doc.chunks} passages indexed."))
        except IngestError as exc:
            log.append(("error", f"{f.name}: {exc}"))
    if log:
        ss.ingest_log = log


def queue_question(question: str) -> None:
    st.session_state.queued = question


def go_to(view: str) -> None:
    st.session_state.view = view


def select_message(i: int) -> None:
    st.session_state.selected = i


def clear_conversation() -> None:
    st.session_state.messages = []
    st.session_state.selected = None


@st.cache_resource(show_spinner="Loading the embedding model. This happens once per session.")
def load_embedder():
    return sentence_transformer_embedder()


# --------------------------------------------------------------------------- sidebar
def sidebar() -> dict:
    ss = st.session_state
    if not ss.client and not ss.auto_tried and stored_key():
        ss.auto_tried = True
        connect(stored_key())

    with st.sidebar:
        st.markdown('<div class="side-brand">Meridian</div><div class="side-note">Retrieval workspace</div>', unsafe_allow_html=True)

        sidebar_heading("Connection")
        if ss.client:
            st.selectbox("Model", ss.models, key="model", help="Models available to this API key, best candidates first.")
            st.button("Disconnect", on_click=disconnect, width="stretch")
        else:
            if not stored_key():
                st.text_input("Groq API key", type="password", key="key_input", placeholder="Paste key to connect")
            st.button(
                "Connect to Groq",
                type="primary",
                width="stretch",
                on_click=lambda: connect(stored_key() or ss.get("key_input", "")),
            )
            if ss.connect_error:
                st.error(ss.connect_error)

        sidebar_heading("Documents")
        files = st.file_uploader(
            "Add documents",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            key=f"uploader_{ss.uploader_nonce}",
            help="PDF, Word, Markdown, plain text, or CSV. Files stay in this browser session only.",
        )
        process_uploads(files)
        for kind, text in ss.ingest_log:
            {"ok": st.success, "error": st.error, "info": st.info}[kind](text)
        with st.expander("Ingestion settings"):
            st.slider("Passage size (characters)", 300, 2000, 900, 50, key="chunk_size")
            st.slider("Overlap (characters)", 0, 400, 150, 25, key="overlap")
            st.caption("Applies to documents added afterwards. Use Re-index in the Library view for existing ones.")

        sidebar_heading("Retrieval")
        has_st = importlib.util.find_spec("sentence_transformers") is not None
        use_semantic = False
        if has_st:
            use_semantic = st.checkbox(
                "Add semantic vectors",
                key="use_semantic",
                help="Adds a dense-vector ranker to the hybrid fusion. Downloads a small embedding model on first use.",
            )
        embedder = None
        if use_semantic:
            try:
                embedder = load_embedder()
            except Exception as exc:
                st.error(f"The embedding model could not be loaded ({exc.__class__.__name__}).")
        ss.index.set_embedder(embedder)

        options = [m for m in MODES if m != "semantic" or embedder is not None]
        if ss.get("mode") not in options:
            ss["mode"] = "hybrid"
        st.selectbox("Method", options, format_func=MODES.get, key="mode")
        st.slider("Passages to retrieve", 1, 10, 5, key="top_k")
        st.slider("Diversity", 0.0, 1.0, 0.2, 0.05, key="diversity", help="Higher values reduce near-duplicate passages (maximal marginal relevance).")
        st.toggle("Rewrite follow-up questions", value=True, key="rewrite", help="Resolves references such as 'it' or 'that' using the conversation before searching.")

        sidebar_heading("Generation")
        st.selectbox("Answer style", list(STYLES), index=1, key="style")
        st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="temperature")
        st.slider("Maximum answer length (tokens)", 256, 4096, 1024, 128, key="max_tokens")

        sidebar_heading("Conversation")
        st.button("Clear conversation", on_click=clear_conversation, width="stretch", disabled=not ss.messages)

    return {
        "mode": ss["mode"],
        "k": ss["top_k"],
        "diversity": ss["diversity"],
        "rewrite": ss["rewrite"],
        "style": ss["style"],
        "temperature": ss["temperature"],
        "max_tokens": ss["max_tokens"],
    }


# --------------------------------------------------------------------------- helpers
def hit_to_dict(hit) -> dict:
    c = hit.chunk
    return {
        "source": c.source,
        "page": c.page,
        "section": c.section,
        "text": c.text,
        "score": hit.score,
        "ranks": dict(hit.ranks),
        "scores": dict(hit.scores),
        "cited": False,
    }


def trace_summary(trace: dict) -> str:
    parts = [f"{trace.get('passages', 0)} passages", f"retrieval {trace.get('retrieval_ms', 0):.0f} ms"]
    if trace.get("first_token_s") is not None:
        parts.append(f"first token {trace['first_token_s']:.1f} s")
    if trace.get("total_s") is not None:
        parts.append(f"total {trace['total_s']:.1f} s")
    if trace.get("model"):
        parts.append(trace["model"])
    return ", ".join(parts)


def render_evidence(slot, message: dict | None, mode: str, label: str) -> None:
    with slot.container():
        if not message:
            evidence_panel([], set(), 1.0, label or "Select an answer to review its sources.")
            return
        trace = message.get("trace", {})
        max_fused = st.session_state.index.max_fused(trace.get("mode", mode))
        evidence_panel(message["evidence"], set(trace.get("terms", [])), max_fused, label)


def conversation_markdown() -> str:
    lines = [f"# Meridian conversation", f"Exported {datetime.now():%Y-%m-%d %H:%M}", ""]
    for m in st.session_state.messages:
        if m["role"] == "user":
            lines += [f"## Question", m["content"], ""]
        else:
            lines += ["### Answer", m["content"], ""]
            if m.get("evidence"):
                lines.append("Sources")
                for i, e in enumerate(m["evidence"], 1):
                    page = f", page {e['page']}" if e.get("page") else ""
                    mark = " (cited)" if e.get("cited") else ""
                    lines.append(f"{i}. {e['source']}{page}{mark}")
                lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the ask view
def render_onboarding() -> None:
    ss = st.session_state
    st.markdown("#### Set up your workspace")
    onboarding(
        [
            (bool(ss.client), "Connect to Groq", "Add your API key in the sidebar. Models are discovered from your account."),
            (bool(ss.docs), "Add a document", "Upload PDF, Word, Markdown, text, or CSV files, or load the built-in sample."),
            (bool(ss.messages), "Ask a question", "Answers cite numbered passages, and the evidence appears beside them."),
        ]
    )
    if not ss.docs:
        st.button("Load the sample document", on_click=add_sample, type="primary")
    st.caption("Retrieval can be tested without a key in the Inspector view.")
    st.button("Open Inspector", on_click=go_to, args=("Inspector",), type="tertiary")


def render_starters() -> None:
    ss = st.session_state
    st.markdown("#### Ready for questions")
    st.caption("Start with a suggestion or type your own below.")
    questions = STARTER_QUESTIONS if any(d.name == SAMPLE_NAME for d in ss.docs) else [
        "Summarise the main points of these documents.",
        "List the key terms and their definitions.",
        "What decisions or recommendations are stated?",
    ]
    for q in questions:
        st.button(q, key=f"starter_{q}", on_click=queue_question, args=(q,), width="stretch")


def run_turn(question: str, settings: dict, evidence_slot) -> None:
    ss = st.session_state
    history = [m for m in ss.messages if not m.get("error")]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        trace = {"mode": settings["mode"], "k": settings["k"], "diversity": settings["diversity"], "model": ss.get("model")}
        with st.status("Retrieving evidence", expanded=False) as status:
            search_query = question
            if settings["rewrite"] and history:
                status.update(label="Interpreting the question in context")
                search_query = rewrite_query(ss.client, ss["model"], question, history)
            started = time.perf_counter()
            hits = ss.index.search(search_query, settings["k"], settings["mode"], settings["diversity"])
            trace["retrieval_ms"] = (time.perf_counter() - started) * 1000
            trace.update(
                search_query=search_query,
                original_query=question,
                passages=len(hits),
                terms=sorted(set(tokenize(search_query))),
            )
            status.update(
                label=f"Retrieved {len(hits)} passages in {trace['retrieval_ms']:.0f} ms", state="complete"
            )

        evidence = [hit_to_dict(h) for h in hits]
        message = {"role": "assistant", "content": "", "evidence": evidence, "trace": trace}
        render_evidence(evidence_slot, message, settings["mode"], "Retrieved for the current question")

        if not hits:
            answer = NO_MATCH
            st.markdown(answer)
        else:
            messages = build_messages(question, hits, history, settings["style"])
            meta: dict = {}
            placeholder, answer = st.empty(), ""
            try:
                for delta in stream_answer(
                    ss.client, ss["model"], messages, settings["temperature"], settings["max_tokens"], meta
                ):
                    answer += delta
                    placeholder.markdown(badge_citations(answer) + " |")
            except Exception as exc:
                message["error"] = True
                st.error(friendly_error(exc))
                if not answer:
                    answer = "The request could not be completed."
            placeholder.markdown(badge_citations(answer))
            if meta.get("finish_reason") == "length":
                st.caption("The answer reached the length limit. Raise the maximum answer length in the sidebar for more.")
            trace.update({k: meta.get(k) for k in ("first_token_s", "total_s", "prompt_tokens", "completion_tokens", "finish_reason")})
            st.caption(trace_summary(trace))

        cited = cited_numbers(answer)
        for n, ev in enumerate(evidence, 1):
            ev["cited"] = n in cited
        message["content"] = answer
        ss.messages.append(message)
        ss.selected = len(ss.messages) - 1

    render_evidence(evidence_slot, message, settings["mode"], "Passages marked Cited were used in the answer")


def view_ask(settings: dict) -> None:
    ss = st.session_state
    ready = bool(ss.client and ss.index.chunks)
    placeholder = (
        "Ask a question about your documents"
        if ready
        else "Connect to Groq and add a document to begin"
    )
    typed = st.chat_input(placeholder, disabled=not ready)
    prompt = typed or ss.pop("queued", None)
    ss.queued = None

    chat_col, evidence_col = st.columns([3, 2], gap="large")
    evidence_slot = evidence_col.empty()

    with chat_col:
        last_assistant = max((i for i, m in enumerate(ss.messages) if m["role"] == "assistant"), default=None)
        if ss.selected is None or ss.selected >= len(ss.messages):
            ss.selected = last_assistant
        if not ss.messages and not prompt:
            if ready:
                render_starters()
            else:
                render_onboarding()
        for i, m in enumerate(ss.messages):
            if m["role"] == "user":
                with st.chat_message("user", avatar=USER_AVATAR):
                    st.markdown(m["content"])
            else:
                with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                    st.markdown(badge_citations(m["content"]))
                    if m.get("trace"):
                        st.caption(trace_summary(m["trace"]))
                    if i != ss.selected and m.get("evidence"):
                        st.button("Show evidence", key=f"show_{i}", on_click=select_message, args=(i,), type="tertiary")
        if prompt and ready:
            render_evidence(evidence_slot, None, settings["mode"], "Searching the library")
            run_turn(prompt, settings, evidence_slot)

    if not (prompt and ready):
        selected = ss.messages[ss.selected] if ss.selected is not None else None
        subtitle = "Passages marked Cited were used in the answer" if selected else ""
        render_evidence(evidence_slot, selected, settings["mode"], subtitle)


# --------------------------------------------------------------------------- library view
def view_library() -> None:
    ss = st.session_state
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", len(ss.docs))
    c2.metric("Passages", len(ss.index.chunks))
    c3.metric("Characters", f"{sum(d.characters for d in ss.docs):,}")

    actions = st.columns([1, 1, 1, 3])
    actions[0].button("Load sample", on_click=add_sample, width="stretch")
    actions[1].button("Re-index all", on_click=reindex_all, disabled=not ss.docs, width="stretch",
                      help="Re-split every document using the current passage size and overlap.")
    actions[2].button("Remove all", on_click=remove_all, disabled=not ss.docs, width="stretch")

    with st.expander("Add pasted text"):
        with st.form("paste_form", clear_on_submit=True):
            name = st.text_input("Title", placeholder="meeting_notes.txt")
            body = st.text_area("Text", height=160)
            if st.form_submit_button("Add to library"):
                if body.strip():
                    ingest_document(make_document(name.strip() or f"pasted_{len(ss.docs) + 1}.txt", "txt", [(None, body.strip())]))
                    st.rerun()
                else:
                    st.warning("Paste some text first.")

    if not ss.docs:
        st.info("The library is empty. Upload files from the sidebar, paste text above, or load the sample.")
        return

    table = pd.DataFrame(
        [
            {"Document": d.name, "Type": d.kind.upper(), "Pages": d.pages, "Passages": d.chunks,
             "Characters": d.characters, "Added": d.added}
            for d in ss.docs
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("#### Passage browser")
    names = {d.doc_id: d.name for d in ss.docs}
    doc_id = st.selectbox("Document", list(names), format_func=names.get)
    chunks = [c for c in ss.index.chunks if c.doc_id == doc_id]
    st.dataframe(
        pd.DataFrame(
            [{"Passage": n, "Page": c.page, "Section": c.section, "Characters": len(c.text), "Text": c.text}
             for n, c in enumerate(chunks, 1)]
        ),
        hide_index=True,
        width="stretch",
        column_config={"Text": st.column_config.TextColumn(width="large")},
    )
    st.button("Remove this document", on_click=remove_document, args=(doc_id,))


# --------------------------------------------------------------------------- inspector view
def probe_frame(hits: list, mode: str) -> pd.DataFrame:
    max_fused = st.session_state.index.max_fused(mode)
    return pd.DataFrame(
        [
            {
                "Rank": n,
                "Document": h["source"],
                "Page": h.get("page"),
                "Section": h.get("section") or "",
                "Relevance": min(1.0, h["score"] / max_fused),
                "BM25": h["scores"].get("bm25"),
                "TF-IDF": h["scores"].get("tfidf"),
                "Semantic": h["scores"].get("semantic"),
                "Passage": h["text"][:220] + ("..." if len(h["text"]) > 220 else ""),
            }
            for n, h in enumerate(hits, 1)
        ]
    )


def view_inspector(settings: dict) -> None:
    ss = st.session_state
    st.markdown("#### Test retrieval")
    st.caption("Runs the search with the current retrieval settings and shows how each ranker scored every passage. No API key is needed.")
    with st.form("probe_form"):
        query = st.text_input("Query", placeholder="What does reciprocal rank fusion do?")
        run = st.form_submit_button("Run retrieval", type="primary")
    if run and query.strip():
        started = time.perf_counter()
        hits = [hit_to_dict(h) for h in ss.index.search(query, settings["k"], settings["mode"], settings["diversity"])]
        ss.probe = {"query": query, "hits": hits, "ms": (time.perf_counter() - started) * 1000, "mode": settings["mode"]}
    probe = ss.probe
    if probe:
        m1, m2, m3 = st.columns(3)
        m1.metric("Passages returned", len(probe["hits"]))
        m2.metric("Search time", f"{probe['ms']:.1f} ms")
        m3.metric("Method", MODES[probe["mode"]].split(" (")[0])
        if probe["hits"]:
            frame = probe_frame(probe["hits"], probe["mode"])
            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
                column_config={
                    "Relevance": st.column_config.ProgressColumn("Relevance", min_value=0.0, max_value=1.0, format="%.2f"),
                    "BM25": st.column_config.NumberColumn(format="%.2f"),
                    "TF-IDF": st.column_config.NumberColumn(format="%.3f"),
                    "Semantic": st.column_config.NumberColumn(format="%.3f"),
                    "Passage": st.column_config.TextColumn(width="large"),
                },
            )
            st.bar_chart(frame.set_index("Rank")["Relevance"], height=200)
        else:
            st.info("No passage matched this query.")

    st.markdown("#### Last answered question")
    last = next((m for m in reversed(ss.messages) if m["role"] == "assistant" and m.get("trace")), None)
    if not last:
        st.caption("Ask a question in the Ask view to see its retrieval trace here.")
        return
    t = last["trace"]
    a, b, c, d = st.columns(4)
    a.metric("Retrieval", f"{t.get('retrieval_ms', 0):.0f} ms")
    b.metric("First token", f"{t['first_token_s']:.1f} s" if t.get("first_token_s") is not None else "n/a")
    c.metric("Total time", f"{t['total_s']:.1f} s" if t.get("total_s") is not None else "n/a")
    d.metric("Tokens out", t.get("completion_tokens") or "n/a")
    st.markdown(f"**Original question:** {t.get('original_query', '')}")
    if t.get("search_query") and t["search_query"] != t.get("original_query"):
        st.markdown(f"**Rewritten search query:** {t['search_query']}")
    cited = sum(1 for e in last["evidence"] if e.get("cited"))
    st.caption(f"{cited} of {len(last['evidence'])} retrieved passages were cited in the answer.")


# --------------------------------------------------------------------------- session view
def view_session() -> None:
    ss = st.session_state
    answers = [m for m in ss.messages if m["role"] == "assistant" and m.get("trace")]
    if not answers:
        st.info("No questions yet. Session statistics and export options appear after the first answer.")
        return

    def mean(key: str):
        vals = [m["trace"][key] for m in answers if m["trace"].get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    cited_rates = [
        sum(e.get("cited", False) for e in m["evidence"]) / len(m["evidence"]) for m in answers if m["evidence"]
    ]
    a, b, c, d = st.columns(4)
    a.metric("Questions", len(answers))
    r = mean("retrieval_ms")
    b.metric("Mean retrieval", f"{r:.0f} ms" if r is not None else "n/a")
    f = mean("first_token_s")
    c.metric("Mean first token", f"{f:.1f} s" if f is not None else "n/a")
    d.metric("Passages cited", f"{100 * sum(cited_rates) / len(cited_rates):.0f}%" if cited_rates else "n/a",
             help="Share of retrieved passages that the answers actually cited.")

    st.markdown("#### Question log")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Question": m["trace"].get("original_query", ""),
                    "Passages": m["trace"].get("passages", 0),
                    "Cited": sum(e.get("cited", False) for e in m["evidence"]),
                    "Retrieval (ms)": round(m["trace"].get("retrieval_ms", 0)),
                    "Total (s)": round(m["trace"]["total_s"], 2) if m["trace"].get("total_s") is not None else None,
                    "Model": m["trace"].get("model"),
                }
                for m in answers
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown("#### Export")
    e1, e2, _ = st.columns([1, 1, 3])
    e1.download_button("Download as Markdown", conversation_markdown(), "meridian_conversation.md", "text/markdown", width="stretch")
    e2.download_button(
        "Download as JSON",
        json.dumps([{k: v for k, v in m.items() if k != "error"} for m in ss.messages], indent=2, default=str),
        "meridian_conversation.json",
        "application/json",
        width="stretch",
    )


# --------------------------------------------------------------------------- main
def ensure_theme() -> bool:
    """Create .streamlit/config.toml beside the working directory if missing. Returns True when newly created."""
    path = Path.cwd() / ".streamlit" / "config.toml"
    if path.exists():
        return False
    try:
        path.parent.mkdir(exist_ok=True)
        path.write_text(THEME_TOML.strip() + "\n", encoding="utf-8")
        return True
    except OSError:
        return False


def main() -> None:
    created = ensure_theme()
    init_state()
    load_css()
    settings = sidebar()
    ss = st.session_state
    if created:
        st.info("The Meridian theme file was created. Stop the app and run it again once to apply the theme.")
    header(ss.get("model") if ss.client else None, len(ss.docs), len(ss.index.chunks))

    view = st.segmented_control("View", VIEWS, key="view", label_visibility="collapsed") or "Ask"
    if view == "Ask":
        view_ask(settings)
    elif view == "Library":
        view_library()
    elif view == "Inspector":
        view_inspector(settings)
    else:
        view_session()



# ==========================================================================
# interface redesign (these definitions replace the earlier ones)
# ==========================================================================
CSS = r"""
:root{--ink:#091540;--cobalt:#1B2CC1;--sky:#ABD2FA;--line:#E4E8F2;--muted:#5D6580}
.block-container{max-width:1160px;padding-top:3.2rem;padding-bottom:7rem}
#MainMenu,footer{visibility:hidden} header[data-testid="stHeader"]{background:transparent}
h4{font-size:1.05rem!important;font-weight:600!important}
.bar{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:.5rem}
.mer-title{font-size:1.25rem;font-weight:600;color:var(--ink)}
.meta,.side-note,.ev-panel-sub,.ev-section,.ev-foot,.step-text{color:var(--muted);font-size:.82rem}
.side-brand{font-weight:600;font-size:1.05rem}
.side-h{font-weight:600;font-size:.85rem;margin-top:1rem}
[data-testid="stButtonGroup"]{border-bottom:1px solid var(--line);width:100%}
[data-testid="stButtonGroup"] button{border:0;border-bottom:2px solid transparent;border-radius:0;background:transparent}
[data-testid="stBaseButton-segmented_controlActive"]{border-bottom-color:var(--cobalt)!important;background:transparent!important}
[class*="st-key-view_"],[data-testid="stChatMessage"],.ev{animation:fade .25s ease-out backwards}
[data-testid="stChatMessage"]{background:transparent;padding-left:0}
[data-testid="stChatMessage"] p,[data-testid="stChatMessage"] li{line-height:1.7;max-width:68ch}
.ev-panel-title,.step-title{font-weight:600;font-size:.92rem}
.ev{padding:.9rem 0;border-top:1px solid var(--line)}
.ev-head{display:flex;gap:.6rem;font-size:.86rem}
.ev-n,.ev.cited .ev-tag{color:var(--cobalt);font-weight:600}
.ev-src{flex:1;font-weight:600;overflow-wrap:anywhere}.ev-tag{font-size:.78rem}
.ev-bar{display:none}
.ev-text{font-size:.86rem;line-height:1.6;max-height:9rem;overflow-y:auto;margin:.4rem 0}
.ev-text mark{background:#E3F0FD;color:inherit}
.ev-foot{display:flex;gap:1rem}
.ev-empty{color:var(--muted);font-size:.85rem;border-top:1px solid var(--line);padding-top:.9rem}
.step{display:flex;gap:1rem;padding:.8rem 0;border-bottom:1px solid var(--line)}
.step-state{min-width:4.5rem;font-size:.8rem;color:var(--muted)}.step.done .step-state{color:var(--cobalt)}
.st-key-starters button{justify-content:flex-start}
@keyframes fade{from{opacity:0}}
@media(prefers-reduced-motion:reduce){*{animation:none!important}}
"""


def header(model, documents, passages):
    st.markdown(
        f'<div class="bar"><span class="mer-title">Meridian</span><span class="meta">'
        f'Documents: {documents}&emsp;Passages: {passages}&emsp;{html.escape(model or "Not connected")}</span></div>',
        unsafe_allow_html=True,
    )


_old_starters = render_starters
_old_views = {n: globals()[n] for n in ("view_library", "view_inspector", "view_session")}


def render_starters():
    with st.container(key="starters"):
        _old_starters()


def _animated(name):
    def run(*args):
        with st.container(key=name):
            _old_views[name](*args)
    return run


for _name in _old_views:
    globals()[_name] = _animated(_name)

# ---------------- new features: document scope, ask again, project save and restore
_base_sidebar, _base_turn, _base_ask = sidebar, run_turn, view_ask
_base_inspector, _base_session = view_inspector, view_session


def sidebar():
    ss = st.session_state
    if not ss.client and not ss.auto_tried and stored_key():
        ss.auto_tried = True
        connect(stored_key())
    with st.sidebar:
        if ss.client:
            st.selectbox("Model", ss.models, key="model")
        else:
            if not stored_key():
                st.text_input("Groq API key", type="password", key="key_input")
            st.button("Connect to Groq", type="primary", width="stretch",
                      on_click=lambda: connect(stored_key() or ss.get("key_input", "")))
            if ss.connect_error:
                st.error(ss.connect_error)
        process_uploads(st.file_uploader("Add documents", type=SUPPORTED_TYPES, accept_multiple_files=True,
                                         key=f"uploader_{ss.uploader_nonce}"))
        for kind, text in ss.ingest_log:
            {"ok": st.success, "error": st.error, "info": st.info}[kind](text)
        names = {d.doc_id: d.name for d in ss.docs}
        ss["scope"] = [i for i in ss.get("scope", []) if i in names]
        st.multiselect("Search only in", list(names), format_func=names.get, key="scope", placeholder="All documents")
        with st.expander("Search settings"):
            use = importlib.util.find_spec("sentence_transformers") is not None and st.checkbox(
                "Add semantic vectors", key="use_semantic")
            embedder = None
            if use:
                try:
                    embedder = load_embedder()
                except Exception as exc:
                    st.error(f"The embedding model could not be loaded ({exc.__class__.__name__}).")
            ss.index.set_embedder(embedder)
            options = [m for m in MODES if m != "semantic" or embedder is not None]
            if ss.get("mode") not in options:
                ss["mode"] = "hybrid"
            st.selectbox("Method", options, format_func=MODES.get, key="mode")
            st.slider("Passages to retrieve", 1, 10, 5, key="top_k")
            st.slider("Diversity", 0.0, 1.0, 0.2, 0.05, key="diversity")
            st.toggle("Rewrite follow-up questions", value=True, key="rewrite")
        with st.expander("Answer settings"):
            st.selectbox("Answer style", list(STYLES), index=1, key="style")
            st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="temperature")
            st.slider("Maximum answer length (tokens)", 256, 4096, 1024, 128, key="max_tokens")
        with st.expander("Ingestion settings"):
            st.slider("Passage size (characters)", 300, 2000, 900, 50, key="chunk_size")
            st.slider("Overlap (characters)", 0, 400, 150, 25, key="overlap")
        st.button("Clear conversation", on_click=clear_conversation, width="stretch", disabled=not ss.messages)
        if ss.client:
            st.button("Disconnect", on_click=disconnect, type="tertiary")
    keys = ("mode", "diversity", "rewrite", "style", "temperature", "max_tokens")
    return {**{k: ss[k] for k in keys}, "k": ss["top_k"]}


def _scoped(fn, *args):
    ss = st.session_state
    if not ss.get("scope"):
        return fn(*args)
    full = ss.index
    part = HybridIndex()
    part.add([c for c in full.chunks if c.doc_id in ss["scope"]])
    part.set_embedder(full._embedder)
    ss.index = part
    try:
        return fn(*args)
    finally:
        ss.index = full


def run_turn(*args):
    return _scoped(_base_turn, *args)


def view_inspector(*args):
    return _scoped(_base_inspector, *args)


def ask_again():
    ss = st.session_state
    last = max(i for i, m in enumerate(ss.messages) if m["role"] == "user")
    ss.queued = ss.messages[last]["content"]
    ss.messages = ss.messages[:last]
    ss.selected = None


def view_ask(settings):
    _base_ask(settings)
    ss = st.session_state
    if ss.messages and ss.client and ss.index.chunks:
        st.button("Ask the last question again", on_click=ask_again,
                  help="Replaces the last answer, using the current settings and document selection.")


def project_json():
    ss = st.session_state
    docs = [{"name": d.name, "kind": d.kind, "segments": d.segments} for d in ss.docs]
    return json.dumps({"documents": docs, "messages": ss.messages}, default=str)


def open_project():
    ss = st.session_state
    try:
        data = json.loads(ss["project_file"].getvalue())
        docs = [make_document(d["name"], d["kind"], d["segments"]) for d in data["documents"]]
        messages = data["messages"]
        if not all("role" in m and "content" in m for m in messages):
            raise ValueError
    except Exception:
        ss.project_note = "That file is not a Meridian project. Nothing was changed."
        return
    remove_all()
    for doc in docs:
        ingest_document(doc)
    ss.messages, ss.selected, ss.probe, ss["scope"] = messages, None, None, []
    ss.project_note = f"Project opened with {len(docs)} documents."


def view_session():
    ss = st.session_state
    st.markdown("#### Project")
    st.caption("Save your documents and conversation to a file, then open it later to carry on.")
    st.download_button("Save project", project_json(), "meridian_project.json", "application/json",
                       disabled=not ss.docs and not ss.messages)
    st.file_uploader("Open a saved project (replaces what is here now)", type=["json"], key="project_file")
    st.button("Open project", on_click=open_project, disabled=ss.get("project_file") is None)
    if ss.get("project_note"):
        st.info(ss.pop("project_note"))
    _base_session()


main()
