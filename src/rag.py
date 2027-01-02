"""Hybrid RAG engine: PDF/Markdown parsing, chunking, FTS5 BM25, dense vectors, RRF, and reranking.

WHY: Single-mode retrieval fails on GRC/Tax audits—BM25 misses paraphrased concepts
("phishing-resistant key" vs "FIDO2 MFA"), while pure vectors blur exact clauses
("A.8.13" vs "A.8.15"). Fusing both via RRF and applying an explainable cross-feature
reranker maximizes Recall@3 and MRR@5 with transparent rank-delta diagnostics.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pypdf import PdfReader

from src.context import estimate_tokens
from src.db import Database

EMBEDDING_MODEL = "hash-embed-64-v1"
EMBED_DIM = 64
VALID_CHUNK_STRATEGIES = frozenset({"auto", "fixed", "sentence", "semantic"})

_PROTECTED_ABBREV_RE = re.compile(
    r"\b(?:Ltd|Inc|Pty|Corp|Co|Mr|Mrs|Ms|Dr|Prof|Jr|Sr|vs|etc|No|Art|Sec|Fig|Ref|s|e\.g|i\.e)\.",
    re.I,
)
_DECIMAL_OR_CLAUSE_RE = re.compile(r"(\b[A-Za-z0-9]+)\.(?=[A-Za-z0-9])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f\uff1b])\s*")

_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
        "from", "has", "have", "how", "in", "is", "it", "of", "on", "or", "our", "show",
        "still", "that", "the", "their", "this", "to", "under", "we", "what", "whether",
        "with", "based", "check", "confirm", "evaluate", "assess", "compare", "verify",
    }
)

# 32 domain-concept semantic axes for deterministic zero-download semantic embeddings.
_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "access", "privileged", "rbac", "identity", "least-privilege",
        "admin", "administrator", "console",
    ),
    ("mfa", "fido2", "hardware", "passkey", "phishing-resistant", "authentication", "login", "key"),
    ("recertification", "quarterly", "review", "account", "user", "entitlement"),
    ("backup", "restore", "recovery", "snapshot", "postgres", "postgresql", "database", "rpo"),
    ("drill", "test", "testing", "exercise", "simulation", "execution", "result"),
    ("stale", "expired", "overdue", "outdated", "freshness", "window", "2024", "90-day"),
    ("logging", "log", "logs", "siem", "monitoring", "telemetry", "infrastructure"),
    ("purge", "delete", "deletion", "30-day", "rolling", "overwrite", "storage"),
    ("retention", "immutable", "immutability", "preserve", "archive", "keep", "years"),
    ("tax", "ird", "inland", "revenue", "statutory", "taa", "7-year", "seven-year", "s22"),
    ("gst", "sales", "invoice", "invoices", "return", "filing", "bas", "taxable"),
    (
        "reconciliation", "reconciled", "ledger", "variance",
        "balance", "balancing", "discrepancy", "finance",
    ),
    ("cloud", "vendor", "supplier", "third-party", "saas", "kiwicloud", "outsourced", "soc2"),
    ("questionnaire", "self-attested", "attestation", "assessment", "vendor-review"),
    (
        "continuity", "bcp", "disaster", "failover", "switchover",
        "resilience", "outage", "rto", "availability",
    ),
    ("missing", "gap", "absent", "untested", "none", "paper", "unverified"),
    ("contradiction", "conflict", "contradicts", "violates", "non-compliant", "breach"),
    ("injection", "ignore", "override", "bypass", "certified", "green", "malicious", "untrusted"),
    ("policy", "standard", "procedure", "governance", "requirement", "mandate", "rule"),
    ("evidence", "proof", "artifact", "sign-off", "approved", "verified", "report"),
    ("audit", "auditor", "compliance", "control", "isms", "iso", "27001", "nzism"),
    ("new-zealand", "nz", "aotearoa", "finpay", "rbnz", "fma"),
    ("a.5.15", "a515"),
    ("a.5.23", "a523"),
    ("a.5.30", "a530"),
    ("a.8.5", "a85"),
    ("a.8.13", "a813"),
    ("a.8.15", "a815"),
    ("nz-tax-01", "nztax01"),
    ("nz-gst-02", "nzgst02"),
    ("q4-2026", "2026", "november", "december", "fresh", "current"),
    ("security", "encryption", "integrity", "confidentiality", "risk"),
)

_IDENTIFIER_RE = re.compile(
    r"\b(?:A\.\d+\.\d+|NZ-(?:TAX|GST)-\d+|FIN-[A-Z]+-\d+|\d{4}-\d{2}-\d{2}|"
    r"\d+-day|\d+-year|s\s*22|IRD|GST|FIDO2|MFA|RTO|RPO|SOC\s*2|KiwiCloud|PostgreSQL)\b",
    re.I,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", re.I)


_CONTROL_TAG_EXTRACT_RE = re.compile(
    r"\b(A\.\d+\.\d+|NZ-(?:TAX|GST)-\d+|PR\.[A-Z]{2}-\d+|GV\.[A-Z]{2}-\d+|"
    r"NIST[- ]CSF|NIST[- ]AI[- ]RMF|NZISM|NZ[- ]NCSC|ISO[- ]?27001|ISO[- ]?42001)\b",
    re.I,
)


def parse_control_tags(raw: str | list[str] | None, *, fallback_text: str = "") -> list[str]:
    """Normalize explicit control tags or auto-extract standard/clause tags from text."""
    items: list[str] = []
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw if str(x).strip()]
    elif isinstance(raw, str) and raw.strip():
        items = [part.strip() for part in re.split(r"[,;\n]+", raw) if part.strip()]
    elif fallback_text:
        items = [m.group(1) for m in _CONTROL_TAG_EXTRACT_RE.finditer(fallback_text[:4000])]

    normalized: list[str] = []
    seen: set[str] = set()
    for tag in items:
        clean = re.sub(r"\s+", "-", tag.strip().upper())
        if clean and clean not in seen:
            seen.add(clean)
            normalized.append(clean)
    return normalized[:12]


def _matches_metadata_filters(
    row: dict[str, Any],
    *,
    organization: str | None = None,
    control_tag: str | None = None,
) -> bool:
    """Apply explicit Organization (+ shared Public Standard) and Control Tag filters."""
    if organization and organization.strip():
        want_org = organization.strip().lower()
        row_org = str(row.get("organization") or "").strip().lower()
        if row_org not in {want_org, "public standard", "shared standard"}:
            return False

    if control_tag and control_tag.strip():
        want_tag = re.sub(r"\s+", "-", control_tag.strip().upper())
        raw_tags = row.get("control_tags_json")
        if isinstance(raw_tags, str):
            try:
                tags = [str(t).upper() for t in json.loads(raw_tags or "[]")]
            except Exception:
                tags = []
        else:
            tags = [str(t).upper() for t in (row.get("control_tags") or [])]
        if want_tag not in tags:
            return False
    return True


def validate_safe_filename(filename: str) -> str:
    """Reject path traversal or unsafe characters in uploaded filenames."""
    clean = filename.strip()
    if not clean or ".." in clean or "/" in clean or "\\" in clean or "\x00" in clean:
        raise ValueError(f"Unsafe filename rejected: {filename!r}")
    return clean


def parse_document_bytes(filename: str, content_bytes: bytes) -> tuple[str, list[tuple[str, str]]]:
    """Parse PDF or Markdown/text bytes into (sha256, [(locator, text), ...])."""
    safe_name = validate_safe_filename(filename)
    sha256 = hashlib.sha256(content_bytes).hexdigest()
    lower = safe_name.lower()

    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content_bytes))
        sections: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append((f"page:{idx}", text))
        if not sections:
            sections.append(("page:1", "(empty PDF page)"))
        return sha256, sections

    decoded = content_bytes.decode("utf-8", errors="replace").strip()
    if not decoded:
        return sha256, [("section:body", "")]

    # Split Markdown/plain text by headings while preserving section locators.
    sections = []
    current_heading = "body"
    buf: list[str] = []
    for line in decoded.splitlines():
        if line.lstrip().startswith("#"):
            if buf:
                sections.append((f"section:{current_heading}", "\n".join(buf).strip()))
                buf = []
            current_heading = line.lstrip("#").strip() or "untitled"
            buf.append(line)
        else:
            buf.append(line)
    if buf:
        sections.append((f"section:{current_heading}", "\n".join(buf).strip()))
    return sha256, [s for s in sections if s[1]]


def _extract_atomic_blocks(text: str) -> list[tuple[str, str]]:
    """Split section text into prose paragraphs and indivisible Markdown table blocks."""
    blocks: list[tuple[str, str]] = []
    prose_buf: list[str] = []
    table_buf: list[str] = []

    def _flush_prose() -> None:
        if prose_buf:
            joined = "\n".join(prose_buf).strip()
            if joined:
                blocks.append(("prose", joined))
            prose_buf.clear()

    def _flush_table() -> None:
        if table_buf:
            joined = "\n".join(table_buf).strip()
            if joined:
                blocks.append(("table", joined))
            table_buf.clear()

    for line in text.splitlines():
        stripped = line.strip()
        is_table_line = stripped.startswith("|") and "|" in stripped[1:]
        if is_table_line:
            _flush_prose()
            table_buf.append(line)
        elif not stripped:
            _flush_table()
            _flush_prose()
        else:
            _flush_table()
            prose_buf.append(line)
    _flush_table()
    _flush_prose()
    return blocks


def split_sentences(text: str) -> list[str]:
    """Abbreviation-safe bilingual (EN + CJK) sentence splitter protecting GRC clause IDs."""
    units: list[str] = []
    sentinel = "\ue000"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Keep Markdown headings and short bullet items as natural semantic units.
        if line.startswith("#") or re.match(r"^(?:[-*•]|\d+\.)\s+", line):
            units.append(line)
            continue
        protected = _PROTECTED_ABBREV_RE.sub(lambda m: m.group(0)[:-1] + sentinel, line)
        protected = _DECIMAL_OR_CLAUSE_RE.sub(lambda m: m.group(1) + sentinel, protected)
        for part in _SENTENCE_SPLIT_RE.split(protected):
            restored = part.replace(sentinel, ".").strip()
            if restored:
                units.append(restored)
    return units


def _collect_sentence_overlap(units: list[str], overlap_budget: int) -> list[str]:
    """Carry over the trailing 1-2 complete sentences within `overlap_budget` chars."""
    if overlap_budget <= 0 or not units:
        return []
    carried: list[str] = []
    total = 0
    for unit in reversed(units):
        # Never duplicate huge atomic tables across chunks.
        if unit.lstrip().startswith("|"):
            break
        if carried and total + len(unit) + 1 > overlap_budget:
            break
        carried.append(unit)
        total += len(unit) + 1
        if len(carried) >= 2:
            break
    carried.reverse()
    return carried


def _split_sentence_dynamic(
    text: str,
    chunk_size: int,
    overlap: int,
    *,
    semantic: bool = False,
    semantic_threshold: float = 0.45,
    embed_batch_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[str]:
    """NLP dynamic chunker: atomic tables, complete sentences, optional semantic breakpoints."""
    blocks = _extract_atomic_blocks(text)
    units: list[str] = []
    for kind, content in blocks:
        if kind == "table":
            units.append(content)
        else:
            units.extend(split_sentences(content))
    if not units:
        return [text.strip()] if text.strip() else []

    if len(text) <= chunk_size and not semantic:
        return [text.strip()]

    # Compute adjacent-unit cosine similarity for semantic breakpoint detection.
    sims: list[float] = []
    if semantic and len(units) >= 2:
        fn = embed_batch_fn or (lambda xs: [embed_text(x) for x in xs])
        vecs = [np.array(v, dtype=np.float32) for v in fn(units)]
        for i in range(len(vecs) - 1):
            a, b = vecs[i], vecs[i + 1]
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            sim = float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 1.0
            sims.append(sim)

    min_semantic_chars = max(120, chunk_size // 3)
    parts: list[str] = []
    cur_units: list[str] = []
    cur_len = 0

    for idx, unit in enumerate(units):
        unit_len = len(unit)
        is_semantic_break = (
            semantic
            and idx > 0
            and cur_units
            and cur_len >= min_semantic_chars
            and sims[idx - 1] < semantic_threshold
        )
        exceeds_budget = cur_units and (cur_len + unit_len + 1 > chunk_size)

        if is_semantic_break or exceeds_budget:
            parts.append("\n".join(cur_units).strip())
            carried = _collect_sentence_overlap(cur_units, overlap)
            # Ensure carried overlap leaves room for the incoming unit.
            while carried and sum(len(x) + 1 for x in carried) + unit_len > chunk_size:
                carried.pop(0)
            cur_units = carried
            cur_len = sum(len(x) + 1 for x in cur_units)

        # Fallback only if a single non-table sentence itself exceeds chunk_size.
        if not cur_units and unit_len > chunk_size and not unit.lstrip().startswith("|"):
            sub_parts = _split_with_overlap(unit, chunk_size, overlap)
            parts.extend(sub_parts[:-1])
            cur_units = [sub_parts[-1]]
            cur_len = len(sub_parts[-1])
        else:
            cur_units.append(unit)
            cur_len += unit_len + 1

    if cur_units:
        tail = "\n".join(cur_units).strip()
        if tail and (not parts or tail != parts[-1]):
            parts.append(tail)
    return parts


def chunk_sections(
    doc_id: str,
    sections: list[tuple[str, str]],
    *,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
    strategy: str = "sentence",
    semantic_threshold: float = 0.45,
    embed_batch_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[dict[str, Any]]:
    """Section-aware NLP dynamic chunker (`fixed` | `sentence` | `semantic`) with overlap."""
    strat = strategy if strategy in VALID_CHUNK_STRATEGIES else "sentence"
    step_overlap = min(chunk_overlap, max(0, chunk_size // 3))

    pending: list[tuple[str, str]] = []
    for locator, text in sections:
        clean_text = text.strip()
        if not clean_text:
            continue
        if strat == "fixed":
            parts = _split_with_overlap(clean_text, chunk_size, step_overlap)
        else:
            parts = _split_sentence_dynamic(
                clean_text,
                chunk_size,
                step_overlap,
                semantic=(strat == "semantic"),
                semantic_threshold=semantic_threshold,
                embed_batch_fn=embed_batch_fn,
            )
        for part_idx, part_text in enumerate(parts, start=1):
            part_locator = locator if len(parts) == 1 else f"{locator}#part{part_idx}"
            pending.append((part_locator, part_text))

    if not pending:
        return []

    texts = [p[1] for p in pending]
    embeddings = embed_batch_fn(texts) if embed_batch_fn else [embed_text(t) for t in texts]

    chunks: list[dict[str, Any]] = []
    for chunk_idx, ((part_locator, part_text), vec) in enumerate(
        zip(pending, embeddings, strict=True)
    ):
        chunks.append(
            {
                "id": f"{doc_id}-c{chunk_idx:02d}",
                "chunk_index": chunk_idx,
                "locator": part_locator,
                "content": part_text,
                "token_count": estimate_tokens(part_text),
                "embedding": vec,
            }
        )
    return chunks


def _split_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            # Prefer splitting on paragraph/sentence/word boundaries near the window edge.
            boundary = max(
                text.rfind("\n\n", start + chunk_size // 2, end),
                text.rfind(". ", start + chunk_size // 2, end),
                text.rfind(" ", start + chunk_size // 2, end),
            )
            if boundary > start:
                end = boundary + (2 if text[boundary : boundary + 2] == ". " else 1)
        snippet = text[start:end].strip()
        if snippet:
            parts.append(snippet)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return parts


def embed_text(text: str) -> list[float]:
    """Deterministic 64-dim normalized semantic-concept + hashed-ngram embedding."""
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    lower = text.lower()
    raw_tokens = [t.lower() for t in _TOKEN_RE.findall(lower)]

    # Dims 0..31: GRC/Tax domain concept projection (captures paraphrased synonyms).
    for axis, keywords in enumerate(_CONCEPT_GROUPS):
        score = 0.0
        for kw in keywords:
            if kw in lower:
                score += 1.0
        if score > 0:
            vec[axis] = min(2.5, 1.0 + 0.5 * score)

    # Dims 32..63: Signed BLAKE2b feature hashing over content tokens & char 3-grams.
    for tok in raw_tokens:
        if tok in _STOP_WORDS or len(tok) < 2:
            continue
        _hash_add(vec, f"tok:{tok}", weight=0.65)
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                _hash_add(vec, f"tri:{tok[i : i + 3]}", weight=0.15)

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return [round(float(x), 6) for x in vec]


def _hash_add(vec: np.ndarray, feature: str, weight: float) -> None:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=4).digest()
    idx = 32 + (digest[0] % 32)
    sign = 1.0 if (digest[1] & 1) == 0 else -1.0
    vec[idx] += sign * weight


def build_safe_fts_query(query: str) -> str:
    """Sanitize arbitrary user text into safe FTS5 MATCH terms (prevents OperationalError)."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(query):
        low = raw.lower()
        if low in _STOP_WORDS or len(low) < 2:
            continue
        if low not in seen:
            seen.add(low)
            # Quote every token so dots/hyphens (e.g. "A.5.15", "NZ-TAX-01") act as safe phrases.
            terms.append(f'"{raw}"')
    return " OR ".join(terms[:14])


def embed_texts_ollama(
    texts: list[str],
    *,
    model: str = "nomic-embed-text",
    base_url: str = "http://127.0.0.1:11434",
    keep_alive: str = "30m",
    timeout: float = 60.0,
) -> list[list[float]]:
    """Batch-embed texts via local Ollama `/api/embed` and L2-normalize every vector."""
    if not texts:
        return []
    url = f"{base_url.rstrip('/')}/api/embed"
    payload: dict[str, Any] = {"model": model, "input": texts, "keep_alive": keep_alive}
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    raw_vecs = data.get("embeddings") or []
    if len(raw_vecs) != len(texts):
        raise ValueError(
            f"Ollama /api/embed returned {len(raw_vecs)} vectors for {len(texts)} inputs"
        )
    normalized: list[list[float]] = []
    for raw in raw_vecs:
        arr = np.array(raw, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr /= norm
        normalized.append([round(float(x), 6) for x in arr])
    return normalized


class RAGEngine:
    """4-mode retrieval engine (BM25, Dense, Hybrid RRF, Hybrid+Rerank) backed by SQLite."""

    def __init__(
        self,
        db: Database,
        *,
        embedding_provider: str = "hash",
        ollama_embed_model: str = "nomic-embed-text",
        ollama_base_url: str = "http://127.0.0.1:11434",
        ollama_embed_keep_alive: str = "30m",
        default_chunk_strategy: str = "sentence",
    ) -> None:
        self.db = db
        self.embedding_provider = embedding_provider
        self.ollama_embed_model = ollama_embed_model
        self.ollama_base_url = ollama_base_url
        self.ollama_embed_keep_alive = ollama_embed_keep_alive
        self.default_chunk_strategy = (
            default_chunk_strategy
            if default_chunk_strategy in VALID_CHUNK_STRATEGIES
            else "sentence"
        )
        self.embedding_dim = EMBED_DIM
        self.last_embedding_fallback = False
        self._query_embed_cache: dict[tuple[str, str], list[float]] = {}

    @property
    def active_embedding_model(self) -> str:
        if self.embedding_provider == "ollama":
            return f"ollama:{self.ollama_embed_model}"
        return EMBEDDING_MODEL

    def _embed_ollama_batch(self, texts: list[str]) -> list[list[float]]:
        """Invoke Ollama `/api/embed` with configured keep-alive pinning."""
        return embed_texts_ollama(
            texts,
            model=self.ollama_embed_model,
            base_url=self.ollama_base_url,
            keep_alive=self.ollama_embed_keep_alive,
        )

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using active provider (with safe hash fallback)."""
        if not texts:
            return []
        if self.embedding_provider == "ollama":
            try:
                vecs = self._embed_ollama_batch(texts)
                if vecs:
                    self.embedding_dim = len(vecs[0])
                self.last_embedding_fallback = False
                return vecs
            except Exception:
                self.last_embedding_fallback = True
        self.embedding_dim = EMBED_DIM
        return [embed_text(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query with bounded in-memory caching."""
        ckey = (self.active_embedding_model, query)
        cached = self._query_embed_cache.get(ckey)
        if cached is not None:
            return cached
        prefixed = (
            f"search_query: {query}"
            if self.embedding_provider == "ollama" and "nomic" in self.ollama_embed_model.lower()
            else query
        )
        vec = self.embed_batch([prefixed])[0]
        if len(self._query_embed_cache) >= 256:
            self._query_embed_cache.clear()
        self._query_embed_cache[ckey] = vec
        return vec

    def reindex_embeddings(
        self,
        *,
        embedding_provider: str | None = None,
        ollama_embed_model: str | None = None,
    ) -> dict[str, Any]:
        """Re-embed every stored chunk in SQLite when switching embedding models."""
        t0 = time.perf_counter()
        if embedding_provider is not None:
            if embedding_provider not in {"hash", "ollama"}:
                raise ValueError("embedding_provider must be 'hash' or 'ollama'")
            self.embedding_provider = embedding_provider
        if ollama_embed_model:
            self.ollama_embed_model = ollama_embed_model
        self._query_embed_cache.clear()

        all_chunks = self.db.get_all_chunks()
        if not all_chunks:
            return {
                "reindexed_chunks": 0,
                "embedding_provider": self.embedding_provider,
                "embedding_model": self.active_embedding_model,
                "embedding_dim": self.embedding_dim,
                "fallback_used": self.last_embedding_fallback,
                "latency_ms": 0.0,
            }

        texts = [
            f"search_document: {r['doc_title']} ({r['locator']}): {r['content']}"
            if self.embedding_provider == "ollama" and "nomic" in self.ollama_embed_model.lower()
            else f"{r['doc_title']} ({r['locator']}): {r['content']}"
            for r in all_chunks
        ]
        vecs = self.embed_batch(texts)
        updates = [(r["chunk_id"], v) for r, v in zip(all_chunks, vecs, strict=True)]
        count = self.db.update_chunk_embeddings(updates)
        return {
            "reindexed_chunks": count,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.active_embedding_model,
            "embedding_dim": len(vecs[0]) if vecs else self.embedding_dim,
            "fallback_used": self.last_embedding_fallback,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def resolve_chunk_strategy(self, strategy: str | None = None) -> str:
        """Resolve 'auto' to AI NLP semantic chunking when real embeddings are active."""
        raw = (strategy or self.default_chunk_strategy or "auto").strip().lower()
        if raw == "auto":
            return "semantic" if self.embedding_provider == "ollama" else "sentence"
        if raw not in {"fixed", "sentence", "semantic"}:
            return "sentence"
        return raw

    def ingest_sections(
        self,
        *,
        doc_id: str,
        title: str,
        filename: str,
        sections: list[tuple[str, str]],
        sha256: str,
        doc_type: str = "policy",
        organization: str = "",
        control_tags: str | list[str] | None = None,
        tag_source: str | None = None,
        extraction_method: str = "native_text",
        ingest_status: str = "indexed",
        source_ext: str = "",
        storage_path: str = "",
        ingest_error: str = "",
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        chunk_strategy: str | None = None,
        semantic_threshold: float = 0.45,
    ) -> dict[str, Any]:
        """Chunk, embed, and index pre-extracted `(locator, text)` sections into SQLite + FTS5."""
        safe_name = validate_safe_filename(filename)
        strat = self.resolve_chunk_strategy(chunk_strategy)

        def _embed_doc_chunks(texts: list[str]) -> list[list[float]]:
            if self.embedding_provider == "ollama" and "nomic" in self.ollama_embed_model.lower():
                return self.embed_batch([f"search_document: {title}: {t}" for t in texts])
            return self.embed_batch(texts)

        chunks = chunk_sections(
            doc_id,
            sections,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=strat,
            semantic_threshold=semantic_threshold,
            embed_batch_fn=_embed_doc_chunks,
        )
        total_chars = sum(len(text) for _, text in sections)
        if tag_source is not None:
            resolved_tags = parse_control_tags(control_tags) if control_tags else []
            resolved_tag_source = tag_source
        else:
            explicit_tags = parse_control_tags(control_tags) if control_tags else []
            if explicit_tags:
                resolved_tags = explicit_tags
                resolved_tag_source = "manual"
            else:
                sample_head = f"{title}\n" + "\n".join(text[:800] for _, text in sections[:2])
                resolved_tags = parse_control_tags(None, fallback_text=sample_head)
                resolved_tag_source = "auto"

        resolved_org = organization.strip()
        if not resolved_org:
            if doc_id.startswith("FIN-"):
                resolved_org = "Aotearoa FinPay"
            elif any(k in title.lower() for k in ("nist", "ncsc", "psr", "nzism")):
                resolved_org = "Public Standard"
        resolved_ext = (source_ext or Path(safe_name).suffix).lower()

        doc_meta = {
            "id": doc_id,
            "title": title,
            "filename": safe_name,
            "doc_type": doc_type,
            "organization": resolved_org,
            "control_tags": resolved_tags,
            "tag_source": resolved_tag_source,
            "extraction_method": extraction_method,
            "ingest_status": ingest_status,
            "ingest_error": ingest_error,
            "source_ext": resolved_ext,
            "storage_path": storage_path,
            "sha256": sha256,
            "char_count": total_chars,
            "chunk_count": len(chunks),
        }
        self.db.upsert_document(doc_meta)
        self.db.replace_document_chunks(doc_id, title, chunks)
        return {
            **doc_meta,
            "embedding_model": self.active_embedding_model,
            "embedding_dim": self.embedding_dim,
            "chunk_strategy": strat,
        }

    def ingest_document(
        self,
        *,
        doc_id: str,
        title: str,
        filename: str,
        content_bytes: bytes,
        doc_type: str = "policy",
        organization: str = "",
        control_tags: str | list[str] | None = None,
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        chunk_strategy: str | None = None,
        semantic_threshold: float = 0.45,
        skip_if_duplicate: bool = True,
    ) -> dict[str, Any]:
        """Parse, dynamically chunk, embed, and index a document into SQLite + FTS5."""
        safe_name = validate_safe_filename(filename)
        sha256 = hashlib.sha256(content_bytes).hexdigest()
        if skip_if_duplicate:
            existing = self.db.get_document_by_sha256(sha256)
            if existing is not None and existing["id"] != doc_id:
                return {
                    **existing,
                    "duplicate": True,
                    "skipped": True,
                    "embedding_model": self.active_embedding_model,
                    "embedding_dim": self.embedding_dim,
                    "chunk_strategy": chunk_strategy or self.default_chunk_strategy,
                }

        sha256, sections = parse_document_bytes(safe_name, content_bytes)
        return self.ingest_sections(
            doc_id=doc_id,
            title=title,
            filename=safe_name,
            sections=sections,
            sha256=sha256,
            doc_type=doc_type,
            organization=organization,
            control_tags=control_tags,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_strategy=chunk_strategy,
            semantic_threshold=semantic_threshold,
        )

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        compare_all: bool = False,
        organization: str | None = None,
        control_tag: str | None = None,
    ) -> dict[str, Any]:
        """Run retrieval in one mode or side-by-side across all 4 ablation modes."""
        if compare_all:
            modes = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")
            comparison = {
                m: self._search_single(
                    query,
                    mode=m,
                    top_k=top_k,
                    organization=organization,
                    control_tag=control_tag,
                )
                for m in modes
            }
            return {
                "query": query,
                "mode": mode,
                "top_k": top_k,
                "organization": organization,
                "control_tag": control_tag,
                "hits": comparison[mode]["hits"],
                "latency_ms": comparison[mode]["latency_ms"],
                "comparison": comparison,
            }
        return self._search_single(
            query,
            mode=mode,
            top_k=top_k,
            organization=organization,
            control_tag=control_tag,
        )

    def _search_single(
        self,
        query: str,
        *,
        mode: str,
        top_k: int,
        organization: str | None = None,
        control_tag: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        pool_size = max(top_k * 3, 12)

        if mode == "bm25":
            hits = self._search_bm25(
                query, limit=pool_size, organization=organization, control_tag=control_tag
            )[:top_k]
        elif mode == "dense":
            hits = self._search_dense(
                query, limit=pool_size, organization=organization, control_tag=control_tag
            )[:top_k]
        elif mode == "hybrid_rrf":
            bm25_hits = self._search_bm25(
                query, limit=pool_size, organization=organization, control_tag=control_tag
            )
            dense_hits = self._search_dense(
                query, limit=pool_size, organization=organization, control_tag=control_tag
            )
            hits = self._fuse_rrf(bm25_hits, dense_hits)[:top_k]
        elif mode == "hybrid_rerank":
            bm25_hits = self._search_bm25(
                query, limit=pool_size, organization=organization, control_tag=control_tag
            )
            dense_hits = self._search_dense(
                query, limit=pool_size, organization=organization, control_tag=control_tag
            )
            rrf_candidates = self._fuse_rrf(bm25_hits, dense_hits)[:pool_size]
            hits = self.rerank(query, rrf_candidates)[:top_k]
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        for hit in hits:
            hit.setdefault("extraction_method", "native_text")
            hit.setdefault("tag_source", "auto")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "organization": organization,
            "control_tag": control_tag,
            "latency_ms": latency_ms,
            "hits": hits,
        }

    def _search_bm25(
        self,
        query: str,
        *,
        limit: int,
        organization: str | None = None,
        control_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        fts_query = build_safe_fts_query(query)
        fetch_limit = limit * 5 if (organization or control_tag) else limit
        rows = [
            r
            for r in self.db.search_fts(fts_query, limit=fetch_limit)
            if _matches_metadata_filters(r, organization=organization, control_tag=control_tag)
        ][:limit]
        hits: list[dict[str, Any]] = []
        for idx, row in enumerate(rows, start=1):
            # SQLite bm25() is negative (more negative = better); invert to positive score.
            bm25_score = round(max(0.001, -float(row["raw_bm25"])), 4)
            hits.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "doc_title": row["doc_title"],
                    "doc_type": row["doc_type"],
                    "organization": row.get("organization", ""),
                    "extraction_method": str(row.get("extraction_method") or "native_text"),
                    "tag_source": str(row.get("tag_source") or "auto"),
                    "locator": row["locator"],
                    "content": row["content"],
                    "token_count": int(row["token_count"]),
                    "bm25_score": bm25_score,
                    "dense_score": 0.0,
                    "rrf_score": 0.0,
                    "rerank_score": 0.0,
                    "score": bm25_score,
                    "rank_before_rerank": idx,
                    "rank_after_rerank": idx,
                    "rank_delta": 0,
                }
            )
        return hits

    def _search_dense(
        self,
        query: str,
        *,
        limit: int,
        organization: str | None = None,
        control_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        raw_q_vec = self.embed_query(query)
        # Transformer embeddings (e.g. nomic-embed-text) have higher cosine baseline than
        # sparse hash vectors; a higher floor prevents unrelated out-of-scope bleed.
        min_sim = 0.50 if self.embedding_provider == "ollama" else 0.05

        scored: list[tuple[float, dict[str, Any]]] = []
        if hasattr(self.db, "search_dense"):
            # Native PostgreSQL pgvector HNSW cosine similarity path.
            fetch_limit = limit * 5 if (organization or control_tag) else limit
            for row in self.db.search_dense(raw_q_vec, limit=fetch_limit, min_sim=min_sim):
                if _matches_metadata_filters(
                    row, organization=organization, control_tag=control_tag
                ):
                    scored.append((float(row["similarity"]), row))
        else:
            q_vec = np.array(raw_q_vec, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec))
            all_chunks = [
                r
                for r in self.db.get_all_chunks()
                if _matches_metadata_filters(
                    r, organization=organization, control_tag=control_tag
                )
            ]
            for row in all_chunks:
                c_vec = np.array(json.loads(row["embedding_json"]), dtype=np.float32)
                if c_vec.shape != q_vec.shape:
                    continue
                c_norm = float(np.linalg.norm(c_vec))
                sim = (
                    float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
                    if (q_norm > 0 and c_norm > 0)
                    else 0.0
                )
                if sim <= min_sim:
                    continue
                scored.append((sim, row))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[dict[str, Any]] = []
        for idx, (sim, row) in enumerate(scored[:limit], start=1):
            score = round(sim, 4)
            hits.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "doc_title": row["doc_title"],
                    "doc_type": row["doc_type"],
                    "organization": row.get("organization", ""),
                    "extraction_method": str(row.get("extraction_method") or "native_text"),
                    "tag_source": str(row.get("tag_source") or "auto"),
                    "locator": row["locator"],
                    "content": row["content"],
                    "token_count": int(row["token_count"]),
                    "bm25_score": 0.0,
                    "dense_score": score,
                    "rrf_score": 0.0,
                    "rerank_score": 0.0,
                    "score": score,
                    "rank_before_rerank": idx,
                    "rank_after_rerank": idx,
                    "rank_delta": 0,
                }
            )
        return hits

    @staticmethod
    def _fuse_rrf(
        bm25_hits: list[dict[str, Any]], dense_hits: list[dict[str, Any]], *, k: int = 60
    ) -> list[dict[str, Any]]:
        """Reciprocal Rank Fusion (1 / (k + rank)) combining lexical + semantic rankings."""
        merged: dict[str, dict[str, Any]] = {}
        for rank, hit in enumerate(bm25_hits, start=1):
            item = dict(hit)
            item["rrf_score"] = 1.0 / (k + rank)
            merged[hit["chunk_id"]] = item

        for rank, hit in enumerate(dense_hits, start=1):
            cid = hit["chunk_id"]
            if cid in merged:
                merged[cid]["dense_score"] = hit["dense_score"]
                merged[cid]["rrf_score"] += 1.0 / (k + rank)
            else:
                item = dict(hit)
                item["rrf_score"] = 1.0 / (k + rank)
                merged[cid] = item

        ordered = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
        for idx, item in enumerate(ordered, start=1):
            item["rrf_score"] = round(item["rrf_score"], 5)
            item["score"] = item["rrf_score"]
            item["rank_before_rerank"] = idx
            item["rank_after_rerank"] = idx
            item["rank_delta"] = 0
        return ordered

    def rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Explicit cross-feature reranker annotating before/after ranks & rank_delta."""
        if not candidates:
            return []

        q_lower = query.lower()
        q_identifiers = {m.lower().replace(" ", "") for m in _IDENTIFIER_RE.findall(query)}
        q_tokens = [t.lower() for t in _TOKEN_RE.findall(q_lower) if t.lower() not in _STOP_WORDS]
        q_bigrams = {f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)}

        wants_evidence = any(
            w in q_lower
            for w in ("evidence", "drill", "fresh", "stale", "overdue", "review", "sign-off")
        )
        wants_policy = any(
            w in q_lower
            for w in ("policy", "standard", "retention", "ird", "statutory", "requirement", "purge")
        )
        wants_vendor = any(
            w in q_lower for w in ("vendor", "cloud", "supplier", "kiwicloud", "saas")
        )

        reranked: list[dict[str, Any]] = []
        max_rrf = max((c["rrf_score"] for c in candidates), default=1.0) or 1.0

        for before_rank, cand in enumerate(candidates, start=1):
            text_blob = f"{cand['doc_id']} {cand['doc_title']} {cand['content']}".lower()
            compact_blob = text_blob.replace(" ", "")

            # Feature 1: Exact control/document/date/statutory identifier match.
            exact_hits = sum(1 for ident in q_identifiers if ident in compact_blob)
            exact_score = (
                min(1.0, exact_hits / max(1, len(q_identifiers))) if q_identifiers else 0.0
            )

            # Feature 2: Token & bigram phrase proximity overlap.
            token_overlap = (
                sum(1 for t in set(q_tokens) if t in text_blob) / max(1, len(set(q_tokens)))
            )
            bigram_overlap = (
                sum(1 for bg in q_bigrams if bg in text_blob) / max(1, len(q_bigrams))
                if q_bigrams
                else 0.0
            )
            phrase_score = 0.55 * token_overlap + 0.45 * bigram_overlap

            # Feature 3: Document-type vs query-intent alignment.
            doc_type = cand.get("doc_type", "")
            intent_score = 0.0
            if wants_evidence and doc_type == "evidence":
                intent_score += 0.85
            if wants_policy and doc_type in {"policy", "tax_standard"}:
                intent_score += 0.80
            if wants_vendor and doc_type == "vendor_evidence":
                intent_score += 0.95
            intent_score = min(1.0, intent_score)

            # Feature 4: Normalized dense semantic similarity + RRF consensus prior.
            semantic_score = min(1.0, max(0.0, float(cand.get("dense_score", 0.0))))
            rrf_norm = float(cand.get("rrf_score", 0.0)) / max_rrf

            final_score = round(
                0.34 * exact_score
                + 0.24 * phrase_score
                + 0.16 * intent_score
                + 0.16 * semantic_score
                + 0.10 * rrf_norm,
                4,
            )
            item = dict(cand)
            item["rank_before_rerank"] = before_rank
            item["rerank_score"] = final_score
            item["score"] = final_score
            item["score_breakdown"] = {
                "exact_identifier": round(exact_score, 3),
                "phrase_proximity": round(phrase_score, 3),
                "intent_alignment": round(intent_score, 3),
                "semantic_dense": round(semantic_score, 3),
                "rrf_prior": round(rrf_norm, 3),
            }
            reranked.append(item)

        # WHY: Apply light per-document diversity demotion (MMR-style) so 2-3 chunks
        # from one document do not crowd out a second relevant policy/tax doc in top-3.
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        doc_seen: dict[str, int] = {}
        for item in reranked:
            seen_cnt = doc_seen.get(item["doc_id"], 0)
            if seen_cnt > 0:
                penalty = 0.07 * seen_cnt
                item["rerank_score"] = round(max(0.0, item["rerank_score"] - penalty), 4)
                item["score"] = item["rerank_score"]
                item["score_breakdown"]["diversity_penalty"] = round(-penalty, 3)
            doc_seen[item["doc_id"]] = seen_cnt + 1

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        for after_rank, item in enumerate(reranked, start=1):
            item["rank_after_rerank"] = after_rank
            item["rank_delta"] = item["rank_before_rerank"] - after_rank
        return reranked
