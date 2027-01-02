"""Single-file SQLite + FTS5 persistence layer for AlphaShield GRC MVP.

WHY: One local SQLite database with WAL mode + real FTS5 BM25 indexing replaces
separate Postgres/Redis/Elasticsearch infrastructure for zero-ops local demos
while preserving true relational integrity, full-text BM25, and thread safety.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    organization TEXT NOT NULL DEFAULT '',
    control_tags_json TEXT NOT NULL DEFAULT '[]',
    tag_source TEXT NOT NULL DEFAULT 'auto',
    extraction_method TEXT NOT NULL DEFAULT 'native_text',
    ingest_status TEXT NOT NULL DEFAULT 'indexed',
    ingest_error TEXT NOT NULL DEFAULT '',
    source_ext TEXT NOT NULL DEFAULT '',
    storage_path TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    locator TEXT NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    embedding_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

-- Real SQLite FTS5 virtual table enabling genuine BM25 lexical ranking.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    doc_title,
    locator,
    content,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS controls (
    control_code TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    freshness_days INTEGER NOT NULL,
    jurisdiction TEXT NOT NULL,
    policy_requirement TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_decisions (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL DEFAULT '',
    payload_sha256 TEXT NOT NULL DEFAULT '',
    control_code TEXT NOT NULL,
    ai_proposed_posture TEXT NOT NULL DEFAULT '',
    posture TEXT NOT NULL,
    human_override INTEGER NOT NULL DEFAULT 0,
    action_required TEXT NOT NULL DEFAULT 'none_compliant',
    approved INTEGER NOT NULL,
    reviewer TEXT NOT NULL,
    note TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_threads (
    thread_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    control_code TEXT,
    query TEXT NOT NULL,
    interrupt_payload_json TEXT,
    result_json TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    query TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    total_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    parent_span_id TEXT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    metadata_json TEXT NOT NULL,
    started_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_spans_trace_id ON spans(trace_id);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    ablation_json TEXT NOT NULL,
    bad_cases_json TEXT NOT NULL,
    results_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS organization_profiles (
    org_name TEXT PRIMARY KEY,
    vision TEXT NOT NULL DEFAULT '',
    isms_scope TEXT NOT NULL DEFAULT '',
    industry TEXT NOT NULL DEFAULT '',
    jurisdiction TEXT NOT NULL DEFAULT '',
    risk_appetite TEXT NOT NULL DEFAULT '',
    key_assets TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_screenings (
    doc_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    organization TEXT NOT NULL DEFAULT '',
    traffic_light TEXT NOT NULL DEFAULT 'pending',
    screening_status TEXT NOT NULL DEFAULT 'pending',
    standards_version INTEGER NOT NULL DEFAULT 1,
    summary_reason TEXT NOT NULL DEFAULT '',
    objective_findings_json TEXT NOT NULL DEFAULT '[]',
    remediation_advice TEXT NOT NULL DEFAULT '',
    suggested_action TEXT NOT NULL DEFAULT 'further_review',
    mapped_controls_json TEXT NOT NULL DEFAULT '[]',
    referenced_standards_json TEXT NOT NULL DEFAULT '[]',
    model_used TEXT NOT NULL DEFAULT '',
    screened_at TEXT NOT NULL DEFAULT '',
    auditor_status TEXT NOT NULL DEFAULT 'pending',
    auditor_posture TEXT NOT NULL DEFAULT '',
    auditor_action TEXT NOT NULL DEFAULT '',
    auditor_note TEXT NOT NULL DEFAULT '',
    auditor_reviewer TEXT NOT NULL DEFAULT '',
    decision_id TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS system_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class Database:
    """Thread-safe SQLite repository with WAL concurrency and FTS5 BM25 support."""

    backend_name = "sqlite"
    vector_engine = "numpy-json"
    immutability_enforced = "app-layer"

    def __init__(self, sqlite_path: str = "data/alphashield_mvp.db") -> None:
        self.sqlite_path = sqlite_path
        if sqlite_path != ":memory:":
            Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(sqlite_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            if self.sqlite_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(SCHEMA_SQL)
            self._ensure_migrations()
            self._conn.commit()

    def _ensure_migrations(self) -> None:
        """Idempotently add v1.1/v1.2 columns & indexes on pre-existing SQLite databases."""
        doc_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "organization" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN organization TEXT NOT NULL DEFAULT ''"
            )
        if "control_tags_json" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN control_tags_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "tag_source" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN tag_source TEXT NOT NULL DEFAULT 'auto'"
            )
        if "extraction_method" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE documents "
                "ADD COLUMN extraction_method TEXT NOT NULL DEFAULT 'native_text'"
            )
        if "ingest_status" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN ingest_status TEXT NOT NULL DEFAULT 'indexed'"
            )
        if "ingest_error" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN ingest_error TEXT NOT NULL DEFAULT ''"
            )
        if "source_ext" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN source_ext TEXT NOT NULL DEFAULT ''"
            )
        if "storage_path" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE documents ADD COLUMN storage_path TEXT NOT NULL DEFAULT ''"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256)"
        )
        # Backfill seeded FinPay docs if organization is blank.
        self._conn.execute(
            "UPDATE documents SET organization = 'Aotearoa FinPay' "
            "WHERE id LIKE 'FIN-%' AND organization = ''"
        )

        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(audit_decisions)").fetchall()
        }
        if "checkpoint_id" not in cols:
            self._conn.execute(
                "ALTER TABLE audit_decisions ADD COLUMN checkpoint_id TEXT NOT NULL DEFAULT ''"
            )
        if "payload_sha256" not in cols:
            self._conn.execute(
                "ALTER TABLE audit_decisions ADD COLUMN payload_sha256 TEXT NOT NULL DEFAULT ''"
            )
        if "ai_proposed_posture" not in cols:
            self._conn.execute(
                "ALTER TABLE audit_decisions "
                "ADD COLUMN ai_proposed_posture TEXT NOT NULL DEFAULT ''"
            )
        if "human_override" not in cols:
            self._conn.execute(
                "ALTER TABLE audit_decisions ADD COLUMN human_override INTEGER NOT NULL DEFAULT 0"
            )
        if "action_required" not in cols:
            self._conn.execute(
                "ALTER TABLE audit_decisions "
                "ADD COLUMN action_required TEXT NOT NULL DEFAULT 'none_compliant'"
            )
        self._conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_audit_decisions_thread_checkpoint
            ON audit_decisions(thread_id, checkpoint_id)
            WHERE checkpoint_id != ''
            """
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Documents & Chunks -------------------------------------------------

    def count_documents(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
            return int(row["cnt"]) if row else 0

    def upsert_document(self, doc: dict[str, Any]) -> None:
        tags = doc.get("control_tags")
        tags_json = (
            json.dumps(list(tags))
            if isinstance(tags, list | tuple)
            else str(doc.get("control_tags_json") or "[]")
        )
        org = str(doc.get("organization") or "").strip()
        if not org and str(doc.get("id", "")).startswith("FIN-"):
            org = "Aotearoa FinPay"
        raw_ext = doc.get("source_ext") or Path(str(doc.get("filename") or "")).suffix
        source_ext = str(raw_ext).lower()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents
                    (id, title, filename, doc_type, organization, control_tags_json,
                     tag_source, extraction_method, ingest_status, ingest_error,
                     source_ext, storage_path, sha256, char_count, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    filename=excluded.filename,
                    doc_type=excluded.doc_type,
                    organization=excluded.organization,
                    control_tags_json=excluded.control_tags_json,
                    tag_source=excluded.tag_source,
                    extraction_method=excluded.extraction_method,
                    ingest_status=excluded.ingest_status,
                    ingest_error=excluded.ingest_error,
                    source_ext=excluded.source_ext,
                    storage_path=excluded.storage_path,
                    sha256=excluded.sha256,
                    char_count=excluded.char_count,
                    chunk_count=excluded.chunk_count,
                    created_at=excluded.created_at
                """,
                (
                    doc["id"],
                    doc["title"],
                    doc["filename"],
                    doc["doc_type"],
                    org,
                    tags_json,
                    str(doc.get("tag_source") or "auto"),
                    str(doc.get("extraction_method") or "native_text"),
                    str(doc.get("ingest_status") or "indexed"),
                    str(doc.get("ingest_error") or ""),
                    source_ext,
                    str(doc.get("storage_path") or ""),
                    doc["sha256"],
                    int(doc.get("char_count", 0)),
                    int(doc.get("chunk_count", 0)),
                    doc.get("created_at") or utc_now(),
                ),
            )
            self._conn.commit()

    def replace_document_chunks(
        self, doc_id: str, doc_title: str, chunks: list[dict[str, Any]]
    ) -> None:
        """Atomically replace chunk rows and synchronized FTS5 index rows for a doc."""
        with self._lock:
            old_ids = [
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
            ]
            if old_ids:
                self._conn.executemany(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?", [(cid,) for cid in old_ids]
                )
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

            self._conn.executemany(
                """
                INSERT INTO chunks
                    (id, doc_id, chunk_index, locator, content, token_count, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["id"],
                        doc_id,
                        int(c["chunk_index"]),
                        c["locator"],
                        c["content"],
                        int(c["token_count"]),
                        json.dumps(c["embedding"]),
                    )
                    for c in chunks
                ],
            )
            self._conn.executemany(
                """
                INSERT INTO chunks_fts (chunk_id, doc_title, locator, content)
                VALUES (?, ?, ?, ?)
                """,
                [(c["id"], doc_title, c["locator"], c["content"]) for c in chunks],
            )
            self._conn.commit()

    @staticmethod
    def _decode_doc(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        raw_tags = item.pop("control_tags_json", "[]")
        try:
            item["control_tags"] = list(json.loads(raw_tags or "[]"))
        except Exception:
            item["control_tags"] = []
        return item

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC, id ASC"
            ).fetchall()
            return [self._decode_doc(r) for r in rows]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return self._decode_doc(row) if row else None

    def get_document_by_sha256(self, sha256: str) -> dict[str, Any] | None:
        if not sha256:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? ORDER BY created_at ASC LIMIT 1",
                (sha256,),
            ).fetchone()
            return self._decode_doc(row) if row else None

    def delete_document(self, doc_id: str) -> dict[str, Any] | None:
        """Atomically delete a document, its chunks, and synchronized FTS5 index rows."""
        doc = self.get_document(doc_id)
        if doc is None:
            return None
        with self._lock:
            chunk_ids = [
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
            ]
            if chunk_ids:
                self._conn.executemany(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?", [(cid,) for cid in chunk_ids]
                )
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self._conn.commit()
        return doc

    def update_document_metadata(
        self,
        doc_id: str,
        *,
        organization: str | None = None,
        control_tags: list[str] | None = None,
        tag_source: str | None = None,
    ) -> dict[str, Any] | None:
        doc = self.get_document(doc_id)
        if doc is None:
            return None
        new_org = doc.get("organization", "") if organization is None else organization.strip()
        new_tags = doc.get("control_tags", []) if control_tags is None else list(control_tags)
        new_source = (
            tag_source
            if tag_source is not None
            else ("manual" if control_tags is not None else str(doc.get("tag_source") or "auto"))
        )
        with self._lock:
            self._conn.execute(
                """
                UPDATE documents
                SET organization = ?, control_tags_json = ?, tag_source = ?
                WHERE id = ?
                """,
                (new_org, json.dumps(new_tags), new_source, doc_id),
            )
            self._conn.commit()
        return self.get_document(doc_id)

    def update_document_ingestion(
        self,
        doc_id: str,
        *,
        ingest_status: str,
        extraction_method: str | None = None,
        ingest_error: str | None = None,
        char_count: int | None = None,
        chunk_count: int | None = None,
        control_tags: list[str] | None = None,
        tag_source: str | None = None,
    ) -> dict[str, Any] | None:
        doc = self.get_document(doc_id)
        if doc is None:
            return None
        new_method = (
            extraction_method
            if extraction_method is not None
            else str(doc.get("extraction_method") or "native_text")
        )
        new_error = (
            ingest_error if ingest_error is not None else str(doc.get("ingest_error") or "")
        )
        new_chars = int(doc.get("char_count", 0)) if char_count is None else int(char_count)
        new_chunks = int(doc.get("chunk_count", 0)) if chunk_count is None else int(chunk_count)
        new_tags = doc.get("control_tags", []) if control_tags is None else list(control_tags)
        new_tag_src = (
            tag_source if tag_source is not None else str(doc.get("tag_source") or "auto")
        )
        with self._lock:
            self._conn.execute(
                """
                UPDATE documents
                SET ingest_status = ?, extraction_method = ?, ingest_error = ?,
                    char_count = ?, chunk_count = ?, control_tags_json = ?, tag_source = ?
                WHERE id = ?
                """,
                (
                    ingest_status,
                    new_method,
                    new_error,
                    new_chars,
                    new_chunks,
                    json.dumps(new_tags),
                    new_tag_src,
                    doc_id,
                ),
            )
            self._conn.commit()
        return self.get_document(doc_id)

    def get_document_facets(self) -> dict[str, list[str]]:
        docs = self.list_documents()
        orgs = sorted({d["organization"] for d in docs if d.get("organization")})
        tags = sorted({t for d in docs for t in (d.get("control_tags") or []) if t})
        return {"organizations": orgs, "control_tags": tags}

    def get_all_chunks(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.locator, c.content,
                       c.token_count, c.embedding_json, d.title AS doc_title, d.doc_type,
                       d.organization, d.control_tags_json, d.extraction_method, d.tag_source
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                ORDER BY c.doc_id, c.chunk_index
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_chunk_embeddings(self, updates: list[tuple[str, list[float]]]) -> int:
        """Atomically update embedding vectors for existing chunks (e.g., model switch)."""
        if not updates:
            return 0
        with self._lock:
            self._conn.executemany(
                "UPDATE chunks SET embedding_json = ? WHERE id = ?",
                [(json.dumps(vec), cid) for cid, vec in updates],
            )
            self._conn.commit()
        return len(updates)

    def get_chunks_by_doc(self, doc_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.locator, c.content,
                       c.token_count, d.title AS doc_title, d.doc_type,
                       d.extraction_method, d.tag_source
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.doc_id = ?
                ORDER BY c.chunk_index
                """,
                (doc_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def search_fts(self, fts_query: str, limit: int = 20) -> list[dict[str, Any]]:
        """Execute real SQLite FTS5 BM25 ranking (lower bm25() = stronger match)."""
        if not fts_query.strip():
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.locator, c.content,
                       c.token_count, c.embedding_json, d.title AS doc_title, d.doc_type,
                       d.organization, d.control_tags_json, d.extraction_method, d.tag_source,
                       bm25(chunks_fts) AS raw_bm25
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.chunk_id
                JOIN documents d ON d.id = c.doc_id
                WHERE chunks_fts MATCH ?
                ORDER BY raw_bm25 ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Controls & Audit Decisions -----------------------------------------

    def upsert_control(self, control: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO controls
                    (control_code, domain, title, description, freshness_days,
                     jurisdiction, policy_requirement)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(control_code) DO UPDATE SET
                    domain=excluded.domain,
                    title=excluded.title,
                    description=excluded.description,
                    freshness_days=excluded.freshness_days,
                    jurisdiction=excluded.jurisdiction,
                    policy_requirement=excluded.policy_requirement
                """,
                (
                    control["control_code"],
                    control["domain"],
                    control["title"],
                    control["description"],
                    int(control["freshness_days"]),
                    control["jurisdiction"],
                    control["policy_requirement"],
                ),
            )
            self._conn.commit()

    def get_control(self, control_code: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM controls WHERE UPPER(control_code) = UPPER(?)",
                (control_code.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def list_controls(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM controls ORDER BY control_code ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_audit_decision(
        self,
        *,
        thread_id: str,
        checkpoint_id: str = "",
        payload_sha256: str = "",
        control_code: str,
        posture: str,
        ai_proposed_posture: str = "",
        human_override: bool = False,
        action_required: str = "none_compliant",
        approved: bool,
        reviewer: str,
        note: str,
        citations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        record = {
            "id": f"dec-{uuid.uuid4().hex[:12]}",
            "thread_id": thread_id,
            "checkpoint_id": checkpoint_id,
            "payload_sha256": payload_sha256,
            "control_code": control_code,
            "ai_proposed_posture": ai_proposed_posture or posture,
            "posture": posture,
            "human_override": 1 if human_override else 0,
            "action_required": action_required or "none_compliant",
            "approved": 1 if approved else 0,
            "reviewer": reviewer,
            "note": note,
            "citations_json": json.dumps(citations),
            "created_at": utc_now(),
        }
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_decisions
                    (id, thread_id, checkpoint_id, payload_sha256, control_code,
                     ai_proposed_posture, posture, human_override, action_required,
                     approved, reviewer, note, citations_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tuple(record.values()),
            )
            self._conn.commit()
        return {
            **record,
            "human_override": human_override,
            "approved": approved,
            "citations": citations,
        }

    def get_audit_decision_by_checkpoint(
        self, thread_id: str, checkpoint_id: str
    ) -> dict[str, Any] | None:
        if not checkpoint_id:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM audit_decisions
                WHERE thread_id = ? AND checkpoint_id = ?
                LIMIT 1
                """,
                (thread_id, checkpoint_id),
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["approved"] = bool(item["approved"])
            item["human_override"] = bool(item.get("human_override", 0))
            item["citations"] = json.loads(item.pop("citations_json"))
            return item

    def list_audit_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_decisions ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["approved"] = bool(item["approved"])
                item["human_override"] = bool(item.get("human_override", 0))
                item["citations"] = json.loads(item.pop("citations_json"))
                out.append(item)
            return out

    # --- Agent Threads ------------------------------------------------------

    def upsert_agent_thread(
        self,
        *,
        thread_id: str,
        status: str,
        control_code: str | None,
        query: str,
        interrupt_payload: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agent_threads
                    (thread_id, status, control_code, query,
                     interrupt_payload_json, result_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    status=excluded.status,
                    control_code=excluded.control_code,
                    query=excluded.query,
                    interrupt_payload_json=excluded.interrupt_payload_json,
                    result_json=excluded.result_json,
                    updated_at=excluded.updated_at
                """,
                (
                    thread_id,
                    status,
                    control_code,
                    query,
                    json.dumps(interrupt_payload) if interrupt_payload is not None else None,
                    json.dumps(result) if result is not None else None,
                    utc_now(),
                ),
            )
            self._conn.commit()

    def get_agent_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agent_threads WHERE thread_id = ?", (thread_id,)
            ).fetchone()
            return self._decode_thread(row) if row else None

    def list_agent_threads(
        self, *, status: str | None = None, include_eval: bool = False, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._lock:
            if status and include_eval:
                rows = self._conn.execute(
                    "SELECT * FROM agent_threads WHERE status = ? "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            elif status:
                rows = self._conn.execute(
                    "SELECT * FROM agent_threads WHERE status = ? AND thread_id NOT LIKE 'eval-%' "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            elif include_eval:
                rows = self._conn.execute(
                    "SELECT * FROM agent_threads ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM agent_threads WHERE thread_id NOT LIKE 'eval-%' "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._decode_thread(r) for r in rows]

    def dismiss_agent_thread(self, thread_id: str) -> bool:
        """Mark an abandoned awaiting_approval thread & its trace as dismissed."""
        now = utc_now()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE agent_threads
                SET status = 'dismissed', interrupt_payload_json = NULL, updated_at = ?
                WHERE thread_id = ? AND status = 'awaiting_approval'
                """,
                (now, thread_id),
            )
            self._conn.execute(
                """
                UPDATE traces SET status = 'dismissed'
                WHERE thread_id = ? AND status = 'awaiting_approval'
                """,
                (thread_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def dismiss_all_pending_threads(self) -> int:
        """Dismiss all unreviewed awaiting_approval threads (never touches audit_decisions)."""
        now = utc_now()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE agent_threads
                SET status = 'dismissed', interrupt_payload_json = NULL, updated_at = ?
                WHERE status = 'awaiting_approval'
                """,
                (now,),
            )
            self._conn.execute(
                "UPDATE traces SET status = 'dismissed' WHERE status = 'awaiting_approval'"
            )
            self._conn.commit()
            return int(cur.rowcount)

    @staticmethod
    def _decode_thread(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        raw_int = item.pop("interrupt_payload_json")
        raw_res = item.pop("result_json")
        item["interrupt_payload"] = json.loads(raw_int) if raw_int else None
        item["result"] = json.loads(raw_res) if raw_res else None
        return item

    # --- Traces, Spans & Eval Runs ------------------------------------------

    def insert_trace(self, trace: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO traces
                    (trace_id, thread_id, query, prompt_version, model, status,
                     total_tokens, estimated_cost_usd, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace["trace_id"],
                    trace["thread_id"],
                    trace["query"],
                    trace["prompt_version"],
                    trace["model"],
                    trace["status"],
                    int(trace["total_tokens"]),
                    float(trace["estimated_cost_usd"]),
                    float(trace["latency_ms"]),
                    trace.get("created_at") or utc_now(),
                ),
            )
            self._conn.commit()

    def update_trace(
        self,
        trace_id: str,
        *,
        status: str,
        total_tokens: int,
        estimated_cost_usd: float,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE traces
                SET status = ?, total_tokens = ?, estimated_cost_usd = ?, latency_ms = ?
                WHERE trace_id = ?
                """,
                (status, int(total_tokens), float(estimated_cost_usd), float(latency_ms), trace_id),
            )
            self._conn.commit()

    def insert_span(self, span: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO spans
                    (span_id, trace_id, parent_span_id, name, kind, status,
                     input_tokens, output_tokens, latency_ms, metadata_json, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span["span_id"],
                    span["trace_id"],
                    span.get("parent_span_id"),
                    span["name"],
                    span["kind"],
                    span["status"],
                    int(span["input_tokens"]),
                    int(span["output_tokens"]),
                    float(span["latency_ms"]),
                    json.dumps(span.get("metadata", {})),
                    span.get("started_at") or utc_now(),
                ),
            )
            self._conn.commit()

    def list_traces(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            traces = [dict(r) for r in rows]
            for tr in traces:
                sp_rows = self._conn.execute(
                    "SELECT * FROM spans WHERE trace_id = ? ORDER BY started_at ASC",
                    (tr["trace_id"],),
                ).fetchall()
                tr["spans"] = [
                    {**dict(s), "metadata": json.loads(s["metadata_json"])} for s in sp_rows
                ]
                for s in tr["spans"]:
                    s.pop("metadata_json", None)
            return traces

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
            if not row:
                return None
            tr = dict(row)
            sp_rows = self._conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY started_at ASC", (trace_id,)
            ).fetchall()
            tr["spans"] = [
                {**dict(s), "metadata": json.loads(s["metadata_json"])} for s in sp_rows
            ]
            for s in tr["spans"]:
                s.pop("metadata_json", None)
            return tr

    def insert_eval_run(
        self,
        *,
        run_id: str,
        summary: dict[str, Any],
        ablation: dict[str, Any],
        bad_cases: list[dict[str, Any]],
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        created_at = utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_runs
                    (run_id, created_at, summary_json, ablation_json, bad_cases_json, results_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    created_at,
                    json.dumps(summary),
                    json.dumps(ablation),
                    json.dumps(bad_cases),
                    json.dumps(results),
                ),
            )
            self._conn.commit()
        return {
            "run_id": run_id,
            "created_at": created_at,
            "summary": summary,
            "ablation": ablation,
            "bad_cases": bad_cases,
            "results": results,
        }

    def list_eval_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "run_id": r["run_id"],
                    "created_at": r["created_at"],
                    "summary": json.loads(r["summary_json"]),
                    "ablation": json.loads(r["ablation_json"]),
                    "bad_cases": json.loads(r["bad_cases_json"]),
                    "results": json.loads(r["results_json"]),
                }
                for r in rows
            ]

    def get_latest_eval_run(self) -> dict[str, Any] | None:
        runs = self.list_eval_runs(limit=1)
        return runs[0] if runs else None

    # --- Organization Profiles, Evidence Screenings & System State (v2.0) ---

    def get_system_state(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM system_state WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else default

    def set_system_state(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO system_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    updated_at=excluded.updated_at
                """,
                (key, str(value), utc_now()),
            )
            self._conn.commit()

    def get_standards_version(self) -> int:
        raw = self.get_system_state("standards_version", "1")
        try:
            return max(1, int(raw))
        except ValueError:
            return 1

    def bump_standards_version(self) -> int:
        with self._lock:
            current = self.get_standards_version()
            nxt = current + 1
            self.set_system_state("standards_version", str(nxt))
            return nxt

    def upsert_org_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        org_name = str(profile.get("org_name") or "").strip()
        if not org_name:
            raise ValueError("org_name must not be empty")
        now = utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO organization_profiles
                    (org_name, vision, isms_scope, industry, jurisdiction,
                     risk_appetite, key_assets, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(org_name) DO UPDATE SET
                    vision=excluded.vision,
                    isms_scope=excluded.isms_scope,
                    industry=excluded.industry,
                    jurisdiction=excluded.jurisdiction,
                    risk_appetite=excluded.risk_appetite,
                    key_assets=excluded.key_assets,
                    updated_at=excluded.updated_at
                """,
                (
                    org_name,
                    str(profile.get("vision") or "").strip(),
                    str(profile.get("isms_scope") or "").strip(),
                    str(profile.get("industry") or "").strip(),
                    str(profile.get("jurisdiction") or "").strip(),
                    str(profile.get("risk_appetite") or "").strip(),
                    str(profile.get("key_assets") or "").strip(),
                    now,
                ),
            )
            self._conn.commit()
        return self.get_org_profile(org_name) or {}

    def get_org_profile(self, org_name: str) -> dict[str, Any] | None:
        if not org_name or not org_name.strip():
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM organization_profiles WHERE LOWER(org_name) = LOWER(?)",
                (org_name.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def list_org_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM organization_profiles ORDER BY org_name ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _decode_screening(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for src_col, dst_col in (
            ("objective_findings_json", "objective_findings"),
            ("mapped_controls_json", "mapped_controls"),
            ("referenced_standards_json", "referenced_standards"),
            ("doc_control_tags_json", "control_tags"),
        ):
            if src_col in item:
                raw = item.pop(src_col)
                try:
                    item[dst_col] = list(json.loads(raw or "[]"))
                except Exception:
                    item[dst_col] = []
        return item

    def upsert_evidence_screening(self, record: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(record["doc_id"])
        existing = self.get_evidence_screening(doc_id)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO evidence_screenings
                    (doc_id, organization, traffic_light, screening_status, standards_version,
                     summary_reason, objective_findings_json, remediation_advice, suggested_action,
                     mapped_controls_json, referenced_standards_json, model_used, screened_at,
                     auditor_status, auditor_posture, auditor_action, auditor_note,
                     auditor_reviewer, decision_id, reviewed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    organization=excluded.organization,
                    traffic_light=excluded.traffic_light,
                    screening_status=excluded.screening_status,
                    standards_version=excluded.standards_version,
                    summary_reason=excluded.summary_reason,
                    objective_findings_json=excluded.objective_findings_json,
                    remediation_advice=excluded.remediation_advice,
                    suggested_action=excluded.suggested_action,
                    mapped_controls_json=excluded.mapped_controls_json,
                    referenced_standards_json=excluded.referenced_standards_json,
                    model_used=excluded.model_used,
                    screened_at=excluded.screened_at,
                    auditor_status=excluded.auditor_status,
                    auditor_posture=excluded.auditor_posture,
                    auditor_action=excluded.auditor_action,
                    auditor_note=excluded.auditor_note,
                    auditor_reviewer=excluded.auditor_reviewer,
                    decision_id=excluded.decision_id,
                    reviewed_at=excluded.reviewed_at
                """,
                (
                    doc_id,
                    str(record.get("organization") or ""),
                    str(record.get("traffic_light") or "pending"),
                    str(record.get("screening_status") or "pending"),
                    int(record.get("standards_version") or self.get_standards_version()),
                    str(record.get("summary_reason") or ""),
                    json.dumps(list(record.get("objective_findings") or [])),
                    str(record.get("remediation_advice") or ""),
                    str(record.get("suggested_action") or "further_review"),
                    json.dumps(list(record.get("mapped_controls") or [])),
                    json.dumps(list(record.get("referenced_standards") or [])),
                    str(record.get("model_used") or ""),
                    str(record.get("screened_at") or ""),
                    str(
                        record.get("auditor_status")
                        or (existing["auditor_status"] if existing else "pending")
                    ),
                    str(
                        record.get("auditor_posture")
                        if "auditor_posture" in record
                        else (existing["auditor_posture"] if existing else "")
                    ),
                    str(
                        record.get("auditor_action")
                        if "auditor_action" in record
                        else (existing["auditor_action"] if existing else "")
                    ),
                    str(
                        record.get("auditor_note")
                        if "auditor_note" in record
                        else (existing["auditor_note"] if existing else "")
                    ),
                    str(
                        record.get("auditor_reviewer")
                        if "auditor_reviewer" in record
                        else (existing["auditor_reviewer"] if existing else "")
                    ),
                    str(
                        record.get("decision_id")
                        if "decision_id" in record
                        else (existing["decision_id"] if existing else "")
                    ),
                    str(
                        record.get("reviewed_at")
                        if "reviewed_at" in record
                        else (existing["reviewed_at"] if existing else "")
                    ),
                ),
            )
            self._conn.commit()
        return self.get_evidence_screening(doc_id) or {}

    def get_evidence_screening(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT s.*, d.title, d.filename, d.doc_type,
                       d.organization AS doc_organization,
                       d.control_tags_json AS doc_control_tags_json,
                       d.tag_source, d.extraction_method, d.ingest_status,
                       d.source_ext, d.storage_path, d.sha256, d.chunk_count,
                       d.created_at AS uploaded_at
                FROM evidence_screenings s
                JOIN documents d ON d.id = s.doc_id
                WHERE s.doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
            return self._decode_screening(row) if row else None

    def list_evidence_screenings(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*, d.title, d.filename, d.doc_type,
                       d.organization AS doc_organization,
                       d.control_tags_json AS doc_control_tags_json,
                       d.tag_source, d.extraction_method, d.ingest_status,
                       d.source_ext, d.storage_path, d.sha256, d.chunk_count,
                       d.created_at AS uploaded_at
                FROM evidence_screenings s
                JOIN documents d ON d.id = s.doc_id
                ORDER BY
                    CASE s.traffic_light
                        WHEN 'red' THEN 1
                        WHEN 'amber' THEN 2
                        WHEN 'pending' THEN 3
                        WHEN 'green' THEN 4
                        ELSE 5
                    END,
                    d.created_at DESC
                """
            ).fetchall()
            return [self._decode_screening(r) for r in rows]

    def mark_all_evidence_stale_for_standards(self, standards_version: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE evidence_screenings
                SET screening_status = 'stale_standard'
                WHERE standards_version < ?
                """,
                (int(standards_version),),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def update_screening_auditor_decision(
        self,
        doc_id: str,
        *,
        auditor_status: str,
        auditor_posture: str,
        auditor_action: str,
        auditor_note: str,
        auditor_reviewer: str,
        decision_id: str,
    ) -> dict[str, Any] | None:
        if self.get_evidence_screening(doc_id) is None:
            return None
        with self._lock:
            self._conn.execute(
                """
                UPDATE evidence_screenings
                SET auditor_status = ?, auditor_posture = ?, auditor_action = ?,
                    auditor_note = ?, auditor_reviewer = ?, decision_id = ?, reviewed_at = ?
                WHERE doc_id = ?
                """,
                (
                    auditor_status,
                    auditor_posture,
                    auditor_action,
                    auditor_note,
                    auditor_reviewer,
                    decision_id,
                    utc_now(),
                    doc_id,
                ),
            )
            self._conn.commit()
        return self.get_evidence_screening(doc_id)

    def counts(self) -> dict[str, int]:
        with self._lock:
            q = self._conn.execute
            return {
                "documents": int(q("SELECT COUNT(*) FROM documents").fetchone()[0]),
                "chunks": int(q("SELECT COUNT(*) FROM chunks").fetchone()[0]),
                "controls": int(q("SELECT COUNT(*) FROM controls").fetchone()[0]),
                "traces": int(q("SELECT COUNT(*) FROM traces").fetchone()[0]),
            }


def create_database(settings: Any) -> Any:
    """Instantiate PostgreSQL (pgvector) when DATABASE_URL is configured; else SQLite."""
    db_url = settings.database_url_value() if hasattr(settings, "database_url_value") else None
    if db_url and db_url.lower().startswith(("postgresql://", "postgres://")):
        from src.db_postgres import PostgresDatabase

        return PostgresDatabase(db_url)
    return Database(getattr(settings, "sqlite_path", "data/alphashield_mvp.db"))
