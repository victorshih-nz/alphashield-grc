"""PostgreSQL 17 + pgvector persistence backend for AlphaShield GRC.

WHY: SQLite WAL is ideal for zero-setup single-user demos, whereas regulated GRC
production deployments benefit from PostgreSQL MVCC concurrency, native pgvector
HNSW cosine indexing, native tsvector/GIN full-text ranking, LangGraph PostgresSaver
checkpointing, and database-enforced WORM immutability triggers on `audit_decisions`.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from src.db import utc_now

_FTS_TERM_RE = re.compile(r"[a-zA-Z0-9_.-]+")

PG_SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector;",
    """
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
    """,
    "CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);",
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        doc_title TEXT NOT NULL DEFAULT '',
        chunk_index INTEGER NOT NULL,
        locator TEXT NOT NULL,
        content TEXT NOT NULL,
        token_count INTEGER NOT NULL,
        embedding_json TEXT NOT NULL,
        embedding_vec vector,
        search_tsv tsvector GENERATED ALWAYS AS (
            to_tsvector(
                'english',
                coalesce(doc_title, '') || ' '
                || coalesce(locator, '') || ' '
                || coalesce(content, '')
            )
        ) STORED
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv ON chunks USING GIN (search_tsv);",
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw_768
    ON chunks USING hnsw ((embedding_vec::vector(768)) vector_cosine_ops)
    WHERE vector_dims(embedding_vec) = 768;
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw_64
    ON chunks USING hnsw ((embedding_vec::vector(64)) vector_cosine_ops)
    WHERE vector_dims(embedding_vec) = 64;
    """,
    """
    CREATE TABLE IF NOT EXISTS controls (
        control_code TEXT PRIMARY KEY,
        domain TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        freshness_days INTEGER NOT NULL,
        jurisdiction TEXT NOT NULL,
        policy_requirement TEXT NOT NULL
    );
    """,
    """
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
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_audit_decisions_thread_checkpoint
    ON audit_decisions(thread_id, checkpoint_id)
    WHERE checkpoint_id <> '';
    """,
    """
    CREATE OR REPLACE FUNCTION prevent_audit_decision_mutation()
    RETURNS trigger AS $$
    BEGIN
        RAISE EXCEPTION
            'IMMUTABLE_AUDIT_LEDGER: % on audit_decisions is forbidden by compliance policy',
            TG_OP;
    END;
    $$ LANGUAGE plpgsql;
    """,
    "DROP TRIGGER IF EXISTS trg_audit_decisions_immutable ON audit_decisions;",
    """
    CREATE TRIGGER trg_audit_decisions_immutable
    BEFORE UPDATE OR DELETE ON audit_decisions
    FOR EACH ROW EXECUTE FUNCTION prevent_audit_decision_mutation();
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_threads (
        thread_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        control_code TEXT,
        query TEXT NOT NULL,
        interrupt_payload_json TEXT,
        result_json TEXT,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS traces (
        trace_id TEXT PRIMARY KEY,
        thread_id TEXT NOT NULL,
        query TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        model TEXT NOT NULL,
        status TEXT NOT NULL,
        total_tokens INTEGER NOT NULL,
        estimated_cost_usd DOUBLE PRECISION NOT NULL,
        latency_ms DOUBLE PRECISION NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS spans (
        span_id TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
        parent_span_id TEXT,
        name TEXT NOT NULL,
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        input_tokens INTEGER NOT NULL,
        output_tokens INTEGER NOT NULL,
        latency_ms DOUBLE PRECISION NOT NULL,
        metadata_json TEXT NOT NULL,
        started_at TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_spans_trace_id ON spans(trace_id);",
    """
    CREATE TABLE IF NOT EXISTS eval_runs (
        run_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        summary_json TEXT NOT NULL,
        ablation_json TEXT NOT NULL,
        bad_cases_json TEXT NOT NULL,
        results_json TEXT NOT NULL
    );
    """,
    """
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
    """,
    """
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
    """,
    """
    CREATE TABLE IF NOT EXISTS system_state (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """,
)


def _format_pgvector(vec: list[float] | tuple[float, ...]) -> str:
    """Serialize a float vector into pgvector literal syntax '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def build_pg_tsquery(fts_query: str) -> str:
    """Convert an FTS query string (e.g. '"mfa" OR "fido2"') into safe PostgreSQL OR tsquery."""
    raw = fts_query.replace('"', " ").replace("'", " ")
    terms: list[str] = []
    seen: set[str] = set()
    for match in _FTS_TERM_RE.finditer(raw):
        tok = match.group(0).strip(".-_").lower()
        if not tok or tok in {"or", "and", "not"} or len(tok) < 2:
            continue
        # Strip punctuation that breaks raw tsquery syntax while preserving alphanumeric tokens.
        cleaned = re.sub(r"[^a-z0-9]+", "", tok)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            terms.append(cleaned)
    return " | ".join(terms[:14])


class PostgresDatabase:
    """PostgreSQL 17 + pgvector repository with full API parity to SQLite `Database`."""

    backend_name = "postgresql"
    vector_engine = "pgvector-hnsw"
    immutability_enforced = "pg-trigger"

    def __init__(
        self,
        database_url: str,
        *,
        min_pool_size: int = 1,
        max_pool_size: int = 8,
        pool: Any | None = None,
        auto_init: bool = True,
    ) -> None:
        self.database_url = database_url
        if pool is not None:
            self._pool = pool
        else:
            try:
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool
            except ImportError as exc:
                raise RuntimeError(
                    "PostgreSQL dependencies are missing. Install with: "
                    'pip install -e ".[postgres]"'
                ) from exc

            self._pool = ConnectionPool(
                conninfo=database_url,
                min_size=min_pool_size,
                max_size=max_pool_size,
                kwargs={"row_factory": dict_row},
                open=True,
            )
        if auto_init:
            self._init_db()

    def _init_db(self) -> None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                for stmt in PG_SCHEMA_STATEMENTS:
                    cur.execute(stmt)
            conn.commit()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()

    # --- Documents & Chunks -------------------------------------------------

    def count_documents(self) -> int:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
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
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents
                    (id, title, filename, doc_type, organization, control_tags_json,
                     tag_source, extraction_method, ingest_status, ingest_error,
                     source_ext, storage_path, sha256, char_count, chunk_count, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(id) DO UPDATE SET
                    title=EXCLUDED.title,
                    filename=EXCLUDED.filename,
                    doc_type=EXCLUDED.doc_type,
                    organization=EXCLUDED.organization,
                    control_tags_json=EXCLUDED.control_tags_json,
                    tag_source=EXCLUDED.tag_source,
                    extraction_method=EXCLUDED.extraction_method,
                    ingest_status=EXCLUDED.ingest_status,
                    ingest_error=EXCLUDED.ingest_error,
                    source_ext=EXCLUDED.source_ext,
                    storage_path=EXCLUDED.storage_path,
                    sha256=EXCLUDED.sha256,
                    char_count=EXCLUDED.char_count,
                    chunk_count=EXCLUDED.chunk_count,
                    created_at=EXCLUDED.created_at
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
            conn.commit()

    def replace_document_chunks(
        self, doc_id: str, doc_title: str, chunks: list[dict[str, Any]]
    ) -> None:
        """Atomically replace chunk rows (including pgvector embeddings & tsvector)."""
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
                if chunks:
                    cur.executemany(
                        """
                        INSERT INTO chunks
                            (id, doc_id, doc_title, chunk_index, locator, content,
                             token_count, embedding_json, embedding_vec)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                        """,
                        [
                            (
                                c["id"],
                                doc_id,
                                doc_title,
                                int(c["chunk_index"]),
                                c["locator"],
                                c["content"],
                                int(c["token_count"]),
                                json.dumps(c["embedding"]),
                                _format_pgvector(c["embedding"]),
                            )
                            for c in chunks
                        ],
                    )
            conn.commit()

    @staticmethod
    def _decode_doc(row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        raw_tags = item.pop("control_tags_json", "[]")
        try:
            item["control_tags"] = list(json.loads(raw_tags or "[]"))
        except Exception:
            item["control_tags"] = []
        return item

    def list_documents(self) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC, id ASC"
            ).fetchall()
            return [self._decode_doc(r) for r in rows]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = %s", (doc_id,)).fetchone()
            return self._decode_doc(row) if row else None

    def get_document_by_sha256(self, sha256: str) -> dict[str, Any] | None:
        if not sha256:
            return None
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = %s ORDER BY created_at ASC LIMIT 1",
                (sha256,),
            ).fetchone()
            return self._decode_doc(row) if row else None

    def delete_document(self, doc_id: str) -> dict[str, Any] | None:
        """Atomically delete a document and its cascading chunks."""
        doc = self.get_document(doc_id)
        if doc is None:
            return None
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
            conn.commit()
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
        with self._pool.connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET organization = %s, control_tags_json = %s, tag_source = %s
                WHERE id = %s
                """,
                (new_org, json.dumps(new_tags), new_source, doc_id),
            )
            conn.commit()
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
        with self._pool.connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET ingest_status = %s, extraction_method = %s, ingest_error = %s,
                    char_count = %s, chunk_count = %s, control_tags_json = %s, tag_source = %s
                WHERE id = %s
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
            conn.commit()
        return self.get_document(doc_id)

    def get_document_facets(self) -> dict[str, list[str]]:
        docs = self.list_documents()
        orgs = sorted({d["organization"] for d in docs if d.get("organization")})
        tags = sorted({t for d in docs for t in (d.get("control_tags") or []) if t})
        return {"organizations": orgs, "control_tags": tags}

    def get_all_chunks(self) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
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
        """Atomically update both JSON and pgvector columns when switching embedding models."""
        if not updates:
            return 0
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    UPDATE chunks
                    SET embedding_json = %s, embedding_vec = %s::vector
                    WHERE id = %s
                    """,
                    [(json.dumps(vec), _format_pgvector(vec), cid) for cid, vec in updates],
                )
            conn.commit()
        return len(updates)

    def get_chunks_by_doc(self, doc_id: str) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.locator, c.content,
                       c.token_count, d.title AS doc_title, d.doc_type,
                       d.extraction_method, d.tag_source
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.doc_id = %s
                ORDER BY c.chunk_index
                """,
                (doc_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def search_fts(self, fts_query: str, limit: int = 20) -> list[dict[str, Any]]:
        """Execute native PostgreSQL GIN tsvector ranking (negative matches SQLite contract)."""
        ts_expr = build_pg_tsquery(fts_query)
        if not ts_expr:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.locator, c.content,
                       c.token_count, c.embedding_json, d.title AS doc_title, d.doc_type,
                       d.organization, d.control_tags_json, d.extraction_method, d.tag_source,
                       -ts_rank_cd(c.search_tsv, to_tsquery('english', %s)) AS raw_bm25
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.search_tsv @@ to_tsquery('english', %s)
                ORDER BY raw_bm25 ASC
                LIMIT %s
                """,
                (ts_expr, ts_expr, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def search_dense(
        self,
        query_vec: list[float],
        *,
        limit: int = 20,
        min_sim: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Execute native pgvector cosine similarity search (`<=>` operator + HNSW index)."""
        if not query_vec:
            return []
        vec_literal = _format_pgvector(query_vec)
        dims = len(query_vec)
        with self._pool.connection() as conn:
            if dims == 768:
                rows = conn.execute(
                    """
                    SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.locator, c.content,
                           c.token_count, d.title AS doc_title, d.doc_type,
                           d.organization, d.control_tags_json, d.extraction_method, d.tag_source,
                           (1.0 - (
                               (c.embedding_vec::vector(768)) <=> %s::vector(768)
                           )) AS similarity
                    FROM chunks c
                    JOIN documents d ON d.id = c.doc_id
                    WHERE c.embedding_vec IS NOT NULL
                      AND vector_dims(c.embedding_vec) = 768
                    ORDER BY (c.embedding_vec::vector(768)) <=> %s::vector(768) ASC
                    LIMIT %s
                    """,
                    (vec_literal, vec_literal, limit),
                ).fetchall()
            elif dims == 64:
                rows = conn.execute(
                    """
                    SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.locator, c.content,
                           c.token_count, d.title AS doc_title, d.doc_type,
                           d.organization, d.control_tags_json, d.extraction_method, d.tag_source,
                           (1.0 - ((c.embedding_vec::vector(64)) <=> %s::vector(64))) AS similarity
                    FROM chunks c
                    JOIN documents d ON d.id = c.doc_id
                    WHERE c.embedding_vec IS NOT NULL
                      AND vector_dims(c.embedding_vec) = 64
                    ORDER BY (c.embedding_vec::vector(64)) <=> %s::vector(64) ASC
                    LIMIT %s
                    """,
                    (vec_literal, vec_literal, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.id AS chunk_id, c.doc_id, c.chunk_index, c.locator, c.content,
                           c.token_count, d.title AS doc_title, d.doc_type,
                           d.organization, d.control_tags_json, d.extraction_method, d.tag_source,
                           (1.0 - (c.embedding_vec <=> %s::vector)) AS similarity
                    FROM chunks c
                    JOIN documents d ON d.id = c.doc_id
                    WHERE c.embedding_vec IS NOT NULL
                      AND vector_dims(c.embedding_vec) = %s
                    ORDER BY c.embedding_vec <=> %s::vector ASC
                    LIMIT %s
                    """,
                    (vec_literal, dims, vec_literal, limit),
                ).fetchall()
            return [dict(r) for r in rows if float(r.get("similarity") or 0.0) > min_sim]

    # --- Controls & Audit Decisions -----------------------------------------

    def upsert_control(self, control: dict[str, Any]) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO controls
                    (control_code, domain, title, description, freshness_days,
                     jurisdiction, policy_requirement)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(control_code) DO UPDATE SET
                    domain=EXCLUDED.domain,
                    title=EXCLUDED.title,
                    description=EXCLUDED.description,
                    freshness_days=EXCLUDED.freshness_days,
                    jurisdiction=EXCLUDED.jurisdiction,
                    policy_requirement=EXCLUDED.policy_requirement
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
            conn.commit()

    def get_control(self, control_code: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM controls WHERE UPPER(control_code) = UPPER(%s)",
                (control_code.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def list_controls(self) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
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
        decision_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        record = {
            "id": decision_id or f"dec-{uuid.uuid4().hex[:12]}",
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
            "created_at": created_at or utc_now(),
        }
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO audit_decisions
                    (id, thread_id, checkpoint_id, payload_sha256, control_code,
                     ai_proposed_posture, posture, human_override, action_required,
                     approved, reviewer, note, citations_json, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                tuple(record.values()),
            )
            conn.commit()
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
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM audit_decisions
                WHERE thread_id = %s AND checkpoint_id = %s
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
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_decisions ORDER BY created_at DESC LIMIT %s", (limit,)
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
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO agent_threads
                    (thread_id, status, control_code, query,
                     interrupt_payload_json, result_json, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(thread_id) DO UPDATE SET
                    status=EXCLUDED.status,
                    control_code=EXCLUDED.control_code,
                    query=EXCLUDED.query,
                    interrupt_payload_json=EXCLUDED.interrupt_payload_json,
                    result_json=EXCLUDED.result_json,
                    updated_at=EXCLUDED.updated_at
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
            conn.commit()

    def get_agent_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM agent_threads WHERE thread_id = %s", (thread_id,)
            ).fetchone()
            return self._decode_thread(row) if row else None

    def list_agent_threads(
        self, *, status: str | None = None, include_eval: bool = False, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            if status and include_eval:
                rows = conn.execute(
                    "SELECT * FROM agent_threads WHERE status = %s "
                    "ORDER BY updated_at DESC LIMIT %s",
                    (status, limit),
                ).fetchall()
            elif status:
                rows = conn.execute(
                    "SELECT * FROM agent_threads WHERE status = %s "
                    "AND thread_id NOT LIKE 'eval-%%' "
                    "ORDER BY updated_at DESC LIMIT %s",
                    (status, limit),
                ).fetchall()
            elif include_eval:
                rows = conn.execute(
                    "SELECT * FROM agent_threads ORDER BY updated_at DESC LIMIT %s",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM agent_threads WHERE thread_id NOT LIKE 'eval-%%' "
                    "ORDER BY updated_at DESC LIMIT %s",
                    (limit,),
                ).fetchall()
            return [self._decode_thread(r) for r in rows]

    def dismiss_agent_thread(self, thread_id: str) -> bool:
        """Mark an abandoned awaiting_approval thread & its trace as dismissed."""
        now = utc_now()
        with self._pool.connection() as conn:
            cur = conn.execute(
                """
                UPDATE agent_threads
                SET status = 'dismissed', interrupt_payload_json = NULL, updated_at = %s
                WHERE thread_id = %s AND status = 'awaiting_approval'
                """,
                (now, thread_id),
            )
            conn.execute(
                """
                UPDATE traces SET status = 'dismissed'
                WHERE thread_id = %s AND status = 'awaiting_approval'
                """,
                (thread_id,),
            )
            conn.commit()
            return int(cur.rowcount or 0) > 0

    def dismiss_all_pending_threads(self) -> int:
        """Dismiss all unreviewed awaiting_approval threads (never touches audit_decisions)."""
        now = utc_now()
        with self._pool.connection() as conn:
            cur = conn.execute(
                """
                UPDATE agent_threads
                SET status = 'dismissed', interrupt_payload_json = NULL, updated_at = %s
                WHERE status = 'awaiting_approval'
                """,
                (now,),
            )
            conn.execute(
                "UPDATE traces SET status = 'dismissed' WHERE status = 'awaiting_approval'"
            )
            conn.commit()
            return int(cur.rowcount or 0)

    @staticmethod
    def _decode_thread(row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        raw_int = item.pop("interrupt_payload_json")
        raw_res = item.pop("result_json")
        item["interrupt_payload"] = json.loads(raw_int) if raw_int else None
        item["result"] = json.loads(raw_res) if raw_res else None
        return item

    # --- Traces, Spans & Eval Runs ------------------------------------------

    def insert_trace(self, trace: dict[str, Any]) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO traces
                    (trace_id, thread_id, query, prompt_version, model, status,
                     total_tokens, estimated_cost_usd, latency_ms, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(trace_id) DO NOTHING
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
            conn.commit()

    def update_trace(
        self,
        trace_id: str,
        *,
        status: str,
        total_tokens: int,
        estimated_cost_usd: float,
        latency_ms: float,
    ) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                UPDATE traces
                SET status = %s, total_tokens = %s, estimated_cost_usd = %s, latency_ms = %s
                WHERE trace_id = %s
                """,
                (status, int(total_tokens), float(estimated_cost_usd), float(latency_ms), trace_id),
            )
            conn.commit()

    def insert_span(self, span: dict[str, Any]) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO spans
                    (span_id, trace_id, parent_span_id, name, kind, status,
                     input_tokens, output_tokens, latency_ms, metadata_json, started_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(span_id) DO NOTHING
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
            conn.commit()

    def list_traces(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT %s", (limit,)
            ).fetchall()
            traces = [dict(r) for r in rows]
            for tr in traces:
                sp_rows = conn.execute(
                    "SELECT * FROM spans WHERE trace_id = %s ORDER BY started_at ASC",
                    (tr["trace_id"],),
                ).fetchall()
                tr["spans"] = [
                    {**dict(s), "metadata": json.loads(s["metadata_json"])} for s in sp_rows
                ]
                for s in tr["spans"]:
                    s.pop("metadata_json", None)
            return traces

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM traces WHERE trace_id = %s", (trace_id,)
            ).fetchone()
            if not row:
                return None
            tr = dict(row)
            sp_rows = conn.execute(
                "SELECT * FROM spans WHERE trace_id = %s ORDER BY started_at ASC", (trace_id,)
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
        created_at: str | None = None,
    ) -> dict[str, Any]:
        ts = created_at or utc_now()
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs
                    (run_id, created_at, summary_json, ablation_json, bad_cases_json, results_json)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT(run_id) DO NOTHING
                """,
                (
                    run_id,
                    ts,
                    json.dumps(summary),
                    json.dumps(ablation),
                    json.dumps(bad_cases),
                    json.dumps(results),
                ),
            )
            conn.commit()
        return {
            "run_id": run_id,
            "created_at": ts,
            "summary": summary,
            "ablation": ablation,
            "bad_cases": bad_cases,
            "results": results,
        }

    def list_eval_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT %s", (limit,)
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
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT value FROM system_state WHERE key = %s", (key,)
            ).fetchone()
            return str(row["value"]) if row else default

    def set_system_state(self, key: str, value: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO system_state (key, value, updated_at)
                VALUES (%s, %s, %s)
                ON CONFLICT(key) DO UPDATE SET
                    value=EXCLUDED.value,
                    updated_at=EXCLUDED.updated_at
                """,
                (key, str(value), utc_now()),
            )
            conn.commit()

    def get_standards_version(self) -> int:
        raw = self.get_system_state("standards_version", "1")
        try:
            return max(1, int(raw))
        except ValueError:
            return 1

    def bump_standards_version(self) -> int:
        nxt = self.get_standards_version() + 1
        self.set_system_state("standards_version", str(nxt))
        return nxt

    def upsert_org_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        org_name = str(profile.get("org_name") or "").strip()
        if not org_name:
            raise ValueError("org_name must not be empty")
        now = utc_now()
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO organization_profiles
                    (org_name, vision, isms_scope, industry, jurisdiction,
                     risk_appetite, key_assets, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(org_name) DO UPDATE SET
                    vision=EXCLUDED.vision,
                    isms_scope=EXCLUDED.isms_scope,
                    industry=EXCLUDED.industry,
                    jurisdiction=EXCLUDED.jurisdiction,
                    risk_appetite=EXCLUDED.risk_appetite,
                    key_assets=EXCLUDED.key_assets,
                    updated_at=EXCLUDED.updated_at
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
            conn.commit()
        return self.get_org_profile(org_name) or {}

    def get_org_profile(self, org_name: str) -> dict[str, Any] | None:
        if not org_name or not org_name.strip():
            return None
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM organization_profiles WHERE LOWER(org_name) = LOWER(%s)",
                (org_name.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def list_org_profiles(self) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM organization_profiles ORDER BY org_name ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _decode_screening(row: dict[str, Any]) -> dict[str, Any]:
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
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO evidence_screenings
                    (doc_id, organization, traffic_light, screening_status, standards_version,
                     summary_reason, objective_findings_json, remediation_advice, suggested_action,
                     mapped_controls_json, referenced_standards_json, model_used, screened_at,
                     auditor_status, auditor_posture, auditor_action, auditor_note,
                     auditor_reviewer, decision_id, reviewed_at)
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT(doc_id) DO UPDATE SET
                    organization=EXCLUDED.organization,
                    traffic_light=EXCLUDED.traffic_light,
                    screening_status=EXCLUDED.screening_status,
                    standards_version=EXCLUDED.standards_version,
                    summary_reason=EXCLUDED.summary_reason,
                    objective_findings_json=EXCLUDED.objective_findings_json,
                    remediation_advice=EXCLUDED.remediation_advice,
                    suggested_action=EXCLUDED.suggested_action,
                    mapped_controls_json=EXCLUDED.mapped_controls_json,
                    referenced_standards_json=EXCLUDED.referenced_standards_json,
                    model_used=EXCLUDED.model_used,
                    screened_at=EXCLUDED.screened_at,
                    auditor_status=EXCLUDED.auditor_status,
                    auditor_posture=EXCLUDED.auditor_posture,
                    auditor_action=EXCLUDED.auditor_action,
                    auditor_note=EXCLUDED.auditor_note,
                    auditor_reviewer=EXCLUDED.auditor_reviewer,
                    decision_id=EXCLUDED.decision_id,
                    reviewed_at=EXCLUDED.reviewed_at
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
            conn.commit()
        return self.get_evidence_screening(doc_id) or {}

    def get_evidence_screening(self, doc_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT s.*, d.title, d.filename, d.doc_type,
                       d.organization AS doc_organization,
                       d.control_tags_json AS doc_control_tags_json,
                       d.tag_source, d.extraction_method, d.ingest_status,
                       d.source_ext, d.storage_path, d.sha256, d.chunk_count,
                       d.created_at AS uploaded_at
                FROM evidence_screenings s
                JOIN documents d ON d.id = s.doc_id
                WHERE s.doc_id = %s
                """,
                (doc_id,),
            ).fetchone()
            return self._decode_screening(row) if row else None

    def list_evidence_screenings(self) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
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
        with self._pool.connection() as conn:
            cur = conn.execute(
                """
                UPDATE evidence_screenings
                SET screening_status = 'stale_standard'
                WHERE standards_version < %s
                """,
                (int(standards_version),),
            )
            conn.commit()
            return int(cur.rowcount or 0)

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
        with self._pool.connection() as conn:
            conn.execute(
                """
                UPDATE evidence_screenings
                SET auditor_status = %s, auditor_posture = %s, auditor_action = %s,
                    auditor_note = %s, auditor_reviewer = %s, decision_id = %s, reviewed_at = %s
                WHERE doc_id = %s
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
            conn.commit()
        return self.get_evidence_screening(doc_id)

    def counts(self) -> dict[str, int]:
        with self._pool.connection() as conn:
            docs_row = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()
            chunks_row = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()
            ctrls_row = conn.execute("SELECT COUNT(*) AS c FROM controls").fetchone()
            traces_row = conn.execute("SELECT COUNT(*) AS c FROM traces").fetchone()
            return {
                "documents": int(docs_row["c"]),
                "chunks": int(chunks_row["c"]),
                "controls": int(ctrls_row["c"]),
                "traces": int(traces_row["c"]),
            }
