"""Unit and optional live integration tests for the PostgreSQL 17 + pgvector backend."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings
from src.db import Database, create_database
from src.db_postgres import (
    PG_SCHEMA_STATEMENTS,
    PostgresDatabase,
    _format_pgvector,
    build_pg_tsquery,
)
from src.rag import RAGEngine


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows or []
        self.executed: list[tuple[str, Any]] = []
        self.rowcount = len(self.rows)

    def execute(self, sql: str, params: Any = None) -> _FakeCursor:
        self.executed.append((sql, params))
        return self

    def executemany(self, sql: str, seq: Any) -> _FakeCursor:
        self.executed.append((sql, list(seq)))
        return self

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self.rows)

    def fetchone(self) -> dict[str, Any] | None:
        return self.rows[0] if self.rows else None

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


class _FakePool:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._cur = _FakeCursor(rows)
        self.committed = 0
        self.closed = False

    def execute(self, sql: str, params: Any = None) -> _FakeCursor:
        return self._cur.execute(sql, params)

    def commit(self) -> None:
        self.committed += 1

    def cursor(self) -> _FakeCursor:
        return self._cur

    @contextmanager
    def connection(self) -> Any:
        yield self

    def close(self) -> None:
        self.closed = True


def test_settings_dual_backend_routing_and_secret_masking(tmp_path: Path) -> None:
    sqlite_cfg = Settings(sqlite_path=str(tmp_path / "test.db"))
    assert sqlite_cfg.db_backend == "sqlite"
    assert sqlite_cfg.database_url_value() is None
    assert "sqlite" in sqlite_cfg.database_label
    db = create_database(sqlite_cfg)
    assert isinstance(db, Database)
    assert db.backend_name == "sqlite"
    assert db.vector_engine == "numpy-json"
    db.close()

    pg_cfg = Settings(
        database_url="postgresql://alphashield:supersecret@127.0.0.1:5432/alphashield_grc"
    )
    assert pg_cfg.db_backend == "postgresql"
    assert "supersecret" not in repr(pg_cfg)
    assert "supersecret" not in pg_cfg.database_label
    assert "pgvector" in pg_cfg.database_label


def test_pg_schema_contains_pgvector_hnsw_gin_and_immutability_trigger() -> None:
    ddl = "\n".join(PG_SCHEMA_STATEMENTS)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in ddl
    assert "idx_chunks_embedding_hnsw_768" in ddl
    assert "idx_chunks_embedding_hnsw_64" in ddl
    assert "idx_chunks_search_tsv" in ddl
    assert "USING GIN (search_tsv)" in ddl
    assert "prevent_audit_decision_mutation" in ddl
    assert "BEFORE UPDATE OR DELETE ON audit_decisions" in ddl
    assert "IMMUTABLE_AUDIT_LEDGER" in ddl


def test_pg_tsquery_and_vector_serialization() -> None:
    assert build_pg_tsquery('"mfa" OR "fido2" OR "a.5.15"') == "mfa | fido2 | a515"
    assert build_pg_tsquery("   ") == ""
    assert _format_pgvector([0.5, -0.25, 1.0]) == "[0.500000,-0.250000,1.000000]"


def test_rag_delegates_dense_search_to_postgres_pgvector() -> None:
    fake_rows = [
        {
            "chunk_id": "DOC-PG-c01",
            "doc_id": "DOC-PG",
            "chunk_index": 0,
            "locator": "section:mfa",
            "content": "Hardware FIDO2 MFA enforced for all admins.",
            "token_count": 9,
            "doc_title": "Postgres Vector Evidence",
            "doc_type": "evidence",
            "organization": "KiwiPay",
            "control_tags_json": '["A.5.15"]',
            "extraction_method": "vlm_ocr",
            "tag_source": "auto",
            "similarity": 0.9123,
        }
    ]
    pool = _FakePool(rows=fake_rows)
    pg_db = PostgresDatabase("postgresql://unused", pool=pool, auto_init=False)
    rag = RAGEngine(pg_db, embedding_provider="hash")

    res = rag.search("FIDO2 MFA", mode="dense", top_k=3, organization="KiwiPay")
    assert len(res["hits"]) == 1
    hit = res["hits"][0]
    assert hit["chunk_id"] == "DOC-PG-c01"
    assert hit["dense_score"] == 0.9123
    assert hit["extraction_method"] == "vlm_ocr"
    assert any("<=>" in sql and "vector(64)" in sql for sql, _ in pool._cur.executed)
    pg_db.close()
    assert pool.closed is True


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_URL"),
    reason="Set TEST_POSTGRES_URL to run live PostgreSQL 17 + pgvector integration tests",
)
def test_live_postgres_pgvector_hnsw_checkpointer_and_worm_trigger() -> None:
    import psycopg

    pg_url = os.environ["TEST_POSTGRES_URL"]
    cfg = Settings(
        llm_provider="fake",
        embedding_provider="hash",
        database_url=pg_url,
    )
    app = create_app(settings=cfg, auto_seed=True)

    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["db_backend"] == "postgresql"
        assert h["vector_engine"] == "pgvector-hnsw"
        assert h["ledger_immutability"] == "pg-trigger"
        assert h["langgraph_checkpointer"] == "PostgresSaver"
        assert h["documents_count"] >= 8

        # Hybrid + Rerank (native GIN tsvector + native pgvector HNSW)
        sr = client.post(
            "/api/rag/search",
            json={"query": "NZ IRD 7-year retention vs 30-day log purge", "mode": "hybrid_rerank"},
        )
        assert sr.status_code == 200
        assert len(sr.json()["hits"]) >= 1

        # Record a human-approved decision via PostgresSaver HITL pause -> resume
        stream_res = client.post(
            "/api/agent/stream",
            json={
                "query": "Audit A.5.15 MFA evidence and prepare approval decision",
                "require_approval": True,
                "role": "auditor",
            },
        )
        assert stream_res.status_code == 200
        threads = client.get("/api/agent/threads").json()["items"]
        paused = next(t for t in threads if t["status"] == "awaiting_approval")
        cp_id = paused["interrupt_payload"]["checkpoint_id"]
        sha = paused["interrupt_payload"]["payload_sha256"]

        res_ok = client.post(
            "/api/agent/resume",
            json={
                "thread_id": paused["thread_id"],
                "approved": True,
                "reviewer": "pg.auditor@alphashield.nz",
                "note": "Verified on live PostgreSQL 17 + pgvector",
                "role": "auditor",
                "expected_checkpoint_id": cp_id,
                "expected_payload_sha256": sha,
            },
        )
        assert res_ok.status_code == 200
        dec_id = res_ok.json()["decision"]["id"]

        # Prove DB-level WORM trigger blocks UPDATE and DELETE directly at SQL layer!
        with psycopg.connect(pg_url) as conn:
            with pytest.raises(psycopg.errors.RaiseException, match="IMMUTABLE_AUDIT_LEDGER"):
                conn.execute(
                    "UPDATE audit_decisions SET posture = 'green' WHERE id = %s", (dec_id,)
                )
            conn.rollback()
            with pytest.raises(psycopg.errors.RaiseException, match="IMMUTABLE_AUDIT_LEDGER"):
                conn.execute("DELETE FROM audit_decisions WHERE id = %s", (dec_id,))
            conn.rollback()
