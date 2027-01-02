"""One-command idempotent migration tool: local SQLite -> PostgreSQL 17 + pgvector.

Usage:
  python -m src.migrate_sqlite_to_pg \
    --sqlite data/alphashield_mvp.db \
    --pg-url postgresql://alphashield:alphashield_dev@127.0.0.1:5432/alphashield_grc
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from src.db import Database
from src.db_postgres import PostgresDatabase


def migrate_sqlite_to_postgres(sqlite_path: str, pg_url: str) -> dict[str, int]:
    """Copy all documents, pgvector chunks, controls, immutable decisions, traces, and evals."""
    src = Database(sqlite_path)
    dst = PostgresDatabase(pg_url)
    copied = {
        "controls": 0,
        "documents": 0,
        "chunks": 0,
        "audit_decisions": 0,
        "agent_threads": 0,
        "traces": 0,
        "spans": 0,
        "eval_runs": 0,
    }
    try:
        for ctrl in src.list_controls():
            dst.upsert_control(ctrl)
            copied["controls"] += 1

        docs = src.list_documents()
        all_chunks = src.get_all_chunks()
        chunks_by_doc: dict[str, list[dict[str, Any]]] = {}
        for ch in all_chunks:
            chunks_by_doc.setdefault(ch["doc_id"], []).append(
                {
                    "id": ch["chunk_id"],
                    "chunk_index": ch["chunk_index"],
                    "locator": ch["locator"],
                    "content": ch["content"],
                    "token_count": ch["token_count"],
                    "embedding": json.loads(ch["embedding_json"]),
                }
            )

        for doc in docs:
            dst.upsert_document(doc)
            doc_chunks = chunks_by_doc.get(doc["id"], [])
            if doc_chunks:
                dst.replace_document_chunks(doc["id"], doc["title"], doc_chunks)
                copied["chunks"] += len(doc_chunks)
            copied["documents"] += 1

        existing_ids = {d["id"] for d in dst.list_audit_decisions(limit=5000)}
        for dec in reversed(src.list_audit_decisions(limit=5000)):
            if dec["id"] in existing_ids:
                continue
            dst.insert_audit_decision(
                decision_id=dec["id"],
                thread_id=dec["thread_id"],
                checkpoint_id=dec.get("checkpoint_id", ""),
                payload_sha256=dec.get("payload_sha256", ""),
                control_code=dec["control_code"],
                ai_proposed_posture=dec.get("ai_proposed_posture", ""),
                posture=dec["posture"],
                human_override=bool(dec.get("human_override", False)),
                action_required=dec.get("action_required", "none_compliant"),
                approved=bool(dec["approved"]),
                reviewer=dec["reviewer"],
                note=dec["note"],
                citations=dec.get("citations", []),
                created_at=dec.get("created_at"),
            )
            copied["audit_decisions"] += 1

        for thr in src.list_agent_threads(include_eval=True, limit=5000):
            dst.upsert_agent_thread(
                thread_id=thr["thread_id"],
                status=thr["status"],
                control_code=thr.get("control_code"),
                query=thr["query"],
                interrupt_payload=thr.get("interrupt_payload"),
                result=thr.get("result"),
            )
            copied["agent_threads"] += 1

        for tr in src.list_traces(limit=5000):
            spans = tr.pop("spans", [])
            dst.insert_trace(tr)
            copied["traces"] += 1
            for sp in spans:
                dst.insert_span(sp)
                copied["spans"] += 1

        for ev in src.list_eval_runs(limit=200):
            dst.insert_eval_run(
                run_id=ev["run_id"],
                summary=ev["summary"],
                ablation=ev["ablation"],
                bad_cases=ev["bad_cases"],
                results=ev["results"],
                created_at=ev.get("created_at"),
            )
            copied["eval_runs"] += 1

        for prof in src.list_org_profiles():
            dst.upsert_org_profile(prof)

        for scr in src.list_evidence_screenings():
            dst.upsert_evidence_screening(scr)

        dst.set_system_state("standards_version", str(src.get_standards_version()))
    finally:
        src.close()
        dst.close()
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate AlphaShield GRC SQLite DB to PostgreSQL")
    parser.add_argument("--sqlite", default="data/alphashield_mvp.db", help="Source SQLite DB path")
    parser.add_argument(
        "--pg-url",
        default=os.getenv("DATABASE_URL", ""),
        help="Target PostgreSQL URL (or set DATABASE_URL)",
    )
    args = parser.parse_args()
    if not args.pg_url:
        raise SystemExit("Provide --pg-url or set DATABASE_URL")
    stats = migrate_sqlite_to_postgres(args.sqlite, args.pg_url)
    print("Migration completed successfully:")
    for key, val in stats.items():
        print(f"  {key:16s}: {val}")


if __name__ == "__main__":
    main()
