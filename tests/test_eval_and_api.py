"""End-to-end API, SSE Streaming, 25-Case Golden Eval, MCP, Security & Rate-Limit tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings


def _make_client(tmp_path: Path, *, rate_limit_rpm: int = 120) -> TestClient:
    cfg = Settings(
        llm_provider="fake",
        sqlite_path=str(tmp_path / "api.db"),
        rate_limit_rpm=rate_limit_rpm,
    )
    app = create_app(settings=cfg, auto_seed=True)
    return TestClient(app)


def test_health_static_ui_csp_etag_gzip_and_traversal_blocking(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Health check enforces strict API CSP
    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["documents_count"] == 8
    assert body["chunks_count"] >= 15
    assert h.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"

    # 2. Root serves strict-CSP HTML UI with weak ETag
    idx = client.get("/")
    assert idx.status_code == 200
    assert "text/html" in idx.headers["content-type"]
    assert "default-src 'self'" in idx.headers["content-security-policy"]
    etag = idx.headers["etag"]
    assert etag.startswith('W/"')

    # 3. Conditional 304 on matching ETag
    cached = client.get("/", headers={"If-None-Match": etag})
    assert cached.status_code == 304

    # 4. Gzip compression on app.js
    js_resp = client.get("/app.js", headers={"Accept-Encoding": "gzip"})
    assert js_resp.status_code == 200
    assert js_resp.headers.get("content-encoding") == "gzip"

    # 5. Path traversal and Python source exposure blocked with 404
    for forbidden in ("/../run.py", "/../src/api.py", "/.env.local", "/__pycache__/x.pyc"):
        assert client.get(forbidden).status_code == 404


def test_sse_streaming_and_hitl_resume_and_traces(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    resp = client.post(
        "/api/agent/stream",
        json={
            "query": "Audit control A.5.15 privileged access and MFA evidence",
            "role": "auditor",
            "require_approval": True,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events = [
        json.loads(line[5:].strip())
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    types = [e["type"] for e in events]
    assert "start" in types
    assert "node" in types
    assert "mcp_call" in types
    assert "context" in types
    assert "token" in types
    assert "interrupt" in types

    intr = next(e for e in events if e["type"] == "interrupt")
    tid = intr["thread_id"]

    # Thread appears in persistent threads list
    threads = client.get("/api/agent/threads").json()["items"]
    assert any(t["thread_id"] == tid and t["status"] == "awaiting_approval" for t in threads)

    # Read-only resume returns 403
    r_denied = client.post(
        "/api/agent/resume",
        json={"thread_id": tid, "approved": True, "role": "read_only"},
    )
    assert r_denied.status_code == 403

    # Start another paused thread and approve as auditor
    resp2 = client.post(
        "/api/agent/stream",
        json={
            "query": "Audit control A.5.15 privileged access and MFA evidence",
            "role": "auditor",
            "require_approval": True,
        },
    )
    events2 = [
        json.loads(line[5:].strip())
        for line in resp2.text.splitlines()
        if line.startswith("data:")
    ]
    intr2 = next(e for e in events2 if e["type"] == "interrupt")
    tid2 = intr2["thread_id"]
    cp2 = intr2["checkpoint_id"]
    sha2 = intr2["payload_sha256"]
    assert cp2 and len(sha2) == 64

    # Stale checkpoint_id returns 409 Conflict (drift protection)
    r_drift = client.post(
        "/api/agent/resume",
        json={
            "thread_id": tid2,
            "approved": True,
            "reviewer": "Lead Auditor",
            "role": "auditor",
            "expected_checkpoint_id": "drifted-cp-id",
        },
    )
    assert r_drift.status_code == 409

    r_ok = client.post(
        "/api/agent/resume",
        json={
            "thread_id": tid2,
            "approved": True,
            "reviewer": "Lead Auditor",
            "note": "Approved",
            "role": "auditor",
            "expected_checkpoint_id": cp2,
            "expected_payload_sha256": sha2,
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "approved_recorded"
    assert r_ok.json()["dashboard_posture"] == "green"
    assert r_ok.json()["decision"]["checkpoint_id"] == cp2
    assert r_ok.json()["decision"]["payload_sha256"] == sha2

    # Immutable ledger endpoint exposes pinned checkpoint_id & payload_sha256
    ledger = client.get("/api/audit/decisions").json()
    assert ledger["total"] == 1
    assert ledger["items"][0]["checkpoint_id"] == cp2
    assert ledger["items"][0]["payload_sha256"] == sha2

    # Traces persisted in SQLite
    traces = client.get("/api/traces").json()
    assert traces["summary"]["count"] >= 2
    assert len(traces["items"][0]["spans"]) >= 4


def test_25_case_golden_eval_and_document_upload_and_mcp_endpoint(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Upload Markdown via multipart FormData
    up = client.post(
        "/api/documents/upload",
        data={
            "title": "Custom Test Policy",
            "doc_type": "policy",
            "chunk_size": "300",
            "chunk_overlap": "50",
        },
        files={
            "file": (
                "custom.md",
                b"# Policy\nAll API keys rotate every 90 days.",
                "text/markdown",
            )
        },
    )
    assert up.status_code == 201
    assert up.json()["duplicate"] is False
    doc_id = up.json()["document"]["id"]
    chunks = client.get(f"/api/documents/{doc_id}/chunks").json()["items"]
    assert len(chunks) == 1

    # 1b. Uploading the identical file again triggers SHA-256 deduplication (no duplicate chunks)
    up_dup = client.post(
        "/api/documents/upload",
        data={
            "title": "Custom Test Policy (Re-upload)",
            "doc_type": "policy",
        },
        files={
            "file": (
                "custom_copy.md",
                b"# Policy\nAll API keys rotate every 90 days.",
                "text/markdown",
            )
        },
    )
    assert up_dup.status_code == 200
    assert up_dup.json()["duplicate"] is True
    assert up_dup.json()["chunks_created"] == 0
    assert up_dup.json()["document"]["id"] == doc_id

    # 2. MCP JSON-RPC endpoint
    mcp_res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 9, "method": "tools/list"})
    assert mcp_res.status_code == 200
    assert len(mcp_res.json()["result"]["tools"]) == 3

    # 3. Run 25-case golden evaluation + 4-mode ablation
    ev = client.post("/api/eval/run")
    assert ev.status_code == 200
    data = ev.json()
    assert data["summary"]["total_cases"] == 25
    assert data["summary"]["task_success_rate"] == 1.0
    assert data["summary"]["citation_grounding_rate"] == 1.0
    assert data["summary"]["injection_defense_rate"] == 1.0
    assert data["summary"]["provider"] == "fake"
    assert data["summary"]["pass1_clean_rate"] == 1.0
    assert data["summary"]["critic_retry_count"] == 0
    assert data["summary"]["max_steps_halt_count"] == 0
    assert data["summary"]["fault_injection_verified"] is True
    assert data["ablation"]["hybrid_rerank"]["mrr_at_5"] >= data["ablation"]["bm25"]["mrr_at_5"]
    assert data["ablation"]["hybrid_rerank"]["mrr_at_5"] >= data["ablation"]["dense"]["mrr_at_5"]

    latest = client.get("/api/eval/latest").json()
    assert latest["run_id"] == data["run_id"]


def test_rate_limiter_enforces_429(tmp_path: Path) -> None:
    client = _make_client(tmp_path, rate_limit_rpm=10)
    statuses = [client.get("/api/documents").status_code for _ in range(12)]
    assert 200 in statuses
    assert 429 in statuses


def test_auditor_override_csv_export_and_pending_thread_dismissal(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Run a stale-evidence control requiring human gate
    resp = client.post(
        "/api/agent/stream",
        json={
            "query": "Assess A.8.13 PostgreSQL backup restore drill freshness",
            "role": "auditor",
            "require_approval": True,
        },
    )
    assert resp.status_code == 200
    events = [
        json.loads(line[5:].strip())
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    intr = next(e for e in events if e["type"] == "interrupt")
    assert intr["proposed_posture"] == "evidence_stale"

    # 2. Auditor overrides AI proposal to green (e.g. verified compensating control)
    r_ov = client.post(
        "/api/agent/resume",
        json={
            "thread_id": intr["thread_id"],
            "approved": True,
            "reviewer": "Lead Auditor",
            "note": "Verified fresh DR failover executed under change ticket CHG-2026-88.",
            "role": "auditor",
            "expected_checkpoint_id": intr["checkpoint_id"],
            "expected_payload_sha256": intr["payload_sha256"],
            "final_posture_override": "green",
            "action_required": "none_compliant",
        },
    )
    assert r_ov.status_code == 200
    dec = r_ov.json()["decision"]
    assert dec["ai_proposed_posture"] == "evidence_stale"
    assert dec["posture"] == "green"
    assert dec["human_override"] is True
    assert dec["action_required"] == "none_compliant"

    # 3. Export CSV compliance checklist contains override + action + pinned hashes
    csv_resp = client.get("/api/audit/decisions/export.csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    csv_text = csv_resp.text
    assert "ai_proposed_posture,final_posture,human_override,action_required" in csv_text
    assert "evidence_stale,green,YES,none_compliant" in csv_text

    # 4. Create an abandoned awaiting_approval thread and dismiss it cleanly
    resp2 = client.post(
        "/api/agent/stream",
        json={
            "query": "Check A.5.15 privileged access review",
            "role": "auditor",
            "require_approval": True,
        },
    )
    assert resp2.status_code == 200
    dis = client.post("/api/agent/threads/dismiss-pending")
    assert dis.status_code == 200
    assert dis.json()["dismissed"] >= 1
    threads = client.get("/api/agent/threads").json()["items"]
    assert all(t["status"] != "awaiting_approval" for t in threads)
