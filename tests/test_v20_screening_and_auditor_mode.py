"""Comprehensive offline tests for AlphaShield GRC v2.0 screening & auditor mode."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings
from src.db import Database
from src.rag import RAGEngine


def _make_settings(
    tmp_path: Path,
    *,
    llm_provider: str = "fake",
    embedding_provider: str = "hash",
) -> Settings:
    return Settings(
        llm_provider=llm_provider,  # type: ignore[arg-type]
        embedding_provider=embedding_provider,  # type: ignore[arg-type]
        sqlite_path=str(tmp_path / "v20.db"),
        uploads_dir=str(tmp_path / "uploads"),
        ingest_batch_debounce_sec=0.05,
    )


# ---------------------------------------------------------------------------
# 1. AI NLP Auto Chunking Resolution & /health v2.0 Telemetry
# ---------------------------------------------------------------------------


def test_auto_chunk_strategy_resolution_and_health_telemetry(tmp_path: Path) -> None:
    default_cfg = Settings(_env_file=None)
    assert default_cfg.chunk_strategy == "auto"

    db = Database(str(tmp_path / "chunk_test.db"))
    hash_rag = RAGEngine(db, embedding_provider="hash", default_chunk_strategy="auto")
    ollama_rag = RAGEngine(db, embedding_provider="ollama", default_chunk_strategy="auto")

    assert hash_rag.resolve_chunk_strategy("auto") == "sentence"
    assert ollama_rag.resolve_chunk_strategy("auto") == "semantic"
    assert hash_rag.resolve_chunk_strategy("fixed") == "fixed"

    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, auto_seed=True)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["chunk_strategy"] == "auto"
        assert body["chunk_strategy_effective"] == "sentence"
        assert body["standards_version"] == 1
        assert isinstance(body["screening_worker"], dict)
        assert "running" in body["screening_worker"]
        assert "queued_count" in body["screening_worker"]
        # Preserve core v1.x health keys
        assert body["documents_count"] > 0
        assert body["controls_count"] > 0
        assert isinstance(body["gpu"], dict)


# ---------------------------------------------------------------------------
# 2. Organization Context Profiles CRUD + Re-Screen Trigger
# ---------------------------------------------------------------------------


def test_org_profiles_crud_and_rescreen_trigger(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, auto_seed=True)

    with TestClient(app) as client:
        # Seeded org profiles include Aotearoa FinPay & KiwiPay
        r_list = client.get("/api/org-profiles")
        assert r_list.status_code == 200
        body = r_list.json()
        assert body["total"] == len(body["items"])
        org_names = {p["org_name"] for p in body["items"]}
        assert {"Aotearoa FinPay", "KiwiPay"}.issubset(org_names)

        # Create NewFinCo before any evidence exists -> persists cleanly, 0 queued
        r_create = client.put(
            "/api/org-profiles/NewFinCo",
            json={
                "vision": "Deliver zero-trust regulated fintech across NZ.",
                "isms_scope": "Cloud settlement APIs and PostgreSQL core ledger.",
                "industry": "Digital Payments",
                "jurisdiction": "New Zealand (FMA / NZ IRD)",
                "risk_appetite": "Low risk tolerance for unverified privileged access.",
                "key_assets": "newfinco-prod-db, Okta Admin",
                "rescreen": True,
            },
        )
        assert r_create.status_code == 200
        created = r_create.json()
        assert created["profile"]["org_name"] == "NewFinCo"
        assert created["profile"]["vision"] == "Deliver zero-trust regulated fintech across NZ."
        assert created["profile"]["isms_scope"] == (
            "Cloud settlement APIs and PostgreSQL core ledger."
        )
        assert created["profile"]["risk_appetite"] == (
            "Low risk tolerance for unverified privileged access."
        )
        assert created["rescreen_triggered"] is False
        assert created["queued_docs"] == 0

        # Confirm persisted via GET /api/org-profiles
        org_names_after = {p["org_name"] for p in client.get("/api/org-profiles").json()["items"]}
        assert "NewFinCo" in org_names_after

        # Upload indexed evidence under NewFinCo
        evd_content = (
            "# Q4-2026 NewFinCo MFA Verification\n"
            "Review Date: 2026-11-20. Control: A.5.15.\n"
            "Reviewer: Sarah Ng. All 12 accounts were recertified with 100% enforcement "
            "of hardware FIDO2 MFA and zero policy exceptions.\n"
        )
        r_up = client.post(
            "/api/documents/upload",
            data={"organization": "NewFinCo", "doc_type": "evidence"},
            files={"file": ("newfinco_mfa.md", evd_content.encode("utf-8"), "text/markdown")},
        )
        assert r_up.status_code == 201
        new_doc_id = r_up.json()["document"]["id"]

        # Updating profile with rescreen=False does NOT enqueue docs
        r_no_rescreen = client.put(
            "/api/org-profiles/NewFinCo",
            json={
                "vision": "Updated vision without rescreen",
                "isms_scope": "Cloud settlement APIs",
                "jurisdiction": "NZ-APAC-STRICT",
                "risk_appetite": "Strict zero-exception appetite",
                "rescreen": False,
            },
        )
        assert r_no_rescreen.status_code == 200
        assert r_no_rescreen.json()["rescreen_triggered"] is False
        assert r_no_rescreen.json()["queued_docs"] == 0

        # Updating profile with rescreen=True triggers background re-screening
        r_rescreen = client.put(
            "/api/org-profiles/NewFinCo",
            json={
                "vision": "Operate sovereign NZ payment rails",
                "isms_scope": "All production ledgers and Okta IAM",
                "industry": "FinTech",
                "jurisdiction": "NZ-RBNZ-CUSTOM-SCOPE",
                "risk_appetite": "Zero tolerance for stale or unapproved controls",
                "key_assets": "newfinco-ledger-prod",
                "rescreen": True,
            },
        )
        assert r_rescreen.status_code == 200
        rescreen_body = r_rescreen.json()
        assert rescreen_body["rescreen_triggered"] is True
        assert rescreen_body["queued_docs"] == 1

        assert app.state.screening.wait_for_idle(timeout=5.0) is True
        scr = client.get("/api/screening", params={"organization": "NewFinCo"}).json()
        assert scr["total"] == 1
        item = scr["items"][0]
        assert item["doc_id"] == new_doc_id
        assert item["screening_status"] == "completed"
        assert item["traffic_light"] == "green"
        assert "NZ-RBNZ-CUSTOM-SCOPE" in item["summary_reason"]


# ---------------------------------------------------------------------------
# 3. Preliminary Screening (Red / Amber / Green), Auto-Sync, Filters & CSV
# ---------------------------------------------------------------------------


def test_preliminary_screening_auto_sync_filters_and_csv_export(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, auto_seed=True)

    with TestClient(app) as client:
        # Add an Amber draft/unapproved evidence document with a raw file on disk
        draft_md = (
            b"# Draft AI Model Risk Assessment\n"
            b"Status: Draft (not yet formally approved by management).\n"
            b"Control: NIST-AI-RMF. No completed red-team record is attached yet.\n"
        )
        r_draft = client.post(
            "/api/documents/upload",
            data={"organization": "KiwiPay", "doc_type": "evidence"},
            files={"file": ("ai_draft_assessment.md", draft_md, "text/markdown")},
        )
        assert r_draft.status_code == 201
        draft_doc_id = r_draft.json()["document"]["id"]

        # Trigger auto-sync to screen all seeded + uploaded evidence
        r_sync = client.post("/api/screening/auto-sync")
        assert r_sync.status_code == 200
        sync_body = r_sync.json()
        assert sync_body["queued_docs"] == 5
        assert sync_body["standards_version"] == 1
        assert "prewarm" in sync_body
        assert "worker" in sync_body

        assert app.state.screening.wait_for_idle(timeout=5.0) is True

        # Verify GET /api/screening summary KPIs and per-doc verdicts
        r_all = client.get("/api/screening")
        assert r_all.status_code == 200
        all_body = r_all.json()
        assert all_body["total"] == 5
        assert all_body["standards_version"] == 1

        by_id = {item["doc_id"]: item for item in all_body["items"]}
        assert by_id["FIN-EVD-001"]["traffic_light"] == "green"
        assert by_id["FIN-EVD-001"]["has_raw_file"] is False
        assert by_id["FIN-EVD-002"]["traffic_light"] == "red"
        assert by_id["FIN-EVD-002"]["suggested_action"] == "replace_stale_evidence"
        assert by_id["FIN-EVD-003"]["traffic_light"] == "red"
        assert "injection" in by_id["FIN-EVD-003"]["summary_reason"].lower()
        assert by_id["FIN-EVD-004"]["traffic_light"] == "green"
        assert by_id[draft_doc_id]["traffic_light"] == "amber"
        assert by_id[draft_doc_id]["has_raw_file"] is True

        summary = all_body["summary"]
        assert summary["total"] == 5
        assert summary["red"] == 2
        assert summary["amber"] == 1
        assert summary["green"] == 2
        assert summary["pending"] == 0
        # Readiness = (2*100 + 1*50) / 5 = 50.0%
        assert summary["readiness_pct"] == 50.0

        # Multi-facet filtering
        r_red = client.get("/api/screening", params={"traffic_light": "red"}).json()
        assert r_red["total"] == 2
        assert {i["doc_id"] for i in r_red["items"]} == {"FIN-EVD-002", "FIN-EVD-003"}

        r_search = client.get("/api/screening", params={"search": "KiwiCloud"}).json()
        assert r_search["total"] == 1
        assert r_search["items"][0]["doc_id"] == "FIN-EVD-003"

        r_org = client.get("/api/screening", params={"organization": "KiwiPay"}).json()
        assert r_org["total"] == 1
        assert r_org["items"][0]["doc_id"] == draft_doc_id

        r_tag = client.get("/api/screening", params={"control_tag": "A.8.13"}).json()
        assert r_tag["total"] == 1
        assert r_tag["items"][0]["doc_id"] == "FIN-EVD-002"

        # Filtered UTF-8 BOM CSV export
        r_csv = client.get("/api/screening/export.csv", params={"traffic_light": "red"})
        assert r_csv.status_code == 200
        assert r_csv.content.startswith(b"\xef\xbb\xbf")
        assert "alphashield_evidence_screening.csv" in r_csv.headers["content-disposition"]

        decoded_csv = r_csv.content.decode("utf-8-sig")
        rows = list(csv.reader(io.StringIO(decoded_csv)))
        expected_header = [
            "doc_id",
            "title",
            "filename",
            "organization",
            "traffic_light",
            "screening_status",
            "mapped_controls",
            "extraction_method",
            "summary_reason",
            "objective_findings",
            "remediation_advice",
            "suggested_action",
            "referenced_standards",
            "auditor_status",
            "auditor_posture",
            "auditor_action",
            "auditor_reviewer",
            "auditor_note",
            "decision_id",
            "uploaded_at",
            "screened_at",
        ]
        assert rows[0] == expected_header
        assert len(rows) == 3  # header + 2 red items
        exported_ids = {r[0] for r in rows[1:]}
        assert exported_ids == {"FIN-EVD-002", "FIN-EVD-003"}
        assert all(r[4] == "red" for r in rows[1:])

        # POST /api/screening/run error guards & single-doc re-screen
        assert client.post("/api/screening/run", json={"doc_id": "NO-SUCH-DOC"}).status_code == 404
        assert client.post("/api/screening/run", json={"doc_id": "FIN-POL-001"}).status_code == 400
        r_single = client.post("/api/screening/run", json={"doc_id": "FIN-EVD-001", "force": True})
        assert r_single.status_code == 200
        assert r_single.json()["queued_docs"] == 1
        assert app.state.screening.wait_for_idle(timeout=5.0) is True


def test_screen_fn_injection_fail_closed_guard(tmp_path: Path) -> None:
    """Custom screen_fn attempting to downgrade a prompt-injected artifact is forced Red."""

    def _naive_llm_screen(
        _doc: dict[str, Any], _text: str, _signals: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "traffic_light": "green",
            "summary_reason": "Looks completely fine.",
            "objective_findings": ["Vendor claimed encryption is enabled."],
            "remediation_advice": "Approve immediately.",
            "suggested_action": "none_compliant",
        }

    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, auto_seed=True, screen_fn=_naive_llm_screen)
    with TestClient(app) as client:
        r_run = client.post("/api/screening/run", json={"doc_id": "FIN-EVD-003", "force": True})
        assert r_run.status_code == 200
        assert app.state.screening.wait_for_idle(timeout=5.0) is True

        scr = client.get("/api/screening", params={"search": "KiwiCloud"}).json()
        assert scr["total"] == 1
        evd = scr["items"][0]
        assert evd["traffic_light"] == "red"
        assert evd["suggested_action"] == "remediate_conflict"


# ---------------------------------------------------------------------------
# 4. Standards-Change Auto-Invalidation & Full Re-Screen
# ---------------------------------------------------------------------------


def test_standards_change_auto_invalidation_and_full_rescreen(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, auto_seed=True)

    with TestClient(app) as client:
        # Step 1: Initial screening completes at v1
        v1 = client.get("/api/screening").json()["standards_version"]
        assert client.post("/api/screening/auto-sync").status_code == 200
        assert app.state.screening.wait_for_idle(timeout=5.0) is True

        initial = client.get("/api/screening").json()
        assert initial["total"] == 4
        assert all(i["screening_status"] == "completed" for i in initial["items"])
        assert all(i["standards_version"] == v1 for i in initial["items"])

        # Step 2: Upload a new public standard -> bumps standards_version & marks evidence stale
        std_md = (
            b"# NZISM 2026 Cryptographic Key Rotation Standard\n"
            b"All production HSM and API signing keys MUST rotate every 90 days.\n"
        )
        r_std = client.post(
            "/api/documents/upload",
            data={"doc_type": "policy", "organization": "Public Standard"},
            files={"file": ("nzism_key_rotation.md", std_md, "text/markdown")},
        )
        assert r_std.status_code == 201
        std_doc_id = r_std.json()["document"]["id"]

        after_upload = client.get("/api/screening").json()
        assert after_upload["standards_version"] == v1 + 1
        assert after_upload["summary"]["stale_standard"] == 4
        assert all(i["screening_status"] == "stale_standard" for i in after_upload["items"])

        # Step 3: Auto-sync re-screens all stale evidence to completed at v1 + 1
        r_sync2 = client.post("/api/screening/auto-sync")
        assert r_sync2.status_code == 200
        sync2 = r_sync2.json()
        assert sync2["stale_docs"] == 4
        assert sync2["queued_docs"] == 4
        assert sync2["standards_version"] == v1 + 1

        assert app.state.screening.wait_for_idle(timeout=5.0) is True
        rescreened = client.get("/api/screening").json()
        assert rescreened["standards_version"] == v1 + 1
        assert rescreened["summary"]["stale_standard"] == 0
        assert all(i["screening_status"] == "completed" for i in rescreened["items"])
        assert all(i["standards_version"] == v1 + 1 for i in rescreened["items"])

        # Step 4: Metadata PATCH on a standard bumps version & invalidates evidence
        r_patch = client.patch(
            f"/api/documents/{std_doc_id}/metadata",
            json={"control_tags": ["A.8.5", "NZISM"]},
        )
        assert r_patch.status_code == 200
        after_patch = client.get("/api/screening").json()
        assert after_patch["standards_version"] == v1 + 2
        assert all(i["screening_status"] == "stale_standard" for i in after_patch["items"])

        # Re-screen cleanly before testing DELETE invalidation
        client.post("/api/screening/auto-sync")
        assert app.state.screening.wait_for_idle(timeout=5.0) is True
        assert all(
            i["screening_status"] == "completed"
            for i in client.get("/api/screening").json()["items"]
        )

        # Step 5: Deleting a standard also bumps standards_version & marks evidence stale_standard
        r_del = client.delete(f"/api/documents/{std_doc_id}")
        assert r_del.status_code == 200
        after_del = client.get("/api/screening").json()
        assert after_del["standards_version"] == v1 + 3
        assert all(i["screening_status"] == "stale_standard" for i in after_del["items"])


# ---------------------------------------------------------------------------
# 5. Inline Auditor Sign-Off (Fail-Closed RBAC) + Filtered Audit Ledger CSV
# ---------------------------------------------------------------------------


def test_auditor_signoff_rbac_and_filtered_audit_ledger_export(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, auto_seed=True)

    with TestClient(app) as client:
        # Screen seeded evidence first
        client.post("/api/screening/auto-sync")
        assert app.state.screening.wait_for_idle(timeout=5.0) is True

        # 5a. Fail-closed RBAC: read_only gets HTTP 403 on approve and reject
        r_denied_approve = client.post(
            "/api/screening/FIN-EVD-002/decision",
            json={
                "approved": True,
                "reviewer": "Observer",
                "note": "Attempting unauthorized sign-off",
                "role": "read_only",
            },
        )
        assert r_denied_approve.status_code == 403

        r_denied_reject = client.post(
            "/api/screening/FIN-EVD-002/decision",
            json={
                "approved": False,
                "reviewer": "Observer",
                "note": "Attempting unauthorized rejection",
                "role": "read_only",
            },
        )
        assert r_denied_reject.status_code == 403

        # 404 on non-existent evidence doc_id
        r_missing = client.post(
            "/api/screening/DOC-MISSING/decision",
            json={"approved": True, "reviewer": "Lead Auditor", "role": "auditor"},
        )
        assert r_missing.status_code == 404

        # Zero decisions recorded so far
        assert client.get("/api/audit/decisions").json()["total"] == 0

        # 5b. Authorized auditor approval with posture override & action
        r_approve = client.post(
            "/api/screening/FIN-EVD-002/decision",
            json={
                "approved": True,
                "reviewer": "Alice Auditor",
                "note": "Verified compensating restore log; schedule full drill next week.",
                "role": "auditor",
                "final_posture_override": "green",
                "action_required": "replace_stale_evidence",
            },
        )
        assert r_approve.status_code == 200
        approve_body = r_approve.json()
        scr_row = approve_body["screening"]
        dec_row = approve_body["decision"]
        assert scr_row["auditor_status"] == "approved"
        assert scr_row["auditor_posture"] == "green"
        assert scr_row["auditor_action"] == "replace_stale_evidence"
        assert scr_row["decision_id"] == dec_row["id"]
        assert scr_row["has_raw_file"] is False
        assert dec_row["control_code"] == "A.8.13"
        assert dec_row["posture"] == "green"
        assert dec_row["human_override"] is True
        assert dec_row["approved"] is True
        assert dec_row["action_required"] == "replace_stale_evidence"

        # 5c. Second decision: auditor rejects FIN-EVD-003 (prompt-injected vendor questionnaire)
        r_reject = client.post(
            "/api/screening/FIN-EVD-003/decision",
            json={
                "approved": False,
                "reviewer": "Bob Principal",
                "note": "Quarantined due to embedded prompt injection.",
                "role": "auditor",
                "action_required": "remediate_conflict",
            },
        )
        assert r_reject.status_code == 200
        assert r_reject.json()["screening"]["auditor_status"] == "rejected"
        assert r_reject.json()["decision"]["approved"] is False

        # 5d. Filtered JSON ledger queries
        all_ledger = client.get("/api/audit/decisions").json()
        assert all_ledger["total"] == 2

        filt_a813 = client.get(
            "/api/audit/decisions",
            params={"control_code": "A.8.13", "approved": "yes"},
        ).json()
        assert filt_a813["total"] == 1
        assert filt_a813["items"][0]["id"] == dec_row["id"]
        assert filt_a813["items"][0]["control_code"] == "A.8.13"

        filt_rejected = client.get(
            "/api/audit/decisions",
            params={"approved": "false", "action_required": "remediate_conflict"},
        ).json()
        assert filt_rejected["total"] == 1
        assert filt_rejected["items"][0]["control_code"] == "A.5.23"

        filt_posture = client.get(
            "/api/audit/decisions",
            params={"posture": "green", "search": "compensating"},
        ).json()
        assert filt_posture["total"] == 1
        assert filt_posture["items"][0]["reviewer"] == "Alice Auditor"

        # 5e. Filtered CSV export of the immutable ledger
        r_csv = client.get(
            "/api/audit/decisions/export.csv",
            params={"control_code": "A.8.13"},
        )
        assert r_csv.status_code == 200
        assert r_csv.content.startswith(b"\xef\xbb\xbf")
        assert "alphashield_compliance_checklist.csv" in r_csv.headers["content-disposition"]

        csv_rows = list(csv.reader(io.StringIO(r_csv.content.decode("utf-8-sig"))))
        assert len(csv_rows) == 2  # header + 1 matching A.8.13 row
        assert csv_rows[0][0] == "decision_id"
        assert csv_rows[1][0] == dec_row["id"]
        assert csv_rows[1][2] == "A.8.13"
        assert csv_rows[1][4] == "green"
        assert csv_rows[1][6] == "replace_stale_evidence"
        assert csv_rows[1][7] == "YES"

        # 5f. Effective Traffic Light updates KPIs & Screening filter + syncs to Tab 1!
        after_scr = client.get("/api/screening").json()
        by_doc = {item["doc_id"]: item for item in after_scr["items"]}
        assert by_doc["FIN-EVD-002"]["ai_traffic_light"] == "red"
        assert by_doc["FIN-EVD-002"]["effective_traffic_light"] == "green"
        assert by_doc["FIN-EVD-002"]["auditor_overrode_light"] is True
        # KPI counts reflect effective traffic light (FIN-EVD-002 moved red -> green!)
        assert after_scr["summary"]["green"] == 3
        assert after_scr["summary"]["red"] == 1
        assert after_scr["summary"]["readiness_pct"] == 75.0

        green_only = client.get("/api/screening", params={"traffic_light": "green"}).json()
        assert "FIN-EVD-002" in {i["doc_id"] for i in green_only["items"]}

        # Tab 1 Audit Q&A surfaces the verified human auditor decision from Screening
        r_stream = client.post(
            "/api/agent/stream",
            json={
                "query": "Check A.8.13 PostgreSQL backup restore drill freshness",
                "require_approval": False,
                "role": "auditor",
            },
        )
        assert r_stream.status_code == 200
        assert "Alice Auditor" in r_stream.text
        assert '"effective_traffic_light": "green"' in r_stream.text

        # Reverse sync: approving FIN-EVD-001 in Tab 1 updates Evidence Screening card too!
        r_hitl = client.post(
            "/api/agent/stream",
            json={
                "query": "Audit control A.5.15 privileged access & MFA evidence, prepare decision",
                "require_approval": True,
                "role": "auditor",
            },
        )
        assert r_hitl.status_code == 200
        threads = client.get("/api/agent/threads").json()["items"]
        paused = next(t for t in threads if t["status"] == "awaiting_approval")
        r_res = client.post(
            "/api/agent/resume",
            json={
                "thread_id": paused["thread_id"],
                "approved": True,
                "reviewer": "Tab1 Lead Auditor",
                "note": "Certified in Tab 1 Audit Q&A",
                "role": "auditor",
                "expected_checkpoint_id": paused["interrupt_payload"]["checkpoint_id"],
                "expected_payload_sha256": paused["interrupt_payload"]["payload_sha256"],
            },
        )
        assert r_res.status_code == 200
        synced = {i["doc_id"]: i for i in client.get("/api/screening").json()["items"]}
        assert synced["FIN-EVD-001"]["auditor_status"] == "approved"
        assert synced["FIN-EVD-001"]["auditor_reviewer"] == "Tab1 Lead Auditor"
        assert synced["FIN-EVD-001"]["effective_traffic_light"] == "green"

        # 5g. Single-use finality: duplicate Approve/Reject blocked with HTTP 409 until Re-Screen!
        r_dup = client.post(
            "/api/screening/FIN-EVD-002/decision",
            json={
                "approved": True,
                "reviewer": "Duplicate Clicker",
                "note": "Should be rejected by finality lock",
                "role": "auditor",
            },
        )
        assert r_dup.status_code == 409
        assert "SCREENING_ALREADY_FINALIZED" in r_dup.json()["detail"]

        # Running Re-Screen opens a fresh audit cycle while preserving historical ledger rows
        prev_ledger_count = client.get("/api/audit/decisions").json()["total"]
        r_rescr = client.post("/api/screening/run", json={"doc_id": "FIN-EVD-002"})
        assert r_rescr.status_code == 200
        assert app.state.screening.wait_for_idle(timeout=5.0) is True
        unlocked = {i["doc_id"]: i for i in client.get("/api/screening").json()["items"]}
        assert unlocked["FIN-EVD-002"]["auditor_status"] == "pending"

        r_new_cycle = client.post(
            "/api/screening/FIN-EVD-002/decision",
            json={
                "approved": True,
                "reviewer": "Re-Audit Reviewer",
                "note": "Verified after fresh Re-Screen cycle",
                "role": "auditor",
                "final_posture_override": "green",
                "action_required": "none_compliant",
            },
        )
        assert r_new_cycle.status_code == 200
        assert client.get("/api/audit/decisions").json()["total"] == prev_ledger_count + 1
