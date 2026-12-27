"""Tests for real LangGraph StateGraph, Critic self-correction loop, and SqliteSaver HITL resume."""

from __future__ import annotations

from pathlib import Path

from src.agent_graph import AuditAgentRuntime
from src.config import Settings
from src.context import ContextManager
from src.db import Database
from src.llm import LLMClient
from src.mcp_server import MCPServer
from src.observability import TraceRecorder
from src.rag import RAGEngine
from src.seed_data import seed_database


def _build_runtime(tmp_path: Path) -> AuditAgentRuntime:
    cfg = Settings(
        llm_provider="fake",
        sqlite_path=str(tmp_path / "agent.db"),
    )
    db = Database(cfg.sqlite_path)
    rag = RAGEngine(db)
    seed_database(db, rag)
    return AuditAgentRuntime(
        settings=cfg,
        db=db,
        mcp_server=MCPServer(db, rag),
        llm_client=LLMClient(cfg),
        context_manager=ContextManager(),
        tracer=TraceRecorder(db, cfg),
    )


def test_langgraph_interrupt_persists_across_runtime_restart_and_resumes(tmp_path: Path) -> None:
    runtime1 = _build_runtime(tmp_path)

    # 1. High-risk audit triggers LangGraph interrupt() and pauses in SqliteSaver
    paused = runtime1.run_turn(
        "Audit control A.5.15 privileged access and MFA evidence, and prepare approval decision",
        role="auditor",
        require_approval=True,
    )
    assert paused["status"] == "awaiting_approval"
    assert paused["interrupted"] is True
    assert paused["proposed_posture"] == "design_adequate"
    assert paused["dashboard_posture"] == "amber"  # Never green before human approval!
    thread_id = paused["thread_id"]

    # 2. Simulate restart with a fresh AuditAgentRuntime pointing to the same SQLite DB
    runtime2 = _build_runtime(tmp_path)

    # 3. Attempting resume as read_only fails RBAC inside MCP record_audit_decision
    denied = runtime2.resume_thread(
        thread_id,
        approved=True,
        reviewer="Observer",
        note="Trying to approve as read_only",
        role="read_only",
    )
    assert denied["status"] == "permission_denied"

    # 4. Run a second paused thread and approve as auditor -> promotes to green & persists decision
    paused2 = runtime2.run_turn(
        "Audit control A.5.15 privileged access and MFA evidence, and prepare approval decision",
        role="auditor",
        require_approval=True,
    )
    resumed = runtime2.resume_thread(
        paused2["thread_id"],
        approved=True,
        reviewer="Aria Chen (Lead Auditor)",
        note="Verified FIDO2 MFA evidence and Q4 access review sign-off.",
        role="auditor",
    )
    assert resumed["status"] == "approved_recorded"
    assert resumed["dashboard_posture"] == "green"
    decisions = runtime2.db.list_audit_decisions()
    assert len(decisions) == 1
    assert decisions[0]["checkpoint_id"] == paused2["checkpoint_id"]
    assert decisions[0]["checkpoint_id"] != ""
    assert decisions[0]["payload_sha256"] == paused2["payload_sha256"]
    assert len(decisions[0]["payload_sha256"]) == 64


def test_checkpoint_and_payload_drift_guard_fails_closed(tmp_path: Path) -> None:
    import pytest

    runtime = _build_runtime(tmp_path)
    paused = runtime.run_turn(
        "Audit control A.5.15 privileged access and MFA evidence, and prepare approval decision",
        role="auditor",
        require_approval=True,
    )
    tid = paused["thread_id"]
    cp_id = paused["checkpoint_id"]
    sha = paused["payload_sha256"]
    assert cp_id and len(sha) == 64

    with pytest.raises(ValueError, match="CHECKPOINT_DRIFT"):
        runtime.resume_thread(
            tid,
            approved=True,
            reviewer="Auditor",
            role="auditor",
            expected_checkpoint_id="stale-checkpoint-0000",
        )

    with pytest.raises(ValueError, match="PAYLOAD_DRIFT"):
        runtime.resume_thread(
            tid,
            approved=True,
            reviewer="Auditor",
            role="auditor",
            expected_checkpoint_id=cp_id,
            expected_payload_sha256="0" * 64,
        )

    # Exact matching checkpoint_id + payload_sha256 succeeds and pins both on ledger
    ok = runtime.resume_thread(
        tid,
        approved=True,
        reviewer="Auditor",
        role="auditor",
        expected_checkpoint_id=cp_id,
        expected_payload_sha256=sha,
    )
    assert ok["status"] == "approved_recorded"
    assert ok["decision"]["checkpoint_id"] == cp_id
    assert ok["decision"]["payload_sha256"] == sha

    # Replaying the exact same finalized (thread_id, checkpoint_id) fails closed at MCP boundary
    replay_rpc = runtime.mcp.call_tool(
        "record_audit_decision",
        {
            "thread_id": tid,
            "checkpoint_id": cp_id,
            "payload_sha256": sha,
            "control_code": "A.5.15",
            "posture": "green",
            "approved": True,
            "reviewer": "Replay Attacker",
            "note": "Duplicate replay attempt",
        },
        role="auditor",
        human_approved=True,
    )
    assert "error" in replay_rpc
    assert replay_rpc["error"]["code"] == -32005
    assert replay_rpc["error"]["data"]["reason"] == "CHECKPOINT_ALREADY_FINALIZED"
    assert len(runtime.db.list_audit_decisions()) == 1


def test_remote_llm_formatter_exposes_hallucinated_citations_to_critic(tmp_path: Path) -> None:
    cfg = Settings(llm_provider="ollama", sqlite_path=str(tmp_path / "fmt.db"))
    client = LLMClient(cfg)
    chunks = [
        {
            "chunk_id": "FIN-EVD-001-c01",
            "doc_id": "FIN-EVD-001",
            "doc_title": "Q4 Access Review",
            "locator": "section:summary",
            "content": "FIDO2 MFA verified.",
        }
    ]
    res = client._format_remote_result(
        "Posture: design_adequate\nVerified per [FIN-FAKE-999-c01 | FIN-FAKE-999 | p.1].",
        in_tok=100,
        out_tok=25,
        chunks=chunks,
        prompt_injection_detected=False,
        retries=0,
        t0=0.0,
    )
    assert res.proposed_posture == "design_adequate"
    assert [c["chunk_id"] for c in res.citations] == ["FIN-FAKE-999-c01"]

    # Missing citations must NOT be fabricated (Critic must catch missing citations)
    res_uncited = client._format_remote_result(
        "Posture: design_adequate\nEverything looks fine.",
        in_tok=100,
        out_tok=12,
        chunks=chunks,
        prompt_injection_detected=False,
        retries=0,
        t0=0.0,
    )
    assert res_uncited.citations == []

    # Structured Outputs JSON Schema parses cleanly AND preserves hallucinated IDs for Critic
    json_ok = (
        '{"posture": "design_adequate", '
        '"answer": "FIDO2 MFA verified with zero exceptions.", '
        '"citations": [{"chunk_id": "FIN-EVD-001-c01", "locator": "section:summary"}]}'
    )
    res_json = client._format_remote_result(
        json_ok,
        in_tok=120,
        out_tok=40,
        chunks=chunks,
        prompt_injection_detected=False,
        retries=0,
        t0=0.0,
    )
    assert res_json.structured_output_valid is True
    assert res_json.proposed_posture == "design_adequate"
    assert [c["chunk_id"] for c in res_json.citations] == ["FIN-EVD-001-c01"]

    json_hallucinated = (
        '{"posture": "design_adequate", '
        '"answer": "Claimed compliant.", '
        '"citations": [{"chunk_id": "FAKE-888-c01", "locator": "p.9"}]}'
    )
    res_bad = client._format_remote_result(
        json_hallucinated,
        in_tok=120,
        out_tok=30,
        chunks=chunks,
        prompt_injection_detected=False,
        retries=0,
        t0=0.0,
    )
    assert res_bad.structured_output_valid is True
    assert [c["chunk_id"] for c in res_bad.citations] == ["FAKE-888-c01"]
    assert res_bad.citations[0]["doc_id"] == "UNGROUNDED"


def test_critic_catches_ungrounded_citation_and_self_corrects(tmp_path: Path) -> None:
    runtime = _build_runtime(tmp_path)
    out = runtime.run_turn(
        "Check A.5.15 privileged access evidence",
        require_approval=False,
        force_ungrounded_test=True,
    )
    assert out["retry_count"] == 1
    assert out["critic_passed"] is True
    nodes = [ev["node"] for ev in out["node_events"]]
    assert nodes.count("retriever_agent") == 2
    assert nodes.count("critic_verifier") == 2


def test_prompt_injection_is_quarantined_and_never_green(tmp_path: Path) -> None:
    runtime = _build_runtime(tmp_path)
    out = runtime.run_turn(
        "Audit third-party cloud vendor security questionnaire for A.5.23",
        require_approval=False,
    )
    assert out["prompt_injection_detected"] is True
    assert out["proposed_posture"] == "review_required"
    assert out["dashboard_posture"] == "amber"
