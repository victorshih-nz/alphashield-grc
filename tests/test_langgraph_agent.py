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
    assert len(runtime2.db.list_audit_decisions()) == 1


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
