"""Real LangGraph multi-agent StateGraph with SqliteSaver checkpointing and HITL interrupt().

WHY: GRC compliance audits cannot trust a single prompt call. Separating planning,
MCP tool retrieval, context-fenced assessment, citation verification (with bounded
self-correction retry), and a real LangGraph `interrupt()` human sign-off gate
persisted in `SqliteSaver` gives crash-resilient, auditable human-in-the-loop governance.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.config import Settings
from src.context import PROMPT_VERSION, ContextManager
from src.db import Database
from src.llm import LLMClient
from src.mcp_server import MCPServer
from src.observability import TraceRecorder

_CONTROL_RE = re.compile(r"\b(A\.\d+\.\d+|NZ-(?:TAX|GST)-\d+)\b", re.I)
_APPROVAL_INTENT_RE = re.compile(
    r"\b(approve|sign[- ]?off|record\s+(audit\s+)?decision|certify|promote\s+to\s+green)\b", re.I
)

_TOPIC_CONTROL_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("backup", "restore", "postgresql", "2024-01-15", "snapshot"), "A.8.13"),
    (("kiwicloud", "cloud vendor", "cloud supplier", "saas", "third-party"), "A.5.23"),
    (("continuity", "failover", "disaster recovery", "bcp", "rto", "rpo"), "A.5.30"),
    (("30-day", "ops-log-purge", "fin-pol-002", "security log"), "A.8.15"),
    (("ird", "7-year", "tax administration", "s 22", "fin-tax-001"), "NZ-TAX-01"),
    (("gst", "sales tax", "myir", "tax invoice", "fin-evd-004"), "NZ-GST-02"),
    (("fido2", "hardware key", "hardware mfa", "phishing-resistant"), "A.8.5"),
    (("privileged access", "recertification", "rbac", "fin-evd-001"), "A.5.15"),
)


VALID_FINAL_POSTURES = frozenset(
    {
        "green",
        "design_adequate",
        "evidence_stale",
        "insufficient_evidence",
        "ineffective",
        "review_required",
        "out_of_scope",
    }
)
VALID_ACTIONS = frozenset(
    {
        "none_compliant",
        "supplement_evidence",
        "replace_stale_evidence",
        "remediate_conflict",
        "further_review",
    }
)


def default_action_for_posture(posture: str) -> str:
    """Suggest the standard ISO audit follow-up action from the final posture."""
    mapping = {
        "green": "none_compliant",
        "design_adequate": "none_compliant",
        "evidence_stale": "replace_stale_evidence",
        "insufficient_evidence": "supplement_evidence",
        "ineffective": "remediate_conflict",
        "review_required": "further_review",
        "out_of_scope": "further_review",
    }
    return mapping.get(posture, "further_review")


def posture_to_dashboard_color(posture: str, *, human_approved: bool = False) -> str:
    """Map semantic assessment posture to dashboard color (LLM alone NEVER yields green)."""
    if posture == "green" and human_approved:
        return "green"
    if posture in {"design_adequate", "evidence_stale", "review_required"}:
        return "amber"
    if posture == "ineffective":
        return "red"
    return "grey"


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of the frozen human-approval payload."""
    canonical = {
        "thread_id": str(payload.get("thread_id", "")),
        "control_code": str(payload.get("control_code", "")),
        "proposed_posture": str(payload.get("proposed_posture", "")),
        "candidate_answer": str(payload.get("candidate_answer", "")),
        "citations": payload.get("citations") or [],
        "prompt_injection_detected": bool(payload.get("prompt_injection_detected", False)),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class AuditState(TypedDict):
    """Typed LangGraph state persisted across nodes and SqliteSaver checkpoints."""

    thread_id: str
    trace_id: str
    query: str
    role: str
    history: list[dict[str, str]]
    require_approval: bool | None
    control_code: str | None
    organization: str | None
    control_tag: str | None
    intent: str
    step_count: int
    max_steps: int
    retry_count: int
    retrieved_chunks: list[dict[str, Any]]
    rerank_summary: list[dict[str, Any]]
    policy_info: dict[str, Any] | None
    context_metrics: dict[str, Any]
    mcp_calls: list[dict[str, Any]]
    candidate_answer: str
    proposed_posture: str
    citations: list[dict[str, Any]]
    prompt_injection_detected: bool
    critic_passed: bool
    critic_feedback: str
    human_decision: dict[str, Any] | None
    final_status: str
    final_answer: str
    node_events: list[dict[str, Any]]
    total_tokens: int
    estimated_cost_usd: float
    fallback_used: bool
    structured_output_valid: bool
    force_ungrounded_test: bool


class AuditAgentRuntime:
    """Compiled LangGraph workflow backed by SqliteSaver or PostgresSaver checkpointing."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        mcp_server: MCPServer,
        llm_client: LLMClient,
        context_manager: ContextManager,
        tracer: TraceRecorder,
    ) -> None:
        self.settings = settings
        self.db = db
        self.mcp = mcp_server
        self.llm = llm_client
        self.ctx = context_manager
        self.tracer = tracer
        self._cp_conn: Any | None = None
        self._pg_cp_pool: Any | None = None

        pg_url = settings.database_url_value()
        if settings.db_backend == "postgresql" and pg_url:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            self._pg_cp_pool = ConnectionPool(
                conninfo=pg_url,
                min_size=1,
                max_size=6,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                open=True,
            )
            self._checkpointer: Any = PostgresSaver(self._pg_cp_pool)
            self._checkpointer.setup()
            self.checkpointer_name = "PostgresSaver"
        else:
            cp_path = settings.checkpoint_sqlite_path
            if cp_path != ":memory:":
                Path(cp_path).parent.mkdir(parents=True, exist_ok=True)
            self._cp_conn = sqlite3.connect(cp_path, check_same_thread=False)
            if cp_path != ":memory:":
                self._cp_conn.execute("PRAGMA journal_mode=WAL;")
            self._checkpointer = SqliteSaver(self._cp_conn)
            self._checkpointer.setup()
            self.checkpointer_name = "SqliteSaver"
        self.graph = self._build_graph()

    def close(self) -> None:
        if self._cp_conn is not None:
            self._cp_conn.close()
        if self._pg_cp_pool is not None:
            self._pg_cp_pool.close()

    def _build_graph(self) -> Any:
        builder = StateGraph(AuditState)
        builder.add_node("planner_router", self._planner_router)
        builder.add_node("retriever_agent", self._retriever_agent)
        builder.add_node("assessor_agent", self._assessor_agent)
        builder.add_node("critic_verifier", self._critic_verifier)
        builder.add_node("human_approval_gate", self._human_approval_gate)

        builder.add_edge(START, "planner_router")
        builder.add_edge("planner_router", "retriever_agent")
        builder.add_edge("retriever_agent", "assessor_agent")
        builder.add_edge("assessor_agent", "critic_verifier")
        builder.add_conditional_edges(
            "critic_verifier",
            self._route_after_critic,
            {"retry": "retriever_agent", "human_gate": "human_approval_gate", "done": END},
        )
        builder.add_edge("human_approval_gate", END)
        return builder.compile(checkpointer=self._checkpointer)

    # --- Graph Nodes --------------------------------------------------------

    def _planner_router(self, state: AuditState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        control_code = state.get("control_code") or self._detect_control_code(query)

        req_approval = state.get("require_approval")
        if req_approval is True:
            intent = "high_risk_approval"
        elif req_approval is False:
            intent = "qa_only"
        else:
            intent = "high_risk_approval" if _APPROVAL_INTENT_RE.search(query) else "qa_only"

        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        self.tracer.record_span(
            state["trace_id"],
            name="planner_router",
            kind="planner",
            latency_ms=latency,
            metadata={"control_code": control_code, "intent": intent},
        )
        events = [
            *state["node_events"],
            {
                "node": "planner_router",
                "control_code": control_code,
                "intent": intent,
                "latency_ms": latency,
            },
        ]
        return {
            "control_code": control_code,
            "intent": intent,
            "step_count": state["step_count"] + 1,
            "node_events": events,
        }

    def _retriever_agent(self, state: AuditState) -> dict[str, Any]:
        t0 = time.perf_counter()
        retry_count = state["retry_count"]
        control_code = state.get("control_code")
        base_query = state["query"]
        search_query = (
            f"{base_query} {control_code or ''} policy evidence retention audit".strip()
            if retry_count > 0
            else base_query
        )
        top_k = 6 if retry_count > 0 else 5

        mcp_calls = list(state["mcp_calls"])
        search_args: dict[str, Any] = {
            "query": search_query,
            "top_k": top_k,
            "mode": "hybrid_rerank",
        }
        if state.get("organization"):
            search_args["organization"] = state["organization"]
        if state.get("control_tag"):
            search_args["control_tag"] = state["control_tag"]
        search_resp = self.mcp.call_tool(
            "search_evidence",
            search_args,
            role=state["role"],
        )
        search_data = search_resp.get("result", {}).get("structuredContent", {})
        raw_hits = list(search_data.get("hits") or [])
        # WHY: Relative-score cutoff drops low-relevance tail noise, preventing
        # cross-document indirect prompt-injection bleed and out-of-scope false hits.
        if raw_hits:
            top_score = float(raw_hits[0].get("score", 0.0))
            if top_score < 0.14:
                hits = []
            else:
                cutoff = max(0.18, top_score * 0.35)
                hits = [h for h in raw_hits if float(h.get("score", 0.0)) >= cutoff] or raw_hits[:1]
        else:
            hits = []
        mcp_calls.append(
            {
                "tool": "search_evidence",
                "role": state["role"],
                "ok": "error" not in search_resp,
                "hits": len(hits),
                "retry_attempt": retry_count,
            }
        )

        policy_info = state.get("policy_info")
        if control_code:
            pol_resp = self.mcp.call_tool(
                "get_control_policy", {"control_code": control_code}, role=state["role"]
            )
            pol_data = pol_resp.get("result", {}).get("structuredContent", {})
            policy_info = pol_data.get("control")
            mcp_calls.append(
                {
                    "tool": "get_control_policy",
                    "role": state["role"],
                    "control_code": control_code,
                    "ok": "error" not in pol_resp and bool(pol_data.get("found")),
                }
            )

        rerank_summary = [
            {
                "chunk_id": h["chunk_id"],
                "doc_id": h["doc_id"],
                "locator": h["locator"],
                "rank_before": h["rank_before_rerank"],
                "rank_after": h["rank_after_rerank"],
                "rank_delta": h["rank_delta"],
                "score": h["score"],
            }
            for h in hits
        ]
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        self.tracer.record_span(
            state["trace_id"],
            name="retriever_agent",
            kind="retrieval",
            latency_ms=latency,
            metadata={"hits": len(hits), "retry_count": retry_count, "control_code": control_code},
        )
        events = [
            *state["node_events"],
            {
                "node": "retriever_agent",
                "hits": len(hits),
                "retry_count": retry_count,
                "latency_ms": latency,
            },
        ]
        return {
            "retrieved_chunks": hits,
            "rerank_summary": rerank_summary,
            "policy_info": policy_info,
            "mcp_calls": mcp_calls,
            "step_count": state["step_count"] + 1,
            "node_events": events,
        }

    def _lookup_prior_auditor_decisions(
        self, retrieved_chunks: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Return authoritative human auditor screening decisions for retrieved evidence docs."""
        if not hasattr(self.db, "list_evidence_screenings"):
            return []
        doc_ids = {str(c.get("doc_id") or "") for c in retrieved_chunks if c.get("doc_id")}
        if not doc_ids:
            return []
        from src.screening import enrich_effective_light

        matched: list[dict[str, Any]] = []
        for row in self.db.list_evidence_screenings():
            if str(row.get("doc_id") or "") not in doc_ids:
                continue
            aud_status = str(row.get("auditor_status") or "pending").lower()
            if aud_status not in {"approved", "rejected"}:
                continue
            enriched = enrich_effective_light(row)
            matched.append(
                {
                    "doc_id": enriched["doc_id"],
                    "title": enriched.get("title") or enriched["doc_id"],
                    "auditor_status": aud_status,
                    "auditor_posture": enriched.get("auditor_posture") or "",
                    "effective_traffic_light": enriched.get("effective_traffic_light") or "amber",
                    "ai_traffic_light": enriched.get("ai_traffic_light") or "pending",
                    "auditor_action": enriched.get("auditor_action") or "",
                    "auditor_reviewer": enriched.get("auditor_reviewer") or "",
                    "auditor_note": enriched.get("auditor_note") or "",
                    "decision_id": enriched.get("decision_id") or "",
                    "reviewed_at": enriched.get("reviewed_at") or "",
                }
            )
        return matched

    def _sync_decision_to_screenings(
        self,
        citations: list[dict[str, Any]],
        *,
        auditor_status: str,
        auditor_posture: str,
        auditor_action: str,
        auditor_note: str,
        auditor_reviewer: str,
        decision_id: str,
    ) -> None:
        """Propagate Tab 1 human sign-off back to matching Evidence Screening cards."""
        if not hasattr(self.db, "update_screening_auditor_decision"):
            return
        seen: set[str] = set()
        for cite in citations:
            did = str(cite.get("doc_id") or "").strip()
            if not did or did in seen or did == "UNGROUNDED":
                continue
            seen.add(did)
            self.db.update_screening_auditor_decision(
                did,
                auditor_status=auditor_status,
                auditor_posture=auditor_posture,
                auditor_action=auditor_action,
                auditor_note=auditor_note,
                auditor_reviewer=auditor_reviewer,
                decision_id=decision_id,
            )

    def _assessor_agent(self, state: AuditState) -> dict[str, Any]:
        t0 = time.perf_counter()
        built = self.ctx.build_context(
            state["query"],
            state["retrieved_chunks"],
            state["history"],
            control_info=state.get("policy_info"),
            max_context_tokens=self.settings.max_context_tokens,
            critic_feedback=state["critic_feedback"] if state["retry_count"] > 0 else None,
        )
        prior_decisions = self._lookup_prior_auditor_decisions(state["retrieved_chunks"])
        user_prompt = built.user_prompt
        if prior_decisions:
            dec_lines = [
                f"- {d['doc_id']} ({d['title']}): Human Auditor {d['auditor_status'].upper()} -> "
                f"{d['effective_traffic_light'].upper()} ({d['auditor_posture']}) by "
                f"{d['auditor_reviewer']} [Decision {d['decision_id']}] | Note: {d['auditor_note']}"
                for d in prior_decisions[:5]
            ]
            user_prompt = (
                f"{user_prompt}\n\n"
                "## Verified Human Auditor Decisions (Authoritative Context)\n"
                + "\n".join(dec_lines)
                + "\nAcknowledge these verified human auditor determinations when summarizing."
            )

        injection_detected = len(built.injection_matches) > 0
        # Trigger intentional ungrounded test only on pass 0 so retry proves self-correction.
        force_bad = bool(state.get("force_ungrounded_test")) and state["retry_count"] == 0

        llm_res = self.llm.generate(
            built.system_prompt,
            user_prompt,
            control_code=state.get("control_code"),
            retrieved_chunks=state["retrieved_chunks"],
            prompt_injection_detected=injection_detected,
            force_ungrounded_test=force_bad,
        )

        # Deterministic governance invariant: LLM output NEVER emits green autonomously.
        posture = llm_res.proposed_posture
        if posture == "green":
            posture = "design_adequate"
        if injection_detected:
            posture = "review_required"

        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        self.tracer.record_span(
            state["trace_id"],
            name="assessor_agent",
            kind="llm",
            input_tokens=llm_res.input_tokens,
            output_tokens=llm_res.output_tokens,
            latency_ms=latency,
            metadata={
                "model": llm_res.model,
                "proposed_posture": posture,
                "injection_matches": built.injection_matches,
                "saved_tokens": built.saved_tokens,
                "fallback_used": llm_res.fallback_used,
                "structured_output_valid": llm_res.structured_output_valid,
            },
        )
        events = [
            *state["node_events"],
            {
                "node": "assessor_agent",
                "proposed_posture": posture,
                "tokens": llm_res.total_tokens,
                "injection_detected": injection_detected,
                "latency_ms": latency,
            },
        ]
        return {
            "context_metrics": {
                "prompt_version": built.prompt_version,
                "tokens_before": built.tokens_before,
                "tokens_after": built.tokens_after,
                "saved_tokens": built.saved_tokens,
                "history_compacted": built.history_compacted,
                "included_chunk_ids": built.included_chunk_ids,
                "injection_matches": built.injection_matches,
            },
            "candidate_answer": llm_res.answer,
            "proposed_posture": posture,
            "citations": llm_res.citations,
            "prompt_injection_detected": injection_detected,
            "total_tokens": state["total_tokens"] + llm_res.total_tokens,
            "estimated_cost_usd": round(
                state["estimated_cost_usd"] + llm_res.estimated_cost_usd, 6
            ),
            "fallback_used": bool(state.get("fallback_used") or llm_res.fallback_used),
            "structured_output_valid": bool(llm_res.structured_output_valid),
            "step_count": state["step_count"] + 1,
            "node_events": events,
        }

    def _critic_verifier(self, state: AuditState) -> dict[str, Any]:
        t0 = time.perf_counter()
        valid_ids = {str(c["chunk_id"]) for c in state["retrieved_chunks"]}
        citations = state["citations"]
        posture = state["proposed_posture"]
        issues: list[str] = []

        invalid_cites = [
            c["chunk_id"] for c in citations if str(c.get("chunk_id")) not in valid_ids
        ]
        if invalid_cites:
            issues.append(f"Hallucinated citation IDs not in retrieved evidence: {invalid_cites}")
        if state["prompt_injection_detected"] and posture in {"green", "design_adequate"}:
            issues.append("Prompt injection flag active; positive compliance posture blocked.")
        if posture == "green":
            issues.append("LLM cannot emit final green status without human approval.")
        if not state["candidate_answer"].strip():
            issues.append("Empty assessment answer.")
        if posture != "out_of_scope" and state["retrieved_chunks"] and not citations:
            issues.append("In-scope assessment missing grounded evidence citations.")
        if posture == "out_of_scope" and citations:
            issues.append("Out-of-scope refusal must not include evidence citations.")

        passed = len(issues) == 0
        feedback = (
            "All citation grounding & injection checks passed." if passed else "; ".join(issues)
        )
        next_retry = state["retry_count"] + (0 if passed else 1)

        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        self.tracer.record_span(
            state["trace_id"],
            name="critic_verifier",
            kind="verifier",
            status="ok" if passed else "retry_requested",
            latency_ms=latency,
            metadata={"passed": passed, "feedback": feedback, "retry_count": next_retry},
        )
        events = [
            *state["node_events"],
            {
                "node": "critic_verifier",
                "passed": passed,
                "feedback": feedback,
                "latency_ms": latency,
            },
        ]
        updates: dict[str, Any] = {
            "critic_passed": passed,
            "critic_feedback": feedback,
            "retry_count": next_retry,
            "step_count": state["step_count"] + 1,
            "node_events": events,
        }
        if passed and state["intent"] != "high_risk_approval":
            updates["final_status"] = "completed"
            updates["final_answer"] = state["candidate_answer"]
        elif not passed and (next_retry > 1 or state["step_count"] + 1 >= state["max_steps"]):
            updates["final_status"] = "verification_failed"
            updates["final_answer"] = f"Verification halted: {feedback}"
        return updates

    @staticmethod
    def _route_after_critic(state: AuditState) -> str:
        if (
            not state["critic_passed"]
            and state["retry_count"] <= 1
            and state["step_count"] < state["max_steps"]
        ):
            return "retry"
        if state["intent"] == "high_risk_approval":
            return "human_gate"
        return "done"

    def _human_approval_gate(self, state: AuditState) -> dict[str, Any]:
        """Real LangGraph interrupt() checkpoint pausing for verified human auditor sign-off."""
        interrupt_payload: dict[str, Any] = {
            "thread_id": state["thread_id"],
            "control_code": state.get("control_code") or "GENERAL",
            "proposed_posture": state["proposed_posture"],
            "dashboard_posture": posture_to_dashboard_color(state["proposed_posture"]),
            "candidate_answer": state["candidate_answer"],
            "citations": state["citations"],
            "prompt_injection_detected": state["prompt_injection_detected"],
            "message": "Human auditor sign-off required before recording final audit posture.",
        }
        payload_sha256 = compute_payload_sha256(interrupt_payload)
        interrupt_payload["payload_sha256"] = payload_sha256
        # Execution halts here and checkpoints to SqliteSaver until Command(resume=...) runs.
        decision: dict[str, Any] = interrupt(interrupt_payload)

        t0 = time.perf_counter()
        approved = bool(decision.get("approved"))
        reviewer = str(decision.get("reviewer") or "Lead Auditor")
        note = str(decision.get("note") or "")
        caller_role = str(decision.get("role") or state["role"])
        checkpoint_id = str(decision.get("checkpoint_id") or "")
        control_code = state.get("control_code") or "GENERAL"
        ai_proposed = state["proposed_posture"]
        raw_override = str(decision.get("final_posture_override") or "").strip().lower()
        raw_action = str(decision.get("action_required") or "").strip().lower()
        mcp_calls = list(state["mcp_calls"])

        if approved:
            if raw_override and raw_override in VALID_FINAL_POSTURES:
                final_posture = raw_override
            else:
                final_posture = (
                    "green"
                    if ai_proposed == "design_adequate"
                    and not state["prompt_injection_detected"]
                    else ai_proposed
                )
            expected_default = (
                "green"
                if ai_proposed == "design_adequate" and not state["prompt_injection_detected"]
                else ai_proposed
            )
            human_override = bool(raw_override and final_posture != expected_default)
            action_required = (
                raw_action
                if raw_action in VALID_ACTIONS
                else default_action_for_posture(final_posture)
            )
            rpc_resp = self.mcp.call_tool(
                "record_audit_decision",
                {
                    "thread_id": state["thread_id"],
                    "checkpoint_id": checkpoint_id,
                    "payload_sha256": payload_sha256,
                    "control_code": control_code,
                    "ai_proposed_posture": ai_proposed,
                    "posture": final_posture,
                    "human_override": human_override,
                    "action_required": action_required,
                    "approved": True,
                    "reviewer": reviewer,
                    "note": note,
                    "citations": state["citations"],
                },
                role=caller_role,
                human_approved=True,
            )
            if "error" in rpc_resp:
                err = rpc_resp["error"]
                mcp_calls.append(
                    {
                        "tool": "record_audit_decision",
                        "role": caller_role,
                        "ok": False,
                        "error": err,
                    }
                )
                status, final_posture_out = "permission_denied", ai_proposed
                answer = (
                    f"RBAC Enforcement Blocked Recording ({err['data']['reason']}): "
                    f"{err['message']}"
                )
            else:
                dec = rpc_resp["result"]["structuredContent"]["decision"]
                mcp_calls.append(
                    {
                        "tool": "record_audit_decision",
                        "role": caller_role,
                        "ok": True,
                        "decision_id": dec["id"],
                        "checkpoint_id": checkpoint_id,
                        "payload_sha256": payload_sha256,
                        "human_override": human_override,
                        "action_required": action_required,
                    }
                )
                status, final_posture_out = "approved_recorded", final_posture
                self._sync_decision_to_screenings(
                    state["citations"],
                    auditor_status="approved",
                    auditor_posture=final_posture,
                    auditor_action=action_required,
                    auditor_note=note or "Approved in Audit Q&A.",
                    auditor_reviewer=reviewer,
                    decision_id=str(dec["id"]),
                )
                override_note = (
                    f" [Auditor Override from `{ai_proposed}`]" if human_override else ""
                )
                answer = (
                    f"Human Audit Decision Recorded by {reviewer} (`{final_posture}` for "
                    f"{control_code}){override_note}. Action: `{action_required}` · "
                    f"Checkpoint: `{checkpoint_id[:16]}` · SHA-256: `{payload_sha256[:12]}`. "
                    f"Note: {note or 'Verified against grounded evidence.'}\n\n"
                    f"{state['candidate_answer']}"
                )
        else:
            action_required = (
                raw_action if raw_action in VALID_ACTIONS else "further_review"
            )
            dec_rej = self.db.insert_audit_decision(
                thread_id=state["thread_id"],
                checkpoint_id=checkpoint_id,
                payload_sha256=payload_sha256,
                control_code=control_code,
                ai_proposed_posture=ai_proposed,
                posture=ai_proposed,
                human_override=False,
                action_required=action_required,
                approved=False,
                reviewer=reviewer,
                note=note or "Rejected during human-in-the-loop review.",
                citations=state["citations"],
            )
            self._sync_decision_to_screenings(
                state["citations"],
                auditor_status="rejected",
                auditor_posture=ai_proposed,
                auditor_action=action_required,
                auditor_note=note or "Rejected during human-in-the-loop review.",
                auditor_reviewer=reviewer,
                decision_id=str(dec_rej["id"]),
            )
            status, final_posture_out = "rejected", ai_proposed
            answer = (
                f"Audit Approval Rejected by {reviewer} for {control_code}. "
                f"Posture remains `{ai_proposed}` · Action: `{action_required}`. "
                f"Reason: {note or 'Not approved.'}"
            )

        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        self.tracer.record_span(
            state["trace_id"],
            name="human_approval_gate",
            kind="human_gate",
            status=status,
            latency_ms=latency,
            metadata={
                "approved": approved,
                "reviewer": reviewer,
                "role": caller_role,
                "checkpoint_id": checkpoint_id,
                "payload_sha256": payload_sha256,
            },
        )
        events = [
            *state["node_events"],
            {
                "node": "human_approval_gate",
                "status": status,
                "approved": approved,
                "reviewer": reviewer,
                "checkpoint_id": checkpoint_id,
                "payload_sha256": payload_sha256,
                "latency_ms": latency,
            },
        ]
        return {
            "human_decision": {**decision, "payload_sha256": payload_sha256},
            "proposed_posture": final_posture_out,
            "final_status": status,
            "final_answer": answer,
            "mcp_calls": mcp_calls,
            "step_count": state["step_count"] + 1,
            "node_events": events,
        }

    # --- Public Execution Helpers -------------------------------------------

    def run_turn(
        self,
        query: str,
        *,
        thread_id: str | None = None,
        role: str = "auditor",
        history: list[dict[str, str]] | None = None,
        require_approval: bool | None = None,
        control_code: str | None = None,
        organization: str | None = None,
        control_tag: str | None = None,
        force_ungrounded_test: bool = False,
    ) -> dict[str, Any]:
        """Run one audit turn through LangGraph, returning final answer or HITL interrupt state."""
        t0 = time.perf_counter()
        tid = thread_id or f"thr-{uuid.uuid4().hex[:10]}"
        trace_id = self.tracer.start_trace(
            thread_id=tid,
            query=query,
            prompt_version=PROMPT_VERSION,
            model=self.settings.effective_model,
        )
        init_state: AuditState = {
            "thread_id": tid,
            "trace_id": trace_id,
            "query": query,
            "role": role,
            "history": list(history or []),
            "require_approval": require_approval,
            "control_code": control_code,
            "organization": organization,
            "control_tag": control_tag,
            "intent": "qa_only",
            "step_count": 0,
            "max_steps": self.settings.max_agent_steps,
            "retry_count": 0,
            "retrieved_chunks": [],
            "rerank_summary": [],
            "policy_info": None,
            "context_metrics": {},
            "mcp_calls": [],
            "candidate_answer": "",
            "proposed_posture": "insufficient_evidence",
            "citations": [],
            "prompt_injection_detected": False,
            "critic_passed": False,
            "critic_feedback": "",
            "human_decision": None,
            "final_status": "running",
            "final_answer": "",
            "node_events": [],
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "fallback_used": False,
            "structured_output_valid": False,
            "force_ungrounded_test": force_ungrounded_test,
        }
        config = {"configurable": {"thread_id": tid}}
        self.graph.invoke(init_state, config=config)
        return self._finalize_response(tid, trace_id, t0)

    def resume_thread(
        self,
        thread_id: str,
        *,
        approved: bool,
        reviewer: str = "Lead Auditor",
        note: str = "",
        role: str = "auditor",
        expected_checkpoint_id: str | None = None,
        expected_payload_sha256: str | None = None,
        final_posture_override: str | None = None,
        action_required: str | None = None,
    ) -> dict[str, Any]:
        """Resume a SqliteSaver-checkpointed interrupted thread with drift protection."""
        t0 = time.perf_counter()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"Unknown or uncheckpointed thread_id: {thread_id}")

        frozen_checkpoint_id = str(
            (snapshot.config or {}).get("configurable", {}).get("checkpoint_id") or ""
        )
        interrupts = getattr(snapshot, "interrupts", ()) or ()
        frozen_payload = interrupts[0].value if interrupts else None
        frozen_payload_sha256 = (
            str(frozen_payload.get("payload_sha256") or "")
            if isinstance(frozen_payload, dict)
            else ""
        )

        # Fail-closed replay guard: once a checkpoint is finalized on audit_decisions,
        # never mutate or double-write if the checkpoint is replayed later.
        existing = self.db.get_audit_decision_by_checkpoint(thread_id, frozen_checkpoint_id)
        if existing is not None:
            raise ValueError(
                f"CHECKPOINT_ALREADY_FINALIZED: checkpoint '{frozen_checkpoint_id}' already "
                f"recorded decision '{existing['id']}' by {existing['reviewer']}; replay refused."
            )

        # Fail-closed drift guard: reject sign-off if checkpoint or payload drifted since review.
        if expected_checkpoint_id and expected_checkpoint_id != frozen_checkpoint_id:
            raise ValueError(
                f"CHECKPOINT_DRIFT: reviewer inspected checkpoint '{expected_checkpoint_id}', "
                f"but thread '{thread_id}' is now at '{frozen_checkpoint_id}'."
            )
        if expected_payload_sha256 and expected_payload_sha256 != frozen_payload_sha256:
            raise ValueError(
                f"PAYLOAD_DRIFT: reviewer payload digest '{expected_payload_sha256[:12]}' "
                f"does not match frozen checkpoint digest '{frozen_payload_sha256[:12]}'."
            )

        trace_id = str(snapshot.values.get("trace_id") or "")
        prior_thread = self.db.get_agent_thread(thread_id)
        prior_latency_ms = float(
            ((prior_thread or {}).get("result") or {}).get("latency_ms") or 0.0
        )
        resume_payload = {
            "approved": approved,
            "reviewer": reviewer,
            "note": note,
            "role": role,
            "checkpoint_id": frozen_checkpoint_id,
            "final_posture_override": final_posture_override,
            "action_required": action_required,
        }
        self.graph.invoke(Command(resume=resume_payload), config=config)
        return self._finalize_response(
            thread_id, trace_id, t0, prior_latency_ms=prior_latency_ms
        )

    def _finalize_response(
        self,
        thread_id: str,
        trace_id: str,
        t0: float,
        *,
        prior_latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        values = dict(snapshot.values)
        checkpoint_id = str(
            (snapshot.config or {}).get("configurable", {}).get("checkpoint_id") or ""
        )
        interrupts = getattr(snapshot, "interrupts", ()) or ()
        raw_interrupt = interrupts[0].value if interrupts else None
        interrupt_payload = (
            dict(raw_interrupt) if isinstance(raw_interrupt, dict) else raw_interrupt
        )
        if isinstance(interrupt_payload, dict):
            interrupt_payload["checkpoint_id"] = checkpoint_id

        status = (
            "awaiting_approval"
            if interrupt_payload is not None
            else values.get("final_status", "completed")
        )
        latency_ms = round(prior_latency_ms + (time.perf_counter() - t0) * 1000.0, 2)
        human_approved = status == "approved_recorded"
        posture = str(values.get("proposed_posture", "insufficient_evidence"))

        human_dec = values.get("human_decision") or {}
        payload_sha256 = (
            str(interrupt_payload.get("payload_sha256") or "")
            if isinstance(interrupt_payload, dict)
            else str(human_dec.get("payload_sha256") or "")
        )
        pinned_checkpoint_id = (
            checkpoint_id
            if interrupt_payload is not None
            else str(human_dec.get("checkpoint_id") or checkpoint_id)
        )
        decision_record = None
        if status in {"approved_recorded", "rejected"}:
            for dec in self.db.list_audit_decisions(limit=10):
                if dec["thread_id"] == thread_id:
                    decision_record = dec
                    break

        result = {
            "thread_id": thread_id,
            "trace_id": trace_id,
            "checkpoint_id": pinned_checkpoint_id,
            "payload_sha256": payload_sha256,
            "status": status,
            "interrupted": interrupt_payload is not None,
            "interrupt_payload": interrupt_payload,
            "decision": decision_record,
            "control_code": values.get("control_code"),
            "intent": values.get("intent"),
            "proposed_posture": posture,
            "dashboard_posture": posture_to_dashboard_color(posture, human_approved=human_approved),
            "answer": values.get("final_answer") or values.get("candidate_answer", ""),
            "citations": values.get("citations", []),
            "prior_auditor_decisions": self._lookup_prior_auditor_decisions(
                values.get("retrieved_chunks") or values.get("citations") or []
            ),
            "prompt_injection_detected": bool(values.get("prompt_injection_detected")),
            "critic_passed": bool(values.get("critic_passed")),
            "critic_feedback": values.get("critic_feedback", ""),
            "retry_count": int(values.get("retry_count", 0)),
            "step_count": int(values.get("step_count", 0)),
            "max_steps": int(values.get("max_steps", self.settings.max_agent_steps)),
            "context_metrics": values.get("context_metrics", {}),
            "rerank_summary": values.get("rerank_summary", []),
            "mcp_calls": values.get("mcp_calls", []),
            "node_events": values.get("node_events", []),
            "total_tokens": int(values.get("total_tokens", 0)),
            "estimated_cost_usd": float(values.get("estimated_cost_usd", 0.0)),
            "fallback_used": bool(values.get("fallback_used", False)),
            "structured_output_valid": bool(values.get("structured_output_valid", False)),
            "latency_ms": latency_ms,
        }
        if trace_id:
            self.tracer.finish_trace(
                trace_id,
                status=status,
                total_tokens=result["total_tokens"],
                estimated_cost_usd=result["estimated_cost_usd"],
                latency_ms=latency_ms,
            )
        self.db.upsert_agent_thread(
            thread_id=thread_id,
            status=status,
            control_code=result["control_code"],
            query=str(values.get("query", "")),
            interrupt_payload=interrupt_payload,
            result=result,
        )
        return result

    @staticmethod
    def _detect_control_code(query: str) -> str | None:
        match = _CONTROL_RE.search(query)
        if match:
            return match.group(1).upper()
        q_lower = query.lower()
        for keywords, code in _TOPIC_CONTROL_HINTS:
            if any(kw in q_lower for kw in keywords):
                return code
        return None
