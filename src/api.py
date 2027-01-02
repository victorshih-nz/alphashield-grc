"""FastAPI SSE + MCP + Static UI server for AlphaShield GRC AI Agent MVP.

Single-origin architecture: serves the strict-CSP Audit Studio UI at `/` and all
REST / SSE / MCP endpoints under `/api/*`, `/mcp`, `/health` on one port (8000).
Includes bounded asyncio concurrency control, sliding-window rate limiting (optional
Redis backend), weak ETag + gzip for static assets, and fail-closed static allowlist.
"""

from __future__ import annotations

import asyncio
import csv
import gzip
import io
import json
import logging
import mimetypes
import re
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agent_graph import AuditAgentRuntime
from src.config import Settings
from src.context import ContextManager
from src.db import create_database
from src.eval_harness import run_golden_eval
from src.gpu_manager import GPUModelManager
from src.ingestion import ALLOWED_UPLOAD_EXTS, VALID_TAG_MODES, IngestionService, VisionFn
from src.llm import LLMClient
from src.mcp_server import MCPServer
from src.observability import TraceRecorder
from src.rag import RAGEngine
from src.screening import EvidenceScreeningService, LlmScreenFn, is_standard_document
from src.seed_data import seed_database

WEB_ROOT = Path(__file__).resolve().parent.parent / "web"
ALLOWED_STATIC_EXTS = frozenset({".html", ".css", ".js", ".svg", ".png", ".ico", ".json"})
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
logger = logging.getLogger(__name__)

UI_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
    "Content-Security-Policy": (
        "default-src 'self'; connect-src 'self'; style-src 'self'; "
        "script-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
    ),
}
API_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}


# ---------------------------------------------------------------------------
# Sliding-window rate limiter (local memory + optional Redis backend)
# ---------------------------------------------------------------------------


class RateLimiter:
    """Per-client sliding-window limiter with optional Redis ZSET upgrade."""

    def __init__(self, rpm: int = 120, redis_url: str | None = None) -> None:
        self.rpm = max(10, rpm)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._redis = None
        if redis_url:
            try:
                import redis  # type: ignore[import-not-found]

                client = redis.Redis.from_url(redis_url, socket_connect_timeout=1.0)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    @property
    def redis_enabled(self) -> bool:
        return self._redis is not None

    def allow(self, client_key: str) -> bool:
        now = time.time()
        window_start = now - 60.0
        if self._redis is not None:
            try:
                rkey = f"alphashield:rl:{client_key}"
                pipe = self._redis.pipeline()
                pipe.zremrangebyscore(rkey, 0, window_start)
                pipe.zcard(rkey)
                pipe.zadd(rkey, {f"{now:.6f}": now})
                pipe.expire(rkey, 65)
                _, count, _, _ = pipe.execute()
                return int(count) < self.rpm
            except Exception as exc:
                logger.debug("Redis rate-limiter fallback to local memory: %s", exc)

        with self._lock:
            q = self._buckets.setdefault(client_key, deque())
            while q and q[0] < window_start:
                q.popleft()
            if len(q) >= self.rpm:
                return False
            q.append(now)
            return True


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class AgentStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=128)
    role: str = Field(default="auditor", max_length=32)
    require_approval: bool | None = Field(default=None)
    history: list[dict[str, str]] = Field(default_factory=list)
    control_code: str | None = Field(default=None, max_length=32)
    organization: str | None = Field(default=None, max_length=128)
    control_tag: str | None = Field(default=None, max_length=64)


class AgentResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=128)
    approved: bool
    reviewer: str = Field(default="Lead Auditor", min_length=1, max_length=128)
    note: str = Field(default="", max_length=2000)
    role: str = Field(default="auditor", max_length=32)
    expected_checkpoint_id: str | None = Field(default=None, max_length=128)
    expected_payload_sha256: str | None = Field(default=None, max_length=128)
    final_posture_override: str | None = Field(default=None, max_length=64)
    action_required: str | None = Field(default=None, max_length=64)


class EvalRunRequest(BaseModel):
    provider: str | None = Field(default=None, max_length=32)
    model: str | None = Field(default=None, max_length=128)
    embedding_provider: str | None = Field(default=None, max_length=32)
    ollama_embed_model: str | None = Field(default=None, max_length=128)


class RagReindexRequest(BaseModel):
    embedding_provider: str = Field(default="ollama", max_length=32)
    ollama_embed_model: str = Field(default="nomic-embed-text", max_length=128)


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: str = Field(default="hybrid_rerank")
    top_k: int = Field(default=5, ge=1, le=20)
    compare_all: bool = Field(default=False)
    organization: str | None = Field(default=None, max_length=128)
    control_tag: str | None = Field(default=None, max_length=64)


class DocumentMetadataUpdateRequest(BaseModel):
    organization: str | None = Field(default=None, max_length=128)
    control_tags: list[str] | str | None = Field(default=None)
    tag_source: str | None = Field(default=None, max_length=32)


class OrgProfileUpdateRequest(BaseModel):
    vision: str = ""
    isms_scope: str = ""
    industry: str = ""
    jurisdiction: str = ""
    risk_appetite: str = ""
    key_assets: str = ""
    rescreen: bool = True


class ScreeningRunRequest(BaseModel):
    doc_id: str | None = Field(default=None, max_length=128)
    force: bool = False


class ScreeningDecisionRequest(BaseModel):
    approved: bool
    reviewer: str = Field(default="Lead Auditor", min_length=1, max_length=128)
    note: str = Field(default="", max_length=2000)
    role: str = Field(default="auditor", max_length=32)
    final_posture_override: str | None = Field(default=None, max_length=64)
    action_required: str | None = Field(default=None, max_length=64)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def _sse_frame(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _format_upload_item(ingested: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single `IngestionService.ingest_upload` result for REST responses."""
    is_dup = bool(ingested.get("duplicate"))
    is_queued = bool(ingested.get("queued"))
    chunks_created = (
        0
        if (is_dup or is_queued)
        else int(ingested.get("chunks_created", ingested.get("chunk_count", 0)))
    )
    item: dict[str, Any] = {
        "document": ingested,
        "chunks_created": chunks_created,
        "duplicate": is_dup,
        "queued_for_vision": is_queued,
    }
    if is_dup:
        sha = str(ingested.get("sha256") or "")
        item["message"] = (
            f"Duplicate file detected (identical SHA-256: {sha[:12]}). "
            f"Skipped re-indexing; already stored as '{ingested['id']}' ({ingested['title']})."
        )
    elif is_queued:
        item["message"] = (
            f"Queued '{ingested['title']}' for local Vision micro-batch OCR parsing."
        )
    return item


def _parse_bounded_int(raw: Any, *, default: int, low: int, high: int, name: str) -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid integer for '{name}'.") from exc
    return max(low, min(high, val))


def _filter_audit_decisions(
    items: list[dict[str, Any]],
    *,
    control_code: str | None = None,
    posture: str | None = None,
    action_required: str | None = None,
    approved: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """Apply case-insensitive multi-facet filtering to audit decision ledger records."""
    ctrl_f = (control_code or "").strip().lower()
    posture_f = (posture or "").strip().lower()
    action_f = (action_required or "").strip().lower()
    approved_f = (approved or "").strip().lower()
    search_f = (search or "").strip().lower()

    approved_bool: bool | None = None
    if approved_f in {"yes", "true", "1"}:
        approved_bool = True
    elif approved_f in {"no", "false", "0"}:
        approved_bool = False

    filtered: list[dict[str, Any]] = []
    for item in items:
        if ctrl_f and ctrl_f != "all":
            if str(item.get("control_code") or "").strip().lower() != ctrl_f:
                continue
        if posture_f and posture_f != "all":
            if str(item.get("posture") or "").strip().lower() != posture_f:
                continue
        if action_f and action_f != "all":
            if str(item.get("action_required") or "").strip().lower() != action_f:
                continue
        if approved_bool is not None and bool(item.get("approved")) is not approved_bool:
            continue
        if search_f:
            cites_text = " ".join(
                f"{c.get('chunk_id', '')} {c.get('doc_id', '')} {c.get('doc_title', '')} "
                f"{c.get('locator', '')} {c.get('quote', '')}"
                for c in (item.get("citations") or [])
            )
            haystack = " ".join(
                [
                    str(item.get("id") or ""),
                    str(item.get("thread_id") or ""),
                    str(item.get("control_code") or ""),
                    str(item.get("ai_proposed_posture") or ""),
                    str(item.get("posture") or ""),
                    str(item.get("action_required") or ""),
                    str(item.get("reviewer") or ""),
                    str(item.get("note") or ""),
                    cites_text,
                ]
            ).lower()
            if search_f not in haystack:
                continue
        filtered.append(item)
    return filtered


def create_app(
    settings: Settings | None = None,
    *,
    auto_seed: bool = True,
    web_root: Path | None = None,
    vision_fn: VisionFn | None = None,
    screen_fn: LlmScreenFn | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    db = create_database(cfg)
    rag = RAGEngine(
        db,
        embedding_provider=cfg.embedding_provider,
        ollama_embed_model=cfg.ollama_embed_model,
        ollama_base_url=cfg.ollama_base_url,
        ollama_embed_keep_alive=cfg.ollama_embed_keep_alive,
        default_chunk_strategy=cfg.chunk_strategy,
    )
    if auto_seed:
        seed_database(db, rag)
    # Keep stored chunk dimensions aligned with configured embedding provider on startup.
    existing_chunks = db.get_all_chunks()
    if existing_chunks:
        stored_dim = len(json.loads(existing_chunks[0]["embedding_json"]))
        if cfg.embedding_provider == "ollama" and stored_dim == 64:
            rag.reindex_embeddings(
                embedding_provider="ollama", ollama_embed_model=cfg.ollama_embed_model
            )
        elif cfg.embedding_provider == "hash" and stored_dim != 64:
            rag.reindex_embeddings(embedding_provider="hash")
        else:
            rag.embedding_dim = stored_dim

    gpu_manager = GPUModelManager(cfg)
    llm = LLMClient(cfg, gpu_manager=gpu_manager)
    ingestion = IngestionService(cfg, db, rag, gpu_manager, vision_fn=vision_fn)
    ctx_mgr = ContextManager()
    mcp = MCPServer(db, rag)
    screening = EvidenceScreeningService(
        cfg, db, rag, gpu_manager, mcp, llm_screen_fn=screen_fn
    )
    ingestion.on_document_indexed = lambda doc: screening.on_document_changed(
        doc, action="upsert"
    )
    tracer = TraceRecorder(db, cfg)
    runtime = AuditAgentRuntime(
        settings=cfg,
        db=db,
        mcp_server=mcp,
        llm_client=llm,
        context_manager=ctx_mgr,
        tracer=tracer,
    )
    limiter = RateLimiter(rpm=cfg.rate_limit_rpm, redis_url=cfg.redis_url)
    llm_semaphore = asyncio.Semaphore(cfg.max_concurrent_llm)
    static_root = (web_root or WEB_ROOT).resolve()
    gzip_cache: dict[tuple[str, int], bytes] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            screening.shutdown(timeout=3.0)
            ingestion.shutdown(timeout=3.0)

    app = FastAPI(
        title="AlphaShield GRC — AI Agent MVP",
        version="0.2.0",
        description=(
            "KISS Compliance & NZ Tax/ISMS Audit Agent powered by LangGraph (StateGraph + "
            "interrupt + SqliteSaver), Standard MCP JSON-RPC 2.0, SQLite FTS5 Hybrid + "
            "Rerank RAG, Context Compaction, SSE Streaming, and 25-Case Golden Evaluation."
        ),
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.db = db
    app.state.rag = rag
    app.state.gpu_manager = gpu_manager
    app.state.ingestion = ingestion
    app.state.screening = screening
    app.state.llm = llm
    app.state.mcp = mcp
    app.state.tracer = tracer
    app.state.runtime = runtime
    app.state.limiter = limiter

    @app.middleware("http")
    async def security_and_rate_limit(request: Request, call_next: Any) -> Response:
        path = request.url.path
        is_api = path.startswith("/api") or path in ("/mcp", "/health")

        if is_api and path != "/health":
            client_ip = request.client.host if request.client else "local"
            if not limiter.allow(client_ip):
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Retry shortly."},
                    headers=API_SECURITY_HEADERS,
                )

        response: Response = await call_next(request)
        if is_api and not path.startswith("/api/docs"):
            for k, v in API_SECURITY_HEADERS.items():
                if k == "Content-Security-Policy" and path.endswith("/raw"):
                    continue
                response.headers.setdefault(k, v)
        return response

    # --- Health & GPU Orchestration ------------------------------------------

    @app.get("/health")
    def health() -> dict[str, Any]:
        counts = db.counts()
        return {
            "status": "ok",
            "llm_provider": cfg.llm_provider,
            "model": cfg.effective_model,
            "vision_model": cfg.ollama_vision_model,
            "structured_outputs": cfg.use_structured_outputs,
            "embedding_provider": rag.embedding_provider,
            "embedding_model": rag.active_embedding_model,
            "embedding_dim": rag.embedding_dim,
            "chunk_strategy": rag.default_chunk_strategy,
            "chunk_strategy_effective": rag.resolve_chunk_strategy(cfg.chunk_strategy),
            "standards_version": db.get_standards_version(),
            "sqlite_path": cfg.sqlite_path if cfg.db_backend == "sqlite" else "",
            "db_backend": getattr(db, "backend_name", cfg.db_backend),
            "vector_engine": getattr(db, "vector_engine", "numpy-json"),
            "ledger_immutability": getattr(db, "immutability_enforced", "app-layer"),
            "langgraph_checkpointer": getattr(runtime, "checkpointer_name", "SqliteSaver"),
            "redis_enabled": limiter.redis_enabled,
            "langfuse_enabled": bool(cfg.langfuse_public_key and cfg.langfuse_secret_key_value()),
            "documents_count": counts["documents"],
            "chunks_count": counts["chunks"],
            "traces_count": counts["traces"],
            "controls_count": counts["controls"],
            "gpu": gpu_manager.status(),
            "screening_worker": screening.worker_status(),
        }

    @app.get("/api/controls")
    def list_controls() -> dict[str, Any]:
        items = db.list_controls()
        return {"items": items, "total": len(items)}

    @app.get("/api/gpu/status")
    def gpu_status() -> dict[str, Any]:
        return gpu_manager.status()

    @app.post("/api/gpu/prewarm")
    def gpu_prewarm() -> dict[str, Any]:
        return gpu_manager.prewarm_chat()

    # --- Agent Studio (SSE Streaming + LangGraph HITL Resume) ----------------

    @app.post("/api/agent/stream")
    async def agent_stream(payload: AgentStreamRequest) -> StreamingResponse:
        async def _generate() -> AsyncIterator[str]:
            async with llm_semaphore:
                try:
                    result = await asyncio.to_thread(
                        runtime.run_turn,
                        payload.query,
                        thread_id=payload.thread_id,
                        role=payload.role,
                        history=payload.history,
                        require_approval=payload.require_approval,
                        control_code=payload.control_code,
                        organization=payload.organization,
                        control_tag=payload.control_tag,
                    )
                except Exception as exc:
                    yield _sse_frame({"type": "error", "code": "AGENT_ERROR", "message": str(exc)})
                    return

            yield _sse_frame(
                {
                    "type": "start",
                    "thread_id": result["thread_id"],
                    "trace_id": result["trace_id"],
                    "role": payload.role,
                }
            )

            for ev in result.get("node_events", []):
                yield _sse_frame({"type": "node", **ev})
                await asyncio.sleep(0.01)

            for mc in result.get("mcp_calls", []):
                yield _sse_frame(
                    {
                        "type": "mcp_call",
                        "tool": mc.get("tool"),
                        "role": mc.get("role", payload.role),
                        "allowed": bool(mc.get("ok", True)),
                        "ok": bool(mc.get("ok", True)),
                        "duration_ms": mc.get("latency_ms", 0.0),
                        "args": mc.get("arguments", {}),
                        "result_summary": mc.get("result_summary") or mc.get("error") or "ok",
                        "error": mc.get("error"),
                    }
                )

            if result.get("context_metrics"):
                yield _sse_frame({"type": "context", **result["context_metrics"]})

            answer_text = str(result.get("answer") or "")
            if answer_text:
                async for delta in llm.stream_text(answer_text):
                    yield _sse_frame({"type": "token", "delta": delta})

            if result.get("interrupted") and result.get("interrupt_payload"):
                yield _sse_frame(
                    {
                        "type": "interrupt",
                        "thread_id": result["thread_id"],
                        "trace_id": result["trace_id"],
                        "checkpoint_id": result.get("checkpoint_id", ""),
                        "payload_sha256": result.get("payload_sha256", ""),
                        "control_code": result.get("control_code"),
                        "proposed_posture": result.get("proposed_posture"),
                        "citations": result.get("citations", []),
                        "prior_auditor_decisions": result.get("prior_auditor_decisions", []),
                        "prompt_injection_detected": result.get("prompt_injection_detected", False),
                        "interrupt_payload": result["interrupt_payload"],
                    }
                )
            else:
                yield _sse_frame(
                    {
                        "type": "done",
                        "thread_id": result["thread_id"],
                        "trace_id": result["trace_id"],
                        "answer": answer_text,
                        "status": result["status"],
                        "posture": result["proposed_posture"],
                        "proposed_posture": result["proposed_posture"],
                        "dashboard_posture": result["dashboard_posture"],
                        "control_code": result.get("control_code"),
                        "prompt_injection_detected": result.get("prompt_injection_detected", False),
                        "citations": result.get("citations", []),
                        "prior_auditor_decisions": result.get("prior_auditor_decisions", []),
                        "critic_passed": result.get("critic_passed", True),
                        "critic_feedback": result.get("critic_feedback", ""),
                        "retry_count": result.get("retry_count", 0),
                        "total_tokens": result.get("total_tokens", 0),
                        "estimated_cost_usd": result.get("estimated_cost_usd", 0.0),
                        "latency_ms": result.get("latency_ms", 0.0),
                    }
                )

        return StreamingResponse(
            _generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/agent/resume")
    async def agent_resume(payload: AgentResumeRequest) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(
                runtime.resume_thread,
                payload.thread_id,
                approved=payload.approved,
                reviewer=payload.reviewer,
                note=payload.note,
                role=payload.role,
                expected_checkpoint_id=payload.expected_checkpoint_id,
                expected_payload_sha256=payload.expected_payload_sha256,
                final_posture_override=payload.final_posture_override,
                action_required=payload.action_required,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if res.get("status") == "permission_denied":
            raise HTTPException(
                status_code=403,
                detail=(
                    f"RBAC PERMISSION_DENIED: role '{payload.role}' cannot invoke high-risk "
                    "MCP tool 'record_audit_decision'. Switch to 'auditor' role."
                ),
            )
        return res

    @app.get("/api/agent/threads")
    def list_agent_threads(limit: int = 30, include_eval: bool = False) -> dict[str, Any]:
        items = db.list_agent_threads(
            include_eval=include_eval, limit=max(1, min(100, limit))
        )
        return {"items": items, "total": len(items)}

    @app.post("/api/agent/threads/dismiss-pending")
    def dismiss_all_pending_threads() -> dict[str, Any]:
        count = db.dismiss_all_pending_threads()
        return {"dismissed": count}

    @app.post("/api/agent/threads/{thread_id}/dismiss")
    def dismiss_agent_thread(thread_id: str) -> dict[str, Any]:
        ok = db.dismiss_agent_thread(thread_id)
        return {"thread_id": thread_id, "dismissed": ok}

    @app.get("/api/audit/decisions")
    def list_audit_decisions(
        limit: int = 50,
        control_code: str | None = None,
        posture: str | None = None,
        action_required: str | None = None,
        approved: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        bounded_limit = max(1, min(200, limit))
        has_filters = any((control_code, posture, action_required, approved, search))
        fetch_limit = max(bounded_limit, 1000) if has_filters else bounded_limit
        items = db.list_audit_decisions(limit=fetch_limit)
        filtered = _filter_audit_decisions(
            items,
            control_code=control_code,
            posture=posture,
            action_required=action_required,
            approved=approved,
            search=search,
        )[:bounded_limit]
        return {"items": filtered, "total": len(filtered)}

    @app.get("/api/audit/decisions/export.csv")
    def export_audit_decisions_csv(
        limit: int = 500,
        control_code: str | None = None,
        posture: str | None = None,
        action_required: str | None = None,
        approved: str | None = None,
        search: str | None = None,
    ) -> Response:
        bounded_limit = max(1, min(1000, limit))
        has_filters = any((control_code, posture, action_required, approved, search))
        fetch_limit = max(bounded_limit, 1000) if has_filters else bounded_limit
        items = _filter_audit_decisions(
            db.list_audit_decisions(limit=fetch_limit),
            control_code=control_code,
            posture=posture,
            action_required=action_required,
            approved=approved,
            search=search,
        )[:bounded_limit]
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "decision_id",
                "created_at",
                "control_code",
                "ai_proposed_posture",
                "final_posture",
                "human_override",
                "action_required",
                "approved",
                "reviewer",
                "note",
                "citations",
                "thread_id",
                "checkpoint_id",
                "payload_sha256",
            ]
        )
        for d in items:
            cites = "; ".join(
                f"{c.get('chunk_id', '')} ({c.get('locator', '')})"
                for c in (d.get("citations") or [])
            )
            writer.writerow(
                [
                    d.get("id", ""),
                    d.get("created_at", ""),
                    d.get("control_code", ""),
                    d.get("ai_proposed_posture") or d.get("posture", ""),
                    d.get("posture", ""),
                    "YES" if d.get("human_override") else "NO",
                    d.get("action_required", "none_compliant"),
                    "YES" if d.get("approved") else "NO",
                    d.get("reviewer", ""),
                    d.get("note", ""),
                    cites,
                    d.get("thread_id", ""),
                    d.get("checkpoint_id", ""),
                    d.get("payload_sha256", ""),
                ]
            )
        return Response(
            content=buf.getvalue().encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="alphashield_compliance_checklist.csv"'
            },
        )

    # --- Raw File Helpers, Org Context Profiles & Preliminary Screening ------

    def _has_raw_file(doc: dict[str, Any]) -> bool:
        storage_raw = str(doc.get("storage_path") or "").strip()
        if not storage_raw:
            return False
        try:
            uploads_root = Path(cfg.uploads_dir).resolve()
            candidate = Path(storage_raw).resolve()
            return candidate.is_relative_to(uploads_root) and candidate.is_file()
        except OSError:
            return False

    def _enrich_doc(doc: dict[str, Any]) -> dict[str, Any]:
        return {**doc, "has_raw_file": _has_raw_file(doc)}

    def _enrich_screening_item(item: dict[str, Any]) -> dict[str, Any]:
        return {**item, "has_raw_file": _has_raw_file(item)}

    @app.get("/api/org-profiles")
    def list_org_profiles() -> dict[str, Any]:
        items = db.list_org_profiles()
        return {"items": items, "total": len(items)}

    @app.put("/api/org-profiles/{org_name}")
    def upsert_org_profile(org_name: str, payload: OrgProfileUpdateRequest) -> dict[str, Any]:
        clean_org = org_name.strip()
        if not clean_org:
            raise HTTPException(status_code=422, detail="org_name must not be empty.")
        prof = db.upsert_org_profile(
            {
                "org_name": clean_org,
                "vision": payload.vision,
                "isms_scope": payload.isms_scope,
                "industry": payload.industry,
                "jurisdiction": payload.jurisdiction,
                "risk_appetite": payload.risk_appetite,
                "key_assets": payload.key_assets,
            }
        )
        queued = 0
        if payload.rescreen:
            target_org = clean_org.lower()
            doc_ids = [
                str(d["id"])
                for d in db.list_documents()
                if not is_standard_document(d)
                and str(d.get("ingest_status") or "indexed") == "indexed"
                and str(d.get("organization") or "").strip().lower() == target_org
            ]
            if doc_ids:
                queued = screening.enqueue_docs(doc_ids)
        return {
            "profile": prof,
            "rescreen_triggered": bool(queued),
            "queued_docs": queued,
        }

    @app.get("/api/screening")
    def list_screening(
        traffic_light: str | None = None,
        organization: str | None = None,
        control_tag: str | None = None,
        auditor_status: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        data = screening.list_filtered(
            traffic_light=traffic_light,
            organization=organization,
            control_tag=control_tag,
            auditor_status=auditor_status,
            search=search,
        )
        items = [_enrich_screening_item(item) for item in data["items"]]
        return {
            "items": items,
            "total": len(items),
            "standards_version": data["standards_version"],
            "summary": data["summary"],
            "worker": data["worker"],
        }

    @app.get("/api/screening/export.csv")
    def export_screening_csv(
        traffic_light: str | None = None,
        organization: str | None = None,
        control_tag: str | None = None,
        auditor_status: str | None = None,
        search: str | None = None,
    ) -> Response:
        data = screening.list_filtered(
            traffic_light=traffic_light,
            organization=organization,
            control_tag=control_tag,
            auditor_status=auditor_status,
            search=search,
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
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
        )
        for item in data["items"]:
            org_val = item.get("organization") or item.get("doc_organization") or ""
            controls_str = "; ".join(
                str(c) for c in (item.get("mapped_controls") or item.get("control_tags") or [])
            )
            findings_str = " | ".join(
                str(f) for f in (item.get("objective_findings") or [])
            )
            standards_str = "; ".join(
                str(s) for s in (item.get("referenced_standards") or [])
            )
            writer.writerow(
                [
                    item.get("doc_id", ""),
                    item.get("title", ""),
                    item.get("filename", ""),
                    org_val,
                    item.get("effective_traffic_light") or item.get("traffic_light", ""),
                    item.get("screening_status", ""),
                    controls_str,
                    item.get("extraction_method", ""),
                    item.get("summary_reason", ""),
                    findings_str,
                    item.get("remediation_advice", ""),
                    item.get("suggested_action", ""),
                    standards_str,
                    item.get("auditor_status", ""),
                    item.get("auditor_posture", ""),
                    item.get("auditor_action", ""),
                    item.get("auditor_reviewer", ""),
                    item.get("auditor_note", ""),
                    item.get("decision_id", ""),
                    item.get("uploaded_at", ""),
                    item.get("screened_at", ""),
                ]
            )
        return Response(
            content=buf.getvalue().encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": (
                    'attachment; filename="alphashield_evidence_screening.csv"'
                )
            },
        )

    @app.post("/api/screening/auto-sync")
    def screening_auto_sync() -> dict[str, Any]:
        return screening.trigger_auto_sync()

    @app.post("/api/screening/run")
    def screening_run(payload: ScreeningRunRequest | None = None) -> dict[str, Any]:
        doc_id = payload.doc_id if payload else None
        force = bool(payload.force) if payload else False
        try:
            return screening.trigger_screen_all(doc_id=doc_id, force=force)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/screening/{doc_id}/decision")
    async def screening_decision(
        doc_id: str, payload: ScreeningDecisionRequest
    ) -> dict[str, Any]:
        if not payload.approved and payload.role.strip().lower() not in {"auditor", "admin"}:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"RBAC PERMISSION_DENIED: role '{payload.role}' cannot record an "
                    "audit decision. Switch to 'auditor' role."
                ),
            )
        try:
            res = await asyncio.to_thread(
                screening.record_auditor_decision,
                doc_id,
                approved=payload.approved,
                reviewer=payload.reviewer,
                note=payload.note,
                role=payload.role,
                final_posture_override=payload.final_posture_override,
                action_required=payload.action_required,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if res.get("status") == "permission_denied":
            raise HTTPException(
                status_code=403,
                detail=(
                    f"RBAC PERMISSION_DENIED: role '{payload.role}' cannot invoke high-risk "
                    "MCP tool 'record_audit_decision'. Switch to 'auditor' role."
                ),
            )
        return {
            "screening": _enrich_screening_item(res["screening"]),
            "decision": res.get("decision"),
        }

    # --- Documents & RAG / Rerank Lab ----------------------------------------

    @app.get("/api/documents")
    def list_documents() -> dict[str, Any]:
        items = [_enrich_doc(d) for d in db.list_documents()]
        facets = db.get_document_facets()
        return {"items": items, "total": len(items), **facets}

    @app.get("/api/documents/facets")
    def get_document_facets() -> dict[str, list[str]]:
        return db.get_document_facets()

    @app.patch("/api/documents/{doc_id}/metadata")
    def update_document_metadata(
        doc_id: str, payload: DocumentMetadataUpdateRequest
    ) -> dict[str, Any]:
        from src.rag import parse_control_tags

        tags = (
            parse_control_tags(payload.control_tags)
            if payload.control_tags is not None
            else None
        )
        updated = db.update_document_metadata(
            doc_id,
            organization=payload.organization,
            control_tags=tags,
            tag_source=payload.tag_source,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        if is_standard_document(updated):
            screening.on_document_changed(updated, action="upsert")
        return {"document": _enrich_doc(updated)}

    @app.post("/api/documents/{doc_id}/retry-vision")
    def retry_document_vision(doc_id: str) -> dict[str, Any]:
        try:
            result = ingestion.retry_vision(doc_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "document": _enrich_doc(result["document"]),
            "queued": bool(result.get("queued", True)),
            "gpu": result.get("gpu", gpu_manager.status()),
        }

    @app.get("/api/documents/{doc_id}/raw")
    def get_document_raw(doc_id: str, download: bool = False) -> Response:
        doc = db.get_document(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")

        safe_name = Path(str(doc.get("filename") or f"{doc_id}.txt")).name
        safe_name = safe_name.replace('"', "").replace("\r", "").replace("\n", "")
        ext = (doc.get("source_ext") or Path(safe_name).suffix or ".txt").lower()
        uploads_root = Path(cfg.uploads_dir).resolve()
        storage_raw = str(doc.get("storage_path") or "").strip()

        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".pdf": "application/pdf",
            ".md": "text/plain; charset=utf-8",
            ".txt": "text/plain; charset=utf-8",
            ".log": "text/plain; charset=utf-8",
            ".csv": "text/csv; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        }

        if storage_raw:
            candidate = Path(storage_raw).resolve()
            if candidate.is_relative_to(uploads_root) and candidate.is_file():
                media_type = mime_map.get(ext, "application/octet-stream")
                is_office = ext in {".docx", ".xlsx", ".pptx"}
                disposition = "attachment" if (download or is_office) else "inline"
                csp = (
                    "default-src 'self'; frame-ancestors 'none'"
                    if (ext in {".pdf", ".png", ".jpg", ".jpeg", ".webp"} and not download)
                    else "default-src 'none'; frame-ancestors 'none'"
                )
                return Response(
                    content=candidate.read_bytes(),
                    media_type=media_type,
                    headers={
                        "Content-Disposition": f'{disposition}; filename="{safe_name}"',
                        "X-Source-Mode": "original",
                        "Content-Security-Policy": csp,
                    },
                )

        # Fallback for built-in seeded documents or pre-v1.3 uploads without raw file on disk.
        chunks = db.get_chunks_by_doc(doc_id)
        reconstructed = "\n\n".join(
            f"### [{c['locator']}]\n{c['content']}" for c in chunks
        ) or "(No content indexed yet for this document.)"
        fallback_name = f"{Path(safe_name).stem}.txt"
        disposition = "attachment" if download else "inline"
        return Response(
            content=reconstructed.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": f'{disposition}; filename="{fallback_name}"',
                "X-Source-Mode": "reconstructed",
                "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
            },
        )

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str, force: bool = False) -> dict[str, Any]:
        doc = db.get_document(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        if doc_id.startswith("FIN-") and not force:
            raise HTTPException(
                status_code=400,
                detail="Built-in seeded demo documents are protected. Pass force=true to delete.",
            )

        deleted = db.delete_document(doc_id)
        if deleted is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        if is_standard_document(deleted):
            screening.on_document_changed(deleted, action="delete")

        file_removed = False
        storage_raw = str(deleted.get("storage_path") or "").strip()
        if storage_raw:
            uploads_root = Path(cfg.uploads_dir).resolve()
            candidate = Path(storage_raw).resolve()
            if candidate.is_relative_to(uploads_root) and candidate.is_file():
                try:
                    candidate.unlink()
                    file_removed = True
                except OSError:
                    file_removed = False

        return {
            "deleted": True,
            "doc_id": doc_id,
            "title": deleted.get("title", ""),
            "chunks_deleted": int(deleted.get("chunk_count", 0)),
            "file_removed": file_removed,
        }

    @app.get("/api/documents/{doc_id}/chunks")
    def list_document_chunks(doc_id: str) -> dict[str, Any]:
        doc = db.get_document(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        chunks = db.get_chunks_by_doc(doc_id)
        items = [
            {
                "id": c.get("chunk_id") or c.get("id"),
                "chunk_id": c.get("chunk_id") or c.get("id"),
                "chunk_index": c["chunk_index"],
                "locator": c["locator"],
                "content": c["content"],
                "token_count": c["token_count"],
            }
            for c in chunks
        ]
        return {
            "document_id": doc_id,
            "document": _enrich_doc(doc),
            "chunks": items,
            "items": items,
            "total": len(items),
        }

    @app.post("/api/documents/upload", status_code=status.HTTP_201_CREATED)
    async def upload_document(request: Request) -> Any:
        ctype = (request.headers.get("content-type") or "").lower()
        chunk_size = 450
        chunk_overlap = 80
        chunk_strategy = rag.default_chunk_strategy
        doc_type = "evidence"
        organization = ""
        control_tags: str | list[str] | None = None
        tag_mode = "auto_if_blank"
        title = ""
        items_to_ingest: list[tuple[str, str, bytes]] = []

        if "multipart/form-data" in ctype:
            form = await request.form()
            title = str(form.get("title") or "").strip()
            doc_type = str(form.get("doc_type") or "evidence").strip() or "evidence"
            organization = str(form.get("organization") or "").strip()
            raw_ct = form.get("control_tags")
            control_tags = str(raw_ct).strip() if raw_ct else None
            tag_mode = str(form.get("tag_mode") or "auto_if_blank").strip().lower()
            if tag_mode not in VALID_TAG_MODES:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid tag_mode '{tag_mode}'. Allowed: {sorted(VALID_TAG_MODES)}",
                )
            chunk_size = _parse_bounded_int(
                form.get("chunk_size"), default=450, low=120, high=2000, name="chunk_size"
            )
            chunk_overlap = _parse_bounded_int(
                form.get("chunk_overlap"), default=80, low=0, high=400, name="chunk_overlap"
            )
            chunk_strategy = str(form.get("chunk_strategy") or rag.default_chunk_strategy).strip()

            uploads = [
                item
                for item in [*form.getlist("files"), *form.getlist("file")]
                if hasattr(item, "read")
            ]
            if uploads:
                for upload in uploads:
                    fname = str(getattr(upload, "filename", "") or "uploaded.md").strip()
                    fname = fname or "uploaded.md"
                    if Path(fname).suffix.lower() not in ALLOWED_UPLOAD_EXTS:
                        raise HTTPException(
                            status_code=400,
                            detail=(
                                f"Unsupported file extension for '{fname}'. "
                                f"Allowed: {sorted(ALLOWED_UPLOAD_EXTS)}"
                            ),
                        )
                    raw_bytes = await upload.read()
                    if len(raw_bytes) > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413, detail="File exceeds 15 MB MVP limit."
                        )
                    item_title = title if len(uploads) == 1 else ""
                    items_to_ingest.append((fname, item_title, raw_bytes))
            elif form.get("content"):
                text_content = str(form.get("content"))
                if not text_content.strip():
                    raise HTTPException(status_code=400, detail="'content' must not be empty.")
                slug = (
                    re.sub(r"[^a-z0-9_-]+", "-", (title or "pasted").lower()).strip("-")[:40]
                    or "pasted"
                )
                content_bytes = text_content.encode("utf-8")
                if len(content_bytes) > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Content exceeds 15 MB MVP limit.")
                items_to_ingest.append((f"{slug}.md", title, content_bytes))
            else:
                raise HTTPException(
                    status_code=400, detail="Provide 'file', 'files', or 'content'."
                )
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object.")
            title = str(body.get("title") or "").strip()
            filename = str(body.get("filename") or "uploaded.md").strip() or "uploaded.md"
            doc_type = str(body.get("doc_type") or "evidence").strip() or "evidence"
            organization = str(body.get("organization") or "").strip()
            control_tags = body.get("control_tags")
            tag_mode = str(body.get("tag_mode") or "auto_if_blank").strip().lower()
            if tag_mode not in VALID_TAG_MODES:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid tag_mode '{tag_mode}'. Allowed: {sorted(VALID_TAG_MODES)}",
                )
            chunk_size = _parse_bounded_int(
                body.get("chunk_size"), default=450, low=120, high=2000, name="chunk_size"
            )
            chunk_overlap = _parse_bounded_int(
                body.get("chunk_overlap"), default=80, low=0, high=400, name="chunk_overlap"
            )
            chunk_strategy = str(body.get("chunk_strategy") or rag.default_chunk_strategy).strip()
            text_content = str(body.get("content") or "")
            if not text_content.strip():
                raise HTTPException(status_code=400, detail="'content' must not be empty.")
            if Path(filename).suffix.lower() not in ALLOWED_UPLOAD_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file extension. Allowed: {sorted(ALLOWED_UPLOAD_EXTS)}",
                )
            content_bytes = text_content.encode("utf-8")
            if len(content_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Content exceeds 15 MB MVP limit.")
            items_to_ingest.append((filename, title, content_bytes))

        results: list[dict[str, Any]] = []
        for fname, item_title, content_bytes in items_to_ingest:
            try:
                ingested = await asyncio.to_thread(
                    ingestion.ingest_upload,
                    filename=fname,
                    content_bytes=content_bytes,
                    title=item_title,
                    doc_type=doc_type,
                    organization=organization,
                    control_tags=control_tags,
                    tag_mode=tag_mode,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    chunk_strategy=chunk_strategy,
                    skip_if_duplicate=True,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            results.append(_format_upload_item(ingested))

        if len(results) == 1 and results[0]["duplicate"]:
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    **results[0],
                    "results": results,
                    "uploaded_count": 0,
                    "queued_count": 0,
                    "duplicate_count": 1,
                },
            )

        return {
            "document": results[0]["document"],
            "chunks_created": sum(int(r.get("chunks_created", 0)) for r in results),
            "duplicate": all(bool(r.get("duplicate")) for r in results),
            "queued_for_vision": any(bool(r.get("queued_for_vision")) for r in results),
            "results": results,
            "uploaded_count": sum(
                1 for r in results if not r.get("duplicate") and not r.get("queued_for_vision")
            ),
            "queued_count": sum(1 for r in results if r.get("queued_for_vision")),
            "duplicate_count": sum(1 for r in results if r.get("duplicate")),
        }

    @app.post("/api/rag/reindex")
    async def rag_reindex(payload: RagReindexRequest) -> dict[str, Any]:
        if payload.embedding_provider not in {"hash", "ollama"}:
            raise HTTPException(
                status_code=422, detail="embedding_provider must be 'hash' or 'ollama'."
            )
        return await asyncio.to_thread(
            rag.reindex_embeddings,
            embedding_provider=payload.embedding_provider,
            ollama_embed_model=payload.ollama_embed_model,
        )

    @app.post("/api/rag/search")
    def rag_search(payload: RagSearchRequest) -> dict[str, Any]:
        valid_modes = {"bm25", "dense", "hybrid_rrf", "hybrid_rerank"}
        if payload.mode not in valid_modes:
            raise HTTPException(
                status_code=422, detail=f"Invalid mode. Allowed: {sorted(valid_modes)}"
            )
        return rag.search(
            payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            compare_all=payload.compare_all,
            organization=payload.organization,
            control_tag=payload.control_tag,
        )

    # --- Golden 25-Case Eval & Bad Cases -------------------------------------

    @app.get("/api/ollama/models")
    def list_ollama_models() -> dict[str, Any]:
        url = f"{cfg.ollama_base_url.rstrip('/')}/api/tags"
        try:
            with httpx.Client(timeout=1.5) as client:
                resp = client.get(url)
                resp.raise_for_status()
                data = resp.json()
            models = [
                {
                    "name": str(m.get("name", "")),
                    "size_gb": round(float(m.get("size", 0)) / (1024**3), 2),
                }
                for m in (data.get("models") or [])
                if m.get("name")
            ]
            return {"available": True, "base_url": cfg.ollama_base_url, "models": models}
        except Exception:
            return {"available": False, "base_url": cfg.ollama_base_url, "models": []}

    @app.post("/api/eval/run")
    async def eval_run(payload: EvalRunRequest | None = None) -> dict[str, Any]:
        req_provider = (payload.provider or "").strip().lower() if payload else ""
        req_model = (payload.model or "").strip() if payload else ""
        req_emb_provider = (payload.embedding_provider or "").strip().lower() if payload else ""
        req_emb_model = (payload.ollama_embed_model or "").strip() if payload else ""

        if req_emb_provider in {"hash", "ollama"} and (
            req_emb_provider != rag.embedding_provider
            or (req_emb_model and req_emb_model != rag.ollama_embed_model)
        ):
            await asyncio.to_thread(
                rag.reindex_embeddings,
                embedding_provider=req_emb_provider,
                ollama_embed_model=req_emb_model or rag.ollama_embed_model,
            )

        if not req_provider or (req_provider == cfg.llm_provider and not req_model):
            return await asyncio.to_thread(run_golden_eval, db, rag, runtime)

        if req_provider not in {"fake", "ollama"}:
            raise HTTPException(
                status_code=422,
                detail="Unsupported eval provider. Allowed: 'fake', 'ollama'.",
            )

        scoped_updates: dict[str, Any] = {"llm_provider": req_provider}
        if req_model:
            if req_provider == "ollama":
                scoped_updates["ollama_model"] = req_model
                scoped_updates["llm_model"] = "fake-grc-v1"
            else:
                scoped_updates["llm_model"] = req_model

        scoped_cfg = cfg.model_copy(update=scoped_updates)
        scoped_runtime = AuditAgentRuntime(
            settings=scoped_cfg,
            db=db,
            mcp_server=mcp,
            llm_client=LLMClient(scoped_cfg, gpu_manager=gpu_manager),
            context_manager=ctx_mgr,
            tracer=tracer,
        )
        try:
            return await asyncio.to_thread(run_golden_eval, db, rag, scoped_runtime)
        finally:
            scoped_runtime.close()

    @app.get("/api/eval/latest")
    def eval_latest() -> dict[str, Any]:
        latest = db.get_latest_eval_run()
        if latest is None:
            return {"run": None}
        return latest

    @app.get("/api/eval/runs")
    def eval_runs(limit: int = 10) -> dict[str, Any]:
        items = db.list_eval_runs(limit=max(1, min(20, limit)))
        return {"items": items, "total": len(items)}

    # --- Traces & MCP JSON-RPC 2.0 -------------------------------------------

    @app.get("/api/traces")
    def get_traces(limit: int = 30) -> dict[str, Any]:
        data = tracer.list_traces(limit=max(1, min(100, limit)))
        return {
            "items": data["traces"],
            "traces": data["traces"],
            "summary": data["summary"],
            "totals": data["summary"],
        }

    @app.post("/mcp")
    @app.post("/api/mcp")
    async def mcp_jsonrpc(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Invalid JSON body"},
                },
                status_code=200,
            )
        if not isinstance(payload, dict):
            return JSONResponse(
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "JSON-RPC payload must be an object"},
                },
                status_code=200,
            )
        return JSONResponse(content=mcp.handle_jsonrpc(payload), status_code=200)

    # --- Hardened Static Web UI (Single-Port Serving) ------------------------

    def _serve_static(rel_path: str, request: Request) -> Response:
        clean = rel_path.lstrip("/") or "index.html"
        if clean == "favicon.ico" and not (static_root / "favicon.ico").exists():
            return Response(status_code=204, headers=UI_SECURITY_HEADERS)
        parts = Path(clean).parts
        if any(p in ("..", ".") or p.startswith(".") or p == "__pycache__" for p in parts):
            raise HTTPException(status_code=404, detail="Not found")
        target = (static_root / clean).resolve()
        if not target.is_relative_to(static_root) or not target.is_file():
            raise HTTPException(status_code=404, detail="Not found")
        if target.suffix.lower() not in ALLOWED_STATIC_EXTS:
            raise HTTPException(status_code=404, detail="Not found")

        stat = target.stat()
        etag = f'W/"{stat.st_mtime_ns}-{stat.st_size}"'
        cache_ctrl = (
            "no-cache"
            if target.suffix.lower() == ".html"
            else "public, max-age=60, must-revalidate"
        )
        headers = {
            **UI_SECURITY_HEADERS,
            "ETag": etag,
            "Cache-Control": cache_ctrl,
            "Vary": "Accept-Encoding",
        }

        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)

        raw = target.read_bytes()
        mime, _ = mimetypes.guess_type(target.name)
        media = mime or "application/octet-stream"
        if media.startswith("text/") or media in ("application/javascript", "application/json"):
            media = f"{media}; charset=utf-8"

        accept_enc = (request.headers.get("accept-encoding") or "").lower()
        if "gzip" in accept_enc and len(raw) >= 512:
            ckey = (str(target), stat.st_mtime_ns)
            body = gzip_cache.get(ckey)
            if body is None:
                body = gzip.compress(raw, compresslevel=5)
                if len(gzip_cache) > 32:
                    gzip_cache.clear()
                gzip_cache[ckey] = body
            headers["Content-Encoding"] = "gzip"
            return Response(content=body, media_type=media, headers=headers)

        return Response(content=raw, media_type=media, headers=headers)

    @app.get("/", include_in_schema=False)
    def serve_index(request: Request) -> Response:
        return _serve_static("index.html", request)

    @app.get("/{asset_path:path}", include_in_schema=False)
    def serve_asset(asset_path: str, request: Request) -> Response:
        if asset_path.startswith(("api/", "mcp")):
            raise HTTPException(status_code=404, detail="Not found")
        return _serve_static(asset_path, request)

    return app


app = create_app()
