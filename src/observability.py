"""Langfuse-compatible local SQLite trace & span recorder with optional cloud export.

WHY: Observability shouldn't require standing up external SaaS before writing your
first agent. Persisting structured Trace -> Span trees directly in SQLite gives
instant token/cost/latency visibility locally while exporting asynchronously to
Langfuse whenever credentials are provided.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any

import httpx

from src.config import Settings
from src.db import Database, utc_now


class TraceRecorder:
    """Records hierarchical agent traces & spans locally with optional Langfuse ingestion."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def start_trace(
        self,
        *,
        thread_id: str,
        query: str,
        prompt_version: str,
        model: str,
    ) -> str:
        trace_id = f"tr-{uuid.uuid4().hex[:12]}"
        self.db.insert_trace(
            {
                "trace_id": trace_id,
                "thread_id": thread_id,
                "query": query,
                "prompt_version": prompt_version,
                "model": model,
                "status": "running",
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "latency_ms": 0.0,
                "created_at": utc_now(),
            }
        )
        return trace_id

    def record_span(
        self,
        trace_id: str,
        *,
        name: str,
        kind: str,
        status: str = "ok",
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
        parent_span_id: str | None = None,
    ) -> str:
        span_id = f"sp-{uuid.uuid4().hex[:12]}"
        self.db.insert_span(
            {
                "span_id": span_id,
                "trace_id": trace_id,
                "parent_span_id": parent_span_id,
                "name": name,
                "kind": kind,
                "status": status,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "latency_ms": round(float(latency_ms), 2),
                "metadata": metadata or {},
                "started_at": utc_now(),
            }
        )
        return span_id

    def finish_trace(
        self,
        trace_id: str,
        *,
        status: str = "completed",
        total_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        latency_ms: float = 0.0,
    ) -> None:
        self.db.update_trace(
            trace_id,
            status=status,
            total_tokens=int(total_tokens),
            estimated_cost_usd=round(float(estimated_cost_usd), 6),
            latency_ms=round(float(latency_ms), 2),
        )
        if self._langfuse_enabled():
            trace = self.db.get_trace(trace_id)
            if trace:
                self._export_langfuse_async(trace)

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        return self.db.get_trace(trace_id)

    def list_traces(self, limit: int = 30) -> dict[str, Any]:
        traces = self.db.list_traces(limit=limit)
        count = len(traces)
        total_tokens = sum(int(t["total_tokens"]) for t in traces)
        total_cost = round(sum(float(t["estimated_cost_usd"]) for t in traces), 6)
        avg_latency = (
            round(sum(float(t["latency_ms"]) for t in traces) / count, 2) if count else 0.0
        )
        return {
            "traces": traces,
            "summary": {
                "count": count,
                "total_tokens": total_tokens,
                "total_cost_usd": total_cost,
                "avg_latency_ms": avg_latency,
            },
        }

    def _langfuse_enabled(self) -> bool:
        return bool(self.settings.langfuse_public_key and self.settings.langfuse_secret_key_value())

    def _export_langfuse_async(self, trace: dict[str, Any]) -> None:
        """Fire-and-forget background export to Langfuse `/api/public/ingestion`."""
        public_key = self.settings.langfuse_public_key
        secret_key = self.settings.langfuse_secret_key_value()
        if not public_key or not secret_key:
            return
        url = f"{self.settings.langfuse_host.rstrip('/')}/api/public/ingestion"
        batch: list[dict[str, Any]] = [
            {
                "id": trace["trace_id"],
                "type": "trace-create",
                "timestamp": trace["created_at"],
                "body": {
                    "id": trace["trace_id"],
                    "name": "alphashield-grc-audit",
                    "sessionId": trace["thread_id"],
                    "input": trace["query"],
                    "metadata": {
                        "prompt_version": trace["prompt_version"],
                        "model": trace["model"],
                        "status": trace["status"],
                        "total_tokens": trace["total_tokens"],
                        "estimated_cost_usd": trace["estimated_cost_usd"],
                    },
                },
            }
        ]
        for sp in trace.get("spans", []):
            batch.append(
                {
                    "id": sp["span_id"],
                    "type": "span-create",
                    "timestamp": sp["started_at"],
                    "body": {
                        "id": sp["span_id"],
                        "traceId": trace["trace_id"],
                        "parentObservationId": sp.get("parent_span_id"),
                        "name": sp["name"],
                        "metadata": {
                            "kind": sp["kind"],
                            "status": sp["status"],
                            "latency_ms": sp["latency_ms"],
                            **sp.get("metadata", {}),
                        },
                    },
                }
            )

        def _post() -> None:
            try:
                with httpx.Client(timeout=3.0) as client:
                    client.post(url, auth=(public_key, secret_key), json={"batch": batch})
            except httpx.HTTPError:
                pass  # Never break local execution if optional cloud telemetry is unreachable.

        threading.Thread(target=_post, daemon=True).start()
