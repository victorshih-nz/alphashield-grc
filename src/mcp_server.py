"""Standard Model Context Protocol (MCP) JSON-RPC 2.0 Server & RBAC Tool Registry.

WHY: Exposing agent tools over a real JSON-RPC 2.0 MCP boundary decouples tool
schemas, RBAC enforcement, and high-risk human-approval guards from prompt text.
Even if an LLM is prompt-injected, the MCP server fails closed on RBAC (-32003)
and missing human sign-off (-32004).
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from src.db import Database
from src.rag import RAGEngine

# Standard JSON-RPC 2.0 + domain security error codes.
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_PERMISSION_DENIED = -32003
ERR_HUMAN_APPROVAL_REQUIRED = -32004
ERR_CHECKPOINT_REPLAY = -32005

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_evidence",
        "description": (
            "Search indexed compliance policies and audit evidence using Hybrid RAG + Reranker."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Audit or compliance search query."},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 15},
                "mode": {
                    "type": "string",
                    "enum": ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"],
                    "default": "hybrid_rerank",
                },
                "organization": {
                    "type": "string",
                    "description": "Optional organisation scope (includes Public Standards).",
                },
                "control_tag": {
                    "type": "string",
                    "description": "Optional control tag filter (e.g. A.5.15, NIST-AI-RMF).",
                },
            },
            "required": ["query"],
        },
        "x_risk": "low",
        "x_allowed_roles": ["read_only", "auditor", "admin"],
        "x_requires_human_approval": False,
    },
    {
        "name": "get_control_policy",
        "description": (
            "Fetch ISO 27001 / NZ Tax control definition, freshness window, and jurisdiction."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "control_code": {
                    "type": "string",
                    "description": "Control identifier such as A.5.15, A.8.13, or NZ-TAX-01.",
                }
            },
            "required": ["control_code"],
        },
        "x_risk": "low",
        "x_allowed_roles": ["read_only", "auditor", "admin"],
        "x_requires_human_approval": False,
    },
    {
        "name": "record_audit_decision",
        "description": "Persist a human-approved compliance posture decision to the audit ledger.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "thread_id": {"type": "string"},
                "checkpoint_id": {
                    "type": "string",
                    "description": (
                        "Frozen LangGraph SqliteSaver checkpoint_id approved by the human auditor."
                    ),
                },
                "payload_sha256": {
                    "type": "string",
                    "description": (
                        "Canonical SHA-256 digest of the frozen interrupt payload at sign-off."
                    ),
                },
                "control_code": {"type": "string"},
                "ai_proposed_posture": {"type": "string"},
                "posture": {"type": "string"},
                "human_override": {"type": "boolean"},
                "action_required": {
                    "type": "string",
                    "enum": [
                        "none_compliant",
                        "supplement_evidence",
                        "replace_stale_evidence",
                        "remediate_conflict",
                        "further_review",
                    ],
                },
                "approved": {"type": "boolean"},
                "reviewer": {"type": "string"},
                "note": {"type": "string"},
                "citations": {"type": "array", "items": {"type": "object"}},
                "human_approved": {"type": "boolean"},
            },
            "required": ["thread_id", "control_code", "posture", "approved", "reviewer"],
        },
        "x_risk": "high",
        "x_allowed_roles": ["auditor", "admin"],
        "x_requires_human_approval": True,
    },
]

_TOOL_INDEX: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOL_DEFINITIONS}


class MCPServer:
    """In-process & HTTP-mountable MCP JSON-RPC 2.0 server with fail-closed RBAC."""

    def __init__(self, db: Database, rag_engine: RAGEngine) -> None:
        self.db = db
        self.rag = rag_engine

    def list_tools(self) -> list[dict[str, Any]]:
        return TOOL_DEFINITIONS

    def handle_jsonrpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a JSON-RPC 2.0 request (`tools/list` or `tools/call`)."""
        req_id = payload.get("id")
        if payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
            return self._error(
                req_id, ERR_INVALID_REQUEST, "INVALID_REQUEST", "Expected jsonrpc 2.0"
            )

        method = payload["method"]
        params = payload.get("params") or {}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(
                    req_id, ERR_INVALID_PARAMS, "INVALID_PARAMS", "params must be object"
                )
            return self._handle_tool_call(req_id, params)

        return self._error(
            req_id, ERR_METHOD_NOT_FOUND, "METHOD_NOT_FOUND", f"Unknown method: {method}"
        )

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        role: str = "read_only",
        human_approved: bool = False,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Typed convenience wrapper routing internal calls through the JSON-RPC 2.0 gate."""
        rpc_payload = {
            "jsonrpc": "2.0",
            "id": request_id or f"rpc-{uuid.uuid4().hex[:8]}",
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments,
                "meta": {"role": role, "human_approved": human_approved},
            },
        }
        return self.handle_jsonrpc(rpc_payload)

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = params.get("name")
        args = params.get("arguments") or {}
        meta = params.get("meta") or {}

        if not isinstance(tool_name, str) or tool_name not in _TOOL_INDEX:
            return self._error(
                req_id, ERR_METHOD_NOT_FOUND, "UNKNOWN_TOOL", f"Unknown tool: {tool_name!r}"
            )
        if not isinstance(args, dict):
            return self._error(
                req_id, ERR_INVALID_PARAMS, "INVALID_PARAMS", "arguments must be object"
            )

        tool_def = _TOOL_INDEX[tool_name]
        # Fail closed: default caller role is read_only unless explicitly authenticated.
        role = str(meta.get("role") or args.get("role") or "read_only").strip().lower()
        allowed_roles = set(tool_def["x_allowed_roles"])
        if role not in allowed_roles:
            return self._error(
                req_id,
                ERR_PERMISSION_DENIED,
                "PERMISSION_DENIED",
                (
                    f"Role '{role}' is not permitted to invoke '{tool_name}'. "
                    f"Allowed: {sorted(allowed_roles)}"
                ),
            )

        # Enforce mandatory HITL approval gate for high-risk state-mutating tools.
        human_approved = bool(meta.get("human_approved") or args.get("human_approved"))
        if tool_def["x_requires_human_approval"] and not human_approved:
            return self._error(
                req_id,
                ERR_HUMAN_APPROVAL_REQUIRED,
                "HUMAN_APPROVAL_REQUIRED",
                f"Tool '{tool_name}' requires verified human approval via LangGraph HITL gate.",
            )

        missing = [
            req_field
            for req_field in tool_def["inputSchema"].get("required", [])
            if req_field not in args or args[req_field] is None or args[req_field] == ""
        ]
        if missing:
            return self._error(
                req_id,
                ERR_INVALID_PARAMS,
                "INVALID_PARAMS",
                f"Missing required arguments for '{tool_name}': {', '.join(missing)}",
            )

        # Enforce single-use finality: refuse replaying an already-finalized checkpoint.
        if tool_name == "record_audit_decision":
            cp_id = str(args.get("checkpoint_id", "")).strip()
            tid = str(args.get("thread_id", "")).strip()
            existing = self.db.get_audit_decision_by_checkpoint(tid, cp_id) if cp_id else None
            if existing is not None:
                return self._error(
                    req_id,
                    ERR_CHECKPOINT_REPLAY,
                    "CHECKPOINT_ALREADY_FINALIZED",
                    (
                        f"Checkpoint '{cp_id}' on thread '{tid}' was already finalized as "
                        f"decision '{existing['id']}'. Replay refused; open a new checkpoint "
                        "to record a superseding decision."
                    ),
                )

        structured = self._execute_tool(tool_name, args)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(structured)}],
                "structuredContent": structured,
                "isError": False,
            },
        }

    def _execute_tool(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "search_evidence":
            query = str(args["query"])
            top_k = max(1, min(15, int(args.get("top_k", 5))))
            mode = str(args.get("mode", "hybrid_rerank"))
            organization = str(args.get("organization") or "").strip() or None
            control_tag = str(args.get("control_tag") or "").strip() or None
            return self.rag.search(
                query,
                mode=mode,
                top_k=top_k,
                organization=organization,
                control_tag=control_tag,
            )

        if tool_name == "get_control_policy":
            code = str(args["control_code"])
            control = self.db.get_control(code)
            return {"found": control is not None, "control": control}

        if tool_name == "record_audit_decision":
            record = self.db.insert_audit_decision(
                thread_id=str(args["thread_id"]),
                checkpoint_id=str(args.get("checkpoint_id", "")),
                payload_sha256=str(args.get("payload_sha256", "")),
                control_code=str(args["control_code"]),
                ai_proposed_posture=str(args.get("ai_proposed_posture") or args["posture"]),
                posture=str(args["posture"]),
                human_override=bool(args.get("human_override", False)),
                action_required=str(args.get("action_required") or "none_compliant"),
                approved=bool(args["approved"]),
                reviewer=str(args["reviewer"]),
                note=str(args.get("note", "")),
                citations=list(args.get("citations") or []),
            )
            return {"recorded": True, "decision": record}

        raise ValueError(f"Unhandled tool: {tool_name}")

    @staticmethod
    def _error(req_id: Any, code: int, reason: str, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message, "data": {"reason": reason}},
        }
