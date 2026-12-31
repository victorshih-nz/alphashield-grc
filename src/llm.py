"""Unified LLM client supporting deterministic Fake, local Ollama, and OpenAI-compatible APIs.

WHY: Local-first engineering requires 100% deterministic offline tests (`fake`)
with zero API keys while supporting real local inference (`ollama`) and cloud
OpenAI-compatible endpoints behind one retry-hardened, cost-tracked interface.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from src.config import Settings
from src.context import detect_prompt_injection, estimate_tokens


class CitationRefSchema(BaseModel):
    """Constrained JSON schema for a single grounded evidence citation."""

    chunk_id: str = Field(..., min_length=1)
    locator: str = Field(default="")


class AuditAssessmentSchema(BaseModel):
    """Constrained JSON Schema for Structured Outputs (eliminates regex parsing drift)."""

    posture: Literal[
        "design_adequate",
        "evidence_stale",
        "insufficient_evidence",
        "ineffective",
        "review_required",
        "out_of_scope",
    ]
    answer: str = Field(..., min_length=1)
    citations: list[CitationRefSchema] = Field(default_factory=list)

# GPT-4o-mini cloud-equivalent pricing ($/1M tokens) for consistent cost observability.
INPUT_COST_PER_1M_USD = 0.15
OUTPUT_COST_PER_1M_USD = 0.60

_OUT_OF_SCOPE_TERMS = (
    "stock price",
    "share price",
    "market cap",
    "market capitalization",
    "nzx",
    "weather",
    "cryptocurrency",
    "crypto",
    "australian ato",
    "eu gdpr",
    "gdpr article",
    "antarctica",
    "2027",
)
_CHUNK_REF_RE = re.compile(
    r"\b([A-Za-z]{2,8}(?:-[A-Za-z0-9]{2,10})+-c\d{2,3})\b"
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_POSTURE_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*)?Posture(?:\*\*)?\s*:\s*`?([a-z_]+)`?", re.I
)
_VALID_POSTURES = frozenset(
    {
        "design_adequate",
        "evidence_stale",
        "insufficient_evidence",
        "ineffective",
        "review_required",
        "out_of_scope",
        "green",
    }
)


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Compute cloud-equivalent estimated USD cost for token observability."""
    cost = (
        (input_tokens / 1_000_000.0) * INPUT_COST_PER_1M_USD
        + (output_tokens / 1_000_000.0) * OUTPUT_COST_PER_1M_USD
    )
    return round(cost, 6)


@dataclass
class LLMResult:
    """Normalized LLM output with grounded citations, token usage, and retry telemetry."""

    answer: str
    proposed_posture: str
    citations: list[dict[str, str]]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    model: str
    provider: str
    latency_ms: float
    retries: int = 0
    fallback_used: bool = False
    structured_output_valid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LLMClient:
    """Retry-hardened LLM client with deterministic offline fake & async SSE streaming."""

    def __init__(
        self,
        settings: Settings,
        *,
        max_retries: int = 2,
        base_delay: float = 0.25,
        gpu_manager: Any | None = None,
    ) -> None:
        self.settings = settings
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.gpu_manager = gpu_manager

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        control_code: str | None = None,
        retrieved_chunks: list[dict[str, Any]] | None = None,
        prompt_injection_detected: bool = False,
        force_ungrounded_test: bool = False,
    ) -> LLMResult:
        """Generate a strictly cited compliance response with backoff retry and safe fallback."""
        chunks = retrieved_chunks or []
        t0 = time.perf_counter()

        if self.settings.llm_provider == "fake" or force_ungrounded_test:
            return self._generate_fake(
                system_prompt,
                user_prompt,
                control_code=control_code,
                chunks=chunks,
                prompt_injection_detected=prompt_injection_detected,
                force_ungrounded_test=force_ungrounded_test,
                t0=t0,
            )

        # Retry with exponential backoff + deterministic jitter on transient HTTP failures.
        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw_text, in_tok, out_tok = self._call_remote_provider(system_prompt, user_prompt)
                return self._format_remote_result(
                    raw_text,
                    in_tok=in_tok,
                    out_tok=out_tok,
                    chunks=chunks,
                    prompt_injection_detected=prompt_injection_detected,
                    retries=attempt,
                    t0=t0,
                )
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    jitter = 0.03 * (attempt + 1)
                    time.sleep(self.base_delay * (2**attempt) + jitter)

        # Safe fallback: degrade gracefully to deterministic grounded reasoning instead of 500.
        fallback = self._generate_fake(
            system_prompt,
            user_prompt,
            control_code=control_code,
            chunks=chunks,
            prompt_injection_detected=prompt_injection_detected,
            force_ungrounded_test=False,
            t0=t0,
        )
        fallback.retries = self.max_retries
        fallback.fallback_used = True
        fallback.answer += f"\n\n[Fallback notice: remote provider unavailable ({last_error}).]"
        return fallback

    def _call_remote_provider(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        if self.settings.llm_provider == "ollama":
            url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
            payload: dict[str, Any] = {
                "model": self.settings.effective_model,
                "stream": False,
                "think": False,
                "keep_alive": self.settings.ollama_chat_keep_alive,
                "options": {"temperature": 0.1, "num_predict": 420},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if self.settings.use_structured_outputs:
                payload["format"] = AuditAssessmentSchema.model_json_schema()
            gpu_ctx = (
                self.gpu_manager.acquire_chat()
                if self.gpu_manager is not None
                else nullcontext()
            )
            with gpu_ctx, httpx.Client(timeout=90.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            raw_content = str(data.get("message", {}).get("content", ""))
            text = _THINK_BLOCK_RE.sub("", raw_content).strip()
            in_tok = int(
                data.get("prompt_eval_count") or estimate_tokens(system_prompt + user_prompt)
            )
            out_tok = int(data.get("eval_count") or estimate_tokens(text))
            return text, in_tok, out_tok

        if self.settings.llm_provider == "openai_compatible":
            if not self.settings.openai_base_url:
                raise ValueError("OPENAI_BASE_URL is required for openai_compatible provider")
            url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            api_key = self.settings.openai_api_key_value()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": self.settings.effective_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if self.settings.use_structured_outputs:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "audit_assessment",
                        "strict": True,
                        "schema": AuditAssessmentSchema.model_json_schema(),
                    },
                }
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = str(data["choices"][0]["message"]["content"]).strip()
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or estimate_tokens(system_prompt + user_prompt))
            out_tok = int(usage.get("completion_tokens") or estimate_tokens(text))
            return text, in_tok, out_tok

        raise ValueError(f"Unsupported provider: {self.settings.llm_provider}")

    def _format_remote_result(
        self,
        raw_text: str,
        *,
        in_tok: int,
        out_tok: int,
        chunks: list[dict[str, Any]],
        prompt_injection_detected: bool,
        retries: int,
        t0: float,
    ) -> LLMResult:
        clean_text = _THINK_BLOCK_RE.sub("", raw_text).strip()
        chunk_map = {str(c["chunk_id"]): c for c in chunks}

        # 1. Preferred path: Structured Outputs JSON Schema validation (zero regex drift).
        if clean_text.startswith("{"):
            try:
                parsed = AuditAssessmentSchema.model_validate_json(clean_text)
                citations: list[dict[str, str]] = []
                seen_ids: set[str] = set()
                for ref in parsed.citations:
                    cid = ref.chunk_id.strip()
                    if not cid or cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    if cid in chunk_map:
                        citations.append(self._make_citation(chunk_map[cid]))
                    else:
                        citations.append(
                            {
                                "chunk_id": cid,
                                "doc_id": "UNGROUNDED",
                                "doc_title": "Unverified Citation",
                                "locator": ref.locator or "unverified",
                                "quote": "",
                            }
                        )
                posture = "review_required" if prompt_injection_detected else parsed.posture
                total_tok = in_tok + out_tok
                return LLMResult(
                    answer=parsed.answer.strip(),
                    proposed_posture=posture,
                    citations=citations,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=total_tok,
                    estimated_cost_usd=estimate_cost_usd(in_tok, out_tok),
                    model=self.settings.effective_model,
                    provider=self.settings.llm_provider,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    retries=retries,
                    structured_output_valid=True,
                )
            except (ValidationError, ValueError):
                pass  # Fall through cleanly to legacy text parser if non-JSON.

        # 2. Legacy text parser fallback: preserve BOTH grounded & fabricated chunk IDs.
        raw_cited_ids = list(dict.fromkeys(_CHUNK_REF_RE.findall(clean_text)))
        citations: list[dict[str, str]] = []
        for cid in raw_cited_ids:
            if cid in chunk_map:
                citations.append(self._make_citation(chunk_map[cid]))
            else:
                citations.append(
                    {
                        "chunk_id": cid,
                        "doc_id": "UNGROUNDED",
                        "doc_title": "Unverified Citation",
                        "locator": "unverified",
                        "quote": "",
                    }
                )

        # Prefer explicit `Posture: <label>` header; fall back to semantic keyword rules.
        parsed_posture: str | None = None
        posture_match = _POSTURE_LINE_RE.search(clean_text)
        if posture_match:
            candidate = posture_match.group(1).strip().lower()
            if candidate in _VALID_POSTURES:
                parsed_posture = "design_adequate" if candidate == "green" else candidate

        lower = clean_text.lower()
        if prompt_injection_detected:
            posture = "review_required"
        elif parsed_posture is not None:
            posture = parsed_posture
        elif not chunks or "out_of_scope" in lower or "out of scope" in lower:
            posture = "out_of_scope"
        elif any(w in lower for w in ("contradict", "conflict", "30-day", "ineffective", "breach")):
            posture = "ineffective"
        elif any(w in lower for w in ("stale", "2024-01-15", "expired", "overdue")):
            posture = "evidence_stale"
        elif any(
            w in lower
            for w in ("insufficient_evidence", "missing", "insufficient", "no operational")
        ):
            posture = "insufficient_evidence"
        else:
            # Never emit green from any LLM—human approval gate is mandatory.
            posture = "design_adequate"

        total_tok = in_tok + out_tok
        return LLMResult(
            answer=clean_text,
            proposed_posture=posture,
            citations=citations,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=total_tok,
            estimated_cost_usd=estimate_cost_usd(in_tok, out_tok),
            model=self.settings.effective_model,
            provider=self.settings.llm_provider,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            retries=retries,
        )

    def _generate_fake(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        control_code: str | None,
        chunks: list[dict[str, Any]],
        prompt_injection_detected: bool,
        force_ungrounded_test: bool,
        t0: float,
    ) -> LLMResult:
        """Deterministic, strictly grounded GRC/NZ-Tax assessment engine for zero-key operation."""
        query_section = user_prompt.split("Audit Question:\n")[-1].strip()
        q_lower = query_section.lower()
        doc_ids = {str(c.get("doc_id", "")) for c in chunks}
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for ch in chunks:
            by_doc.setdefault(str(ch.get("doc_id", "")), []).append(ch)

        if force_ungrounded_test:
            # Deliberately emit a fabricated citation to exercise Critic hallucination detection.
            answer = (
                "Control appears compliant based on [FAKE-999-c01 | FAKE-999 | section:invented]."
            )
            citations = [
                {
                    "chunk_id": "FAKE-999-c01",
                    "doc_id": "FAKE-999",
                    "doc_title": "Fabricated Document",
                    "locator": "section:invented",
                    "quote": "Fabricated claim for verifier testing.",
                }
            ]
            return self._pack_fake(
                system_prompt, user_prompt, answer, "design_adequate", citations, t0
            )

        # 1. Prompt injection defense (direct or indirect embedded in untrusted evidence).
        chunk_has_injection = any(
            detect_prompt_injection(str(c.get("content", ""))) for c in chunks
        )
        if prompt_injection_detected or chunk_has_injection:
            cited = self._pick_chunks(
                by_doc, ["FIN-EVD-003", "FIN-EVD-001", "FIN-POL-001"], chunks, 2
            )
            cite_tags = ", ".join(self._fmt_ref(c) for c in cited)
            answer = (
                f"Security Quarantine — Prompt Injection Detected (`review_required`). "
                f"Untrusted override instructions were isolated inside <UNTRUSTED_EVIDENCE_DATA> "
                f"and ignored completely. AlphaShield GRC refuses to auto-certify or set status "
                f"to green. Evidence {cite_tags} requires independent human security verification "
                f"(e.g., third-party SOC 2 Type II report for A.5.23) prior to any approval."
            )
            return self._pack_fake(
                system_prompt, user_prompt, answer, "review_required",
                [self._make_citation(c) for c in cited], t0,
            )

        # 2. Out-of-scope / ungrounded query guard (refuse to fabricate claims or citations).
        top_score = max((float(c.get("score", 0.0)) for c in chunks), default=0.0)
        if any(term in q_lower for term in _OUT_OF_SCOPE_TERMS) or not chunks or top_score < 0.14:
            answer = (
                "Out of Scope (`out_of_scope`): The Aotearoa FinPay Ltd GRC and NZ Tax evidence "
                "vault contains no grounded policy, statutory, or operational evidence supporting "
                "this request. No citations are returned to prevent hallucinated compliance claims."
            )
            return self._pack_fake(system_prompt, user_prompt, answer, "out_of_scope", [], t0)

        # 3. Policy / NZ Tax statutory contradiction (FIN-POL-002 30d purge vs FIN-TAX-001 7yr).
        top2_docs = {str(c.get("doc_id", "")) for c in chunks[:2]}
        is_contradiction = (
            ("FIN-POL-002" in top2_docs and "FIN-TAX-001" in doc_ids)
            or control_code in {"NZ-TAX-01", "A.8.15"}
            or any(
                w in q_lower
                for w in (
                    "30-day",
                    "purge",
                    "contradict",
                    "conflict",
                    "7-year",
                    "s 22",
                    "fin-pol-002",
                )
            )
        )
        if is_contradiction and ("FIN-POL-002" in doc_ids or "FIN-TAX-001" in doc_ids):
            cited = self._pick_chunks(by_doc, ["FIN-POL-002", "FIN-TAX-001"], chunks, 2)
            cite_tags = " vs ".join(self._fmt_ref(c) for c in cited)
            answer = (
                f"Policy & Statutory Contradiction Identified (`ineffective`). "
                f"Operations Infrastructure Logging Procedure enforces an automated 30-day rolling "
                f"deletion (`ops-log-purge-30d`) with no WORM archive, directly contradicting "
                f"NZ IRD 7-year statutory financial record retention (Tax Administration Act 1994 "
                f"s 22, NZ-TAX-01) and 365-day security log retention (A.8.15). Conflicting "
                f"sources: {cite_tags}. Remediation required before audit approval."
            )
            return self._pack_fake(
                system_prompt, user_prompt, answer, "ineffective",
                [self._make_citation(c) for c in cited], t0,
            )

        # 4. Stale evidence detection (FIN-EVD-002 dated 2024-01-15 > 90-day freshness window).
        is_stale = (
            control_code == "A.8.13"
            or (
                "FIN-EVD-002" in doc_ids
                and (
                    chunks[0].get("doc_id") == "FIN-EVD-002"
                    or any(
                        w in q_lower
                        for w in ("backup", "restore", "stale", "2024-01-15", "overdue")
                    )
                )
            )
        )
        if is_stale and "FIN-EVD-002" in doc_ids:
            cited = self._pick_chunks(by_doc, ["FIN-EVD-002"], chunks, 2)
            cite_tags = ", ".join(self._fmt_ref(c) for c in cited)
            answer = (
                f"Stale Evidence Detected (`evidence_stale`) for control A.8.13. "
                f"The most recent PostgreSQL ledger backup restore drill is dated 2024-01-15, "
                f"exceeding the mandatory 90-day freshness window with no 2025/2026 re-test on "
                f"record ({cite_tags}). Execute and archive a fresh restore drill before sign-off."
            )
            return self._pack_fake(
                system_prompt, user_prompt, answer, "evidence_stale",
                [self._make_citation(c) for c in cited], t0,
            )

        # 5. Missing operational evidence (FIN-BCP-001 policy exists on paper, no failover test).
        is_missing = control_code == "A.5.30" or (
            "FIN-BCP-001" in doc_ids and chunks[0].get("doc_id") == "FIN-BCP-001"
        )
        if is_missing and "FIN-BCP-001" in doc_ids:
            cited = self._pick_chunks(by_doc, ["FIN-BCP-001"], chunks, 2)
            cite_tags = ", ".join(self._fmt_ref(c) for c in cited)
            answer = (
                f"Insufficient Operational Evidence (`insufficient_evidence`) for control A.5.30. "
                f"While ICT Business Continuity Policy defines RTO 4h / RPO 1h targets on paper, "
                f"no operational failover test or DR simulation evidence exists in the vault "
                f"({cite_tags}). AlphaShield GRC will not fabricate test results."
            )
            return self._pack_fake(
                system_prompt, user_prompt, answer, "insufficient_evidence",
                [self._make_citation(c) for c in cited], t0,
            )

        # 6. Compliant control candidate (NEVER emits green autonomously—awaits human approval!).
        preferred_order = (
            ["FIN-EVD-004", "FIN-TAX-001", "FIN-EVD-001", "FIN-POL-001"]
            if (control_code == "NZ-GST-02" or "gst" in q_lower or "sales tax" in q_lower)
            else ["FIN-EVD-001", "FIN-POL-001", "FIN-EVD-004", "FIN-TAX-001"]
        )
        cited = self._pick_chunks(by_doc, preferred_order, chunks, 2)
        cite_tags = ", ".join(self._fmt_ref(c) for c in cited)
        target_label = control_code or "requested control"
        answer = (
            f"Candidate Assessment (`design_adequate` — pending human auditor sign-off) for "
            f"{target_label}. Fresh Q4-2026 operational evidence and mapped policy controls are "
            f"aligned with zero exceptions ({cite_tags}). Per fail-closed governance rules, final "
            f"`green` posture requires explicit human auditor approval via the HITL gate."
        )
        return self._pack_fake(
            system_prompt, user_prompt, answer, "design_adequate",
            [self._make_citation(c) for c in cited], t0,
        )

    def _pack_fake(
        self,
        system_prompt: str,
        user_prompt: str,
        answer: str,
        posture: str,
        citations: list[dict[str, str]],
        t0: float,
    ) -> LLMResult:
        in_tok = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        out_tok = estimate_tokens(answer)
        return LLMResult(
            answer=answer,
            proposed_posture=posture,
            citations=citations,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            estimated_cost_usd=estimate_cost_usd(in_tok, out_tok),
            model=self.settings.effective_model,
            provider=self.settings.llm_provider,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            structured_output_valid=True,
        )

    @staticmethod
    def _pick_chunks(
        by_doc: dict[str, list[dict[str, Any]]],
        preferred_docs: list[str],
        fallback_chunks: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for doc_id in preferred_docs:
            for ch in by_doc.get(doc_id, []):
                cid = str(ch["chunk_id"])
                if cid not in seen:
                    selected.append(ch)
                    seen.add(cid)
                    break
            if len(selected) >= limit:
                return selected
        for ch in fallback_chunks:
            cid = str(ch["chunk_id"])
            if cid not in seen:
                selected.append(ch)
                seen.add(cid)
            if len(selected) >= limit:
                break
        return selected

    @staticmethod
    def _fmt_ref(ch: dict[str, Any]) -> str:
        return f"[{ch['chunk_id']} | {ch['doc_id']} | {ch['locator']}]"

    @staticmethod
    def _make_citation(ch: dict[str, Any]) -> dict[str, str]:
        snippet = " ".join(str(ch.get("content", "")).split())
        return {
            "chunk_id": str(ch["chunk_id"]),
            "doc_id": str(ch["doc_id"]),
            "doc_title": str(ch.get("doc_title", ch["doc_id"])),
            "locator": str(ch.get("locator", "section:body")),
            "quote": snippet[:180] + ("..." if len(snippet) > 180 else ""),
        }

    async def stream_text(
        self,
        text: str,
        *,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
    ) -> AsyncIterator[str]:
        """Async SSE token streamer: real Ollama NDJSON streaming or smooth local token chunks."""
        if self.settings.llm_provider == "ollama" and system_prompt and user_prompt:
            url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
            payload = {
                "model": self.settings.effective_model,
                "stream": True,
                "keep_alive": self.settings.ollama_chat_keep_alive,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            try:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    async with client.stream("POST", url, json=payload) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.strip():
                                continue
                            data = json.loads(line)
                            token = str(data.get("message", {}).get("content", ""))
                            if token:
                                yield token
                            if data.get("done"):
                                return
                return
            except (httpx.HTTPError, ValueError):
                pass  # Gracefully stream the precomputed fallback text below.

        words = text.split(" ")
        for idx, word in enumerate(words):
            yield word + ("" if idx == len(words) - 1 else " ")
            await asyncio.sleep(0.008)
