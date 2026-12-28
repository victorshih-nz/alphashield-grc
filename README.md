# AlphaShield GRC — AI Agent Studio (LangGraph · MCP · Hybrid/Rerank RAG · Live Eval)

A KISS, single-port, local-first **ISO 27001, NZISM/NZ NCSC, NIST & NZ Tax Compliance AI Agent** built by **Victor Shih** to demonstrate production-grade AI governance and agent engineering end to end:

- **Hybrid RAG, NLP Dynamic Chunking & 768d Local Embeddings**: Real PDF (`pypdf`) & Markdown ingestion with SHA-256 duplicate-upload deduplication, abbreviation-safe sentence splitting, atomic Markdown table protection, complete-sentence overlap, optional semantic cosine-drop breakpoints (`fixed` | `sentence` | `semantic`), Organization & Control Tag metadata filtering, SQLite FTS5 **BM25** + switchable **64-dim Hash / 768-dim Ollama `nomic-embed-text`** + **RRF** + **Explainable 5-Feature Reranker**.
- **Stateful LangGraph Orchestration & Auditor Override**: Explicit `StateGraph` (`Planner → Retriever (MCP) → Assessor → Critic/Verifier ⟲ → Human Approval Gate → Finalize`) with `max_steps` anti-loop guard, Critic hallucination self-correction, **`langgraph.types.interrupt()`**, **`SqliteSaver`** durable checkpointing, **Auditor Final Posture Override**, **Evidence Action tags** (Supplement / Replace / CAPA), and one-click **CSV Compliance Checklist export**.
- **Fail-Closed MCP (JSON-RPC 2.0) + Replay-Protected Audit Ledger**: Autonomous agent calls are restricted to read-only tools (`search_evidence`, `get_control_policy`); high-risk ledger writes (`record_audit_decision`) fail closed on RBAC (`-32003`), missing human sign-off (`-32004`), state drift (`HTTP 409`), and checkpoint replay (`-32005 CHECKPOINT_ALREADY_FINALIZED`). Every sign-off pins `reviewer`, frozen `checkpoint_id`, and canonical `payload_sha256`.
- **Decoder-Level Structured Outputs & Context Engineering**: Pydantic JSON Schema constrained decoding (Ollama `format` / OpenAI `response_format`), token budgeting, multi-turn rolling summary compaction, prompt template versioning (`grc-audit-v1.5`), and `<UNTRUSTED_EVIDENCE_DATA>` prompt-injection isolation.
- **25-Case Golden Evaluation (CI + Live Local GPU)**: Automated 4-mode Retrieval Ablation (`BM25` vs `Dense` vs `Hybrid RRF` vs `Hybrid+Rerank`), Critic pass-1 catch vs. `max_steps` halt telemetry, fault-injection probe verification, and live local RTX 5060 benchmarks (`qwen3:8b` + `nomic-embed-text` 768d at `$0` API cost).

---

## Visual Showcase

### 1. Agent Studio — LangGraph 6-Node DAG, SSE Streaming, Prompt Injection Shield & HITL Approval
![Agent Studio — LangGraph Execution DAG, Prompt Injection Shield & MCP Calls](docs/screenshots/01-agent-studio-langgraph-dag.png)

### 2. Golden Evaluation & 4-Mode Retrieval Ablation (25 Cases)
![Golden Eval — 100% Task Success, 97.7% Recall@3 & MRR@5 Ablation + Bad Case Diagnosis](docs/screenshots/03-golden-eval-ablation.png)

### 3. RAG & Rerank Lab — PDF/Markdown Chunking & Hybrid Rerank Inspector
![RAG & Rerank Lab — Knowledge Vault & Chunk Inspector](docs/screenshots/02-rag-rerank-vault.png)

### 4. Traces & MCP Lab — Langfuse-Style Span Waterfall, Token/Cost Telemetry & JSON-RPC RBAC
![Traces & MCP Lab — Span Waterfall & MCP Permission Enforcement](docs/screenshots/04-traces-mcp-lab.png)

---

## Measured Benchmark Results (25-Case Golden Suite)

| Retrieval Mode | Recall@3 | MRR@5 | Avg Latency | Key Takeaway |
|---|---:|---:|---:|---|
| **BM25 Only** (SQLite FTS5) | 95.5% | 94.3% | 2.5 ms | Strong exact clause IDs, misses paraphrased concepts |
| **Dense Only** (64-dim semantic) | 97.7% | 88.6% | 2.4 ms | High recall, lower top-1 precision across similar clauses |
| **Hybrid RRF** ($k=60$) | 97.7% | 97.0% | 2.5 ms | +8.4 pp MRR over dense-only |
| **Hybrid + Cross-Feature Rerank** | **97.7%** | **97.7%** | **3.2 ms** | +9.1 pp MRR over dense-only with per-doc diversity demotion |

- **E2E Agent Quality (Deterministic CI)**: **100% Task Success (25/25)** · **100% Citation Grounding** · **100% Prompt Injection Defense** · **P95 Latency 28 ms** · **Fault-Injection Probe VERIFIED**.
- **Live Local GPU Benchmark (RTX 5060 8 GB · Ollama `qwen3:8b` + `nomic-embed-text` 768d · `$0` API cost)**: **100% JSON Schema Valid (25/25)** · **100% Citation Grounding (25/25)** · **100% Pass-1 Clean** · **0 `max_steps` Halts** · **96%–100% Task Success** · **Hybrid+Rerank `97.7%` MRR@5 (+9.8 pp over pure 768d dense `87.9%`)**. See full breakdown in [docs/V1_2_UPGRADE_REPORT.md](docs/V1_2_UPGRADE_REPORT.md).

---

## 30-Second Quickstart (One Command, Single Port)

```powershell
# Windows PowerShell
.\start.ps1
```

Or directly with Python:

```bash
pip install -e ".[dev]"
python run.py
```

Open **http://127.0.0.1:8000/**:
- **Audit Studio UI (4 Tabs)**: `http://127.0.0.1:8000/`
- **Swagger OpenAPI Docs**: `http://127.0.0.1:8000/api/docs`
- **MCP JSON-RPC 2.0 Endpoint**: `http://127.0.0.1:8000/mcp`

Optional flags:
```powershell
python run.py --open                                                         # Launch and open browser
python run.py --llm ollama --ollama-model qwen3:8b-q4_K_M --embed ollama    # Full local GPU stack (qwen3:8b + 768d nomic-embed-text)
python run.py --port 8080                                                    # Custom loopback port
```

---

## Clean Codebase Map (11 Core Modules)

| File | Role |
|---|---|
| `src/config.py` | Environment config (`fake` / `ollama` / `openai_compatible`, SQLite, optional Redis/Langfuse) |
| `src/db.py` | Single-file SQLite WAL database + FTS5 BM25 virtual table + traces, eval runs, audit decisions |
| `src/rag.py` | PDF/MD parser, section chunker with overlap, embeddings, 4-mode retrieval + Cross-Feature Reranker |
| `src/context.py` | Token budgeting, multi-turn rolling summary compaction, prompt versioning, injection shield |
| `src/llm.py` | Unified LLM adapter with exponential retry/fallback, cost meter & SSE token streaming |
| `src/mcp_server.py` | Standard JSON-RPC 2.0 MCP server (`tools/list`, `tools/call`) with RBAC & HITL gates |
| `src/agent_graph.py` | Real LangGraph `StateGraph` + `SqliteSaver` + `interrupt()` / `Command(resume=...)` + Critic loop |
| `src/observability.py` | Langfuse-compatible Trace/Span waterfall recorder + optional background Langfuse exporter |
| `src/eval_harness.py` | 25-case Golden Evaluation benchmark + 4-mode Retrieval Ablation + Bad Case root-cause analyzer |
| `src/api.py` | FastAPI SSE streaming, multipart PDF/MD upload, MCP endpoint, rate limiter & strict-CSP UI host |
| `web/{index.html,styles.css,app.js}` | Zero-build, strict-CSP 4-tab Audit Studio UI |

---

## Benchmark Reports, Tests & VPS Deployment

- **v1.2 Live Local GPU Benchmark & Upgrade Report**: [docs/V1_2_UPGRADE_REPORT.md](docs/V1_2_UPGRADE_REPORT.md)
- **v1.1 Immutable Audit & Live 8B Baseline Report**: [docs/V1_1_BENCHMARK_AND_AUDIT_REPORT.md](docs/V1_1_BENCHMARK_AND_AUDIT_REPORT.md)
- **Static Portfolio Showcase Page**: [docs/website-showcase/alphashield-grc.html](docs/website-showcase/alphashield-grc.html)
- **Open-Core Note**: This public repository contains the open-source orchestration engine, governance controls, and synthetic FinTech demo corpus (zero copyrighted ISO standard text). Private audit checklists, holdout evaluation suites, and enterprise connectors are maintained outside this repository.
- **Automated Tests & Linter**:
  ```bash
  pytest -v tests/
  ruff check src/ tests/ run.py
  ```
- **Single-Container VPS Deployment**:
  ```bash
  docker compose up --build -d                   # Single 512M container (SQLite + LangGraph + UI)
  docker compose --profile redis up --build -d   # With optional Redis rate limiter
  ```

---

## License & Compliance Disclaimer

- **License**: Released under the [MIT License](LICENSE) — Copyright (c) 2026 Victor Shih.
- **Compliance & Legal Disclaimer**: AlphaShield GRC is an open-source engineering demonstration and auditor decision-support tool provided *"AS IS"*, without warranty of any kind. Outputs generated by AI models or retrieval pipelines do **not** constitute formal legal, tax, financial, or accredited ISO/IEC 27001 certification advice. Qualified human auditors and legal counsel remain solely responsible for verifying primary evidence and signing off on all compliance determinations.
- **Third-Party Standards Notice**: This repository contains only synthetic FinTech demonstration data and does **not** redistribute copyrighted ISO/IEC standards or proprietary third-party regulatory texts. Users who upload licensed standards locally are responsible for adhering to their respective publisher licensing terms.
