# AlphaShield GRC — AI Audit Studio (v2.0 · Auditor Cockpit · LangGraph · Vision RAG · PostgreSQL pgvector)

A KISS, single-port, local-first **ISO 27001, NZISM/NZ NCSC, NIST & NZ Tax Compliance AI Audit Platform** built by **Victor Shih**, offering both a jargon-free **Auditor Mode** and a full-telemetry **Engineering Mode**:

- **Auditor Mode & Preliminary Red / Amber / Green Evidence Screening (v2.0)**: Dedicated **Evidence Screening** workspace that evaluates all uploaded evidence top-down against **Organization Context & ISMS Scope (ISO Clause 4–5: Vision, Scope, Risk Appetite, Key Assets)**, applicable standards/policies, and deterministic objective facts — surfacing plain-English reasons, concrete observations, and actionable remediation advice. Switching to Screening or Audit Q&A automatically pre-warms `qwen3:8b` and screens pending evidence in the background; uploading/updating any standard automatically bumps `standards_version` and re-screens all evidence. Includes inline **Auditor Sign-Off** (Approve / Override / Reject via Fail-Closed MCP), multi-facet filtering, 1-click **Deep-Verify in Audit Q&A**, and filtered CSV exports for both Screening and the Audit Ledger.

- **Dual-Backend Persistence: SQLite WAL (Zero-Setup) + PostgreSQL 17 `pgvector` (v1.4)**: Defaults to single-file SQLite for 30-second local demos; set `DATABASE_URL` (or `docker compose --profile postgres up -d postgres`) to switch cleanly to **PostgreSQL 17 + `pgvector` HNSW cosine indexing (64d & 768d) + native `tsvector` GIN full-text search + LangGraph `PostgresSaver` + database-level WORM immutability trigger** blocking `UPDATE`/`DELETE` on `audit_decisions`. Includes a one-command SQLite → PostgreSQL migrator (`python -m src.migrate_sqlite_to_pg`).
- **2-Path Multi-Format Evidence Engine & Local Vision OCR (v1.3)**: Supports 12 evidence formats — **Path A (`Native Fast`, 0 GPU)** parses `.docx`, `.xlsx`, `.pptx` (`MarkItDown`), `.csv` (atomic Markdown tables), `.json`, `.log`, `.md`, `.txt`, and text-selectable `.pdf`; **Path B (`Local VLM`)** routes screenshots (`.png/.jpg/.webp`) and scanned PDF pages (`pypdfium2`, `< 80` chars/page) through a debounced micro-batch worker using local **Ollama `qwen3.5:4b`** (100% 31/31 fact recall, `[ILLEGIBLE]` marking on blurred regions, 0 hallucinations). Includes **Manual / Auto / Merge Control Tagging**, **Original Raw Source Viewer**, **SHA-256 deduplication**, and **single-document rollback**.
- **8 GB VRAM GPU Orchestrator**: Single-slot GPU mutex with explicit `keep_alive: 0` model eviction between Chat (`qwen3:8b-q4_K_M`, `10m`) and Vision (`qwen3.5:4b`, `90s`), pinned `nomic-embed-text` (`30m`), non-blocking Tab 1 chat pre-warm, and a live header GPU status indicator.
- **Hybrid RAG, NLP Dynamic Chunking & 768d Local Embeddings**: Abbreviation-safe sentence splitting, atomic Markdown table protection, complete-sentence overlap, optional semantic cosine-drop breakpoints (`fixed` | `sentence` | `semantic`), Organization & Control Tag metadata filtering, SQLite FTS5 **BM25** + switchable **64-dim Hash / 768-dim Ollama `nomic-embed-text`** + **RRF** + **Explainable 5-Feature Reranker** with `VLM OCR` provenance badges.
- **Stateful LangGraph Orchestration & Auditor Override**: Explicit `StateGraph` (`Planner → Retriever (MCP) → Assessor → Critic/Verifier ⟲ → Human Approval Gate → Finalize`) with `max_steps` anti-loop guard, Critic hallucination self-correction, **`langgraph.types.interrupt()`**, **`SqliteSaver`** durable checkpointing, **Auditor Final Posture Override**, **Evidence Action tags** (Supplement / Replace / CAPA), and one-click **CSV Compliance Checklist export**.
- **Fail-Closed MCP (JSON-RPC 2.0) + Replay-Protected Audit Ledger**: Autonomous agent calls are restricted to read-only tools (`search_evidence`, `get_control_policy`); high-risk ledger writes (`record_audit_decision`) fail closed on RBAC (`-32003`), missing human sign-off (`-32004`), state drift (`HTTP 409`), and checkpoint replay (`-32005 CHECKPOINT_ALREADY_FINALIZED`). Every sign-off pins `reviewer`, frozen `checkpoint_id`, and canonical `payload_sha256`.
- **Decoder-Level Structured Outputs & 25-Case Golden Evaluation**: Pydantic JSON Schema constrained decoding (Ollama `format` / OpenAI `response_format`), `<UNTRUSTED_EVIDENCE_DATA>` prompt-injection isolation, 4-mode Retrieval Ablation, Critic pass-1 catch vs. `max_steps` halt telemetry, and live RTX 5060 benchmarks at `$0` cloud API cost.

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
- **Local Vision OCR Head-to-Head (RTX 5060 8 GB · Okta MFA Console Screenshot + Scanned Backup/IRD PDF Page · 31 Facts + Blurred Fields)**:
  - **`qwen3.5:4b` (Selected Default · 3.1 GB VRAM)**: **31/31 (100.0%) Fact Recall**, **2/2 `[ILLEGIBLE]`**, **0 Hallucinations**, **25.4 s** total (27% faster, 48% smaller VRAM).
  - `qwen2.5vl:7b` (6.0 GB VRAM): 30/31 (96.8%) Fact Recall, 2/2 `[ILLEGIBLE]`, 0 Hallucinations, 34.8 s total.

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
python run.py --open                                                                                 # Launch and open browser
python run.py --llm ollama --ollama-model qwen3:8b-q4_K_M --embed ollama --vision-model qwen3.5:4b   # Full 8 GB local GPU stack
python run.py --port 8080                                                                            # Custom loopback port
```

---

## Clean Codebase Map (13 Core Modules)

| File | Role |
|---|---|
| `src/config.py` | Environment config (`fake` / `ollama` / `openai_compatible`, GPU VRAM keep-alives, SQLite, optional Redis/Langfuse) |
| `src/db.py` | Single-file SQLite WAL database + FTS5 BM25 + dual-backend `create_database()` factory |
| `src/db_postgres.py` | PostgreSQL 17 + `pgvector` HNSW cosine search + `tsvector` GIN + `audit_decisions` WORM immutability trigger |
| `src/migrate_sqlite_to_pg.py` | Idempotent one-command CLI migrator from local SQLite DB to PostgreSQL + `pgvector` |
| `src/gpu_manager.py` | 8 GB VRAM single-slot GPU orchestrator (`keep_alive: 0` explicit eviction, Vision/Chat switching, background pre-warm) |
| `src/ingestion.py` | 2-path multi-format evidence engine (`MarkItDown` + `pypdfium2` + Ollama Vision micro-batch worker + Manual/Auto control tagging) |
| `src/screening.py` | Top-down ISO Clause 4–5 Org Context + Objective Fact + Standards Red/Amber/Green screening worker & standards-change trigger |
| `src/rag.py` | Section chunker (auto AI NLP semantic on 768d / sentence offline, atomic tables), embeddings, 4-mode retrieval + Cross-Feature Reranker |
| `src/context.py` | Token budgeting, multi-turn rolling summary compaction, prompt versioning, injection shield |
| `src/llm.py` | Unified LLM adapter with JSON Schema constrained decoding, exponential retry/fallback, cost meter & SSE streaming |
| `src/mcp_server.py` | Standard JSON-RPC 2.0 MCP server (`tools/list`, `tools/call`) with RBAC, HITL & replay-protection gates |
| `src/agent_graph.py` | Real LangGraph `StateGraph` + `SqliteSaver` + `interrupt()` / `Command(resume=...)` + Critic loop + Auditor override |
| `src/observability.py` | Langfuse-compatible Trace/Span waterfall recorder + optional background Langfuse exporter |
| `src/eval_harness.py` | 25-case Golden Evaluation benchmark + 4-mode Retrieval Ablation + Bad Case root-cause analyzer |
| `src/api.py` | FastAPI SSE streaming, multi-file upload, raw source viewer, single-doc rollback, GPU status, MCP & strict-CSP UI host |
| `web/{index.html,styles.css,app.js}` | Zero-build, strict-CSP 4-tab Audit Studio UI with GPU status pill & Original Source Viewer |

---

## User Manual, Benchmark Reports, Tests & VPS Deployment

- **User & Operations Manual (v1.3)**: [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- **v1.2 Live Local GPU Benchmark & Upgrade Report**: [docs/V1_2_UPGRADE_REPORT.md](docs/V1_2_UPGRADE_REPORT.md)
- **v1.1 Immutable Audit & Live 8B Baseline Report**: [docs/V1_1_BENCHMARK_AND_AUDIT_REPORT.md](docs/V1_1_BENCHMARK_AND_AUDIT_REPORT.md)
- **Static Portfolio Showcase Page**: [docs/website-showcase/alphashield-grc.html](docs/website-showcase/alphashield-grc.html)
- **Open-Core Note**: This public repository contains the open-source orchestration engine, governance controls, and synthetic FinTech demo corpus (zero copyrighted ISO standard text). Private audit checklists, holdout evaluation suites, and enterprise connectors are maintained outside this repository.
- **Automated Tests & Linter**:
  ```bash
  pytest -v tests/
  ruff check src/ tests/ run.py
  ```
- **Single-Container & PostgreSQL 17 (`pgvector`) Docker Deployment**:
  ```bash
  docker compose up --build -d                               # Single 512M container (SQLite + LangGraph + UI)
  docker compose --profile postgres up -d postgres           # Start local PostgreSQL 17 + pgvector container
  python -m src.migrate_sqlite_to_pg --pg-url postgresql://alphashield:alphashield_dev@127.0.0.1:5432/alphashield_grc
  python run.py --db-url postgresql://alphashield:alphashield_dev@127.0.0.1:5432/alphashield_grc --llm ollama --embed ollama
  docker compose --profile redis up --build -d               # With optional Redis rate limiter
  ```

---

## License & Compliance Disclaimer

- **License**: Released under the [MIT License](LICENSE) — Copyright (c) 2026 Victor Shih.
- **Compliance & Legal Disclaimer**: AlphaShield GRC is an open-source engineering demonstration and auditor decision-support tool provided *"AS IS"*, without warranty of any kind. Outputs generated by AI models or retrieval pipelines do **not** constitute formal legal, tax, financial, or accredited ISO/IEC 27001 certification advice. Qualified human auditors and legal counsel remain solely responsible for verifying primary evidence and signing off on all compliance determinations.
- **Third-Party Standards Notice**: This repository contains only synthetic FinTech demonstration data and does **not** redistribute copyrighted ISO/IEC standards or proprietary third-party regulatory texts. Users who upload licensed standards locally are responsible for adhering to their respective publisher licensing terms.
