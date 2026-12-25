# AlphaShield GRC — AI Agent MVP (LangGraph · MCP · Hybrid+Rerank RAG · Eval)

A KISS, single-port, local-first **Compliance & NZ Tax/ISMS Audit Agent** built to demonstrate production LLM application engineering end to end:

- **Hybrid RAG + Rerank**: Real PDF (`pypdf`) & Markdown section chunking → SQLite FTS5 **BM25** + 64-dim **Dense Vector** + **RRF** + **Explainable Cross-Feature Reranker** with live before/after rank-delta telemetry and verifiable citations.
- **Real LangGraph Multi-Agent Orchestration**: `StateGraph` (`Planner → Retriever (MCP) → Assessor → Critic/Verifier ⟲ → Human Approval Gate → Finalize`) with `max_steps` anti-loop guard, Critic hallucination self-correction, **`langgraph.types.interrupt()`**, and **`SqliteSaver`** durable checkpointing across restarts.
- **Standard MCP (JSON-RPC 2.0) + RBAC**: `tools/list` and `tools/call` exposing read-only tools (`search_evidence`, `get_control_policy`) and a high-risk state-mutating tool (`record_audit_decision`) gated by role (`auditor` vs `read_only`) and explicit human approval.
- **Context Engineering**: Token budgeter, multi-turn rolling summary compaction, prompt template versioning (`grc-audit-v1.2`), and `<UNTRUSTED_EVIDENCE_DATA>` prompt-injection shielding.
- **Production Engineering & Observability**: SSE Streaming (`POST /api/agent/stream`), `asyncio.Semaphore` concurrency control, exponential backoff retry, sliding-window rate limiter (optional Redis), Langfuse-compatible SQLite Trace/Span waterfall (optional Langfuse export), and single-container Docker VPS deployment.
- **25-Case Golden Evaluation & Bad Case Analyzer**: Automated 4-mode Retrieval Ablation (`BM25` vs `Dense` vs `Hybrid RRF` vs `Hybrid+Rerank`) + E2E Task Success, Citation Grounding, Injection Defense, P50/P95 Latency, and Token Cost metrics.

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

- **E2E Agent Quality**: **100% Task Success (25/25)** · **100% Citation Grounding** · **100% Prompt Injection Defense** · **P95 Latency 28–36 ms** · **822 avg tokens/task** (`$0.0044` cloud-equivalent est. for 25 cases).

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
.\start.ps1 --open                                 # Launch and open browser
.\start.ps1 --llm ollama --ollama-model qwen3:8b   # Use local Ollama instead of deterministic Fake LLM
.\start.ps1 --port 8080                            # Custom loopback port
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

## Architecture Playbook, Tests & VPS Deployment

- **Architecture, Principles & Interview Q&A Playbook**: [docs/INTERVIEW_ARCHITECTURE_PLAYBOOK.md](docs/INTERVIEW_ARCHITECTURE_PLAYBOOK.md)
- **Static Portfolio Showcase Page (for Synology NAS / Static Hosting)**: [docs/website-showcase/alphashield-grc.html](docs/website-showcase/alphashield-grc.html)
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
