# AlphaShield GRC — User & Operations Manual (v2.0)

A practical guide to launching, operating, and auditing with **AlphaShield GRC** — featuring dual **Auditor Mode / Engineering Mode**, top-down **Preliminary Red / Amber / Green Evidence Screening**, **Multi-Format Local Vision RAG**, **Fail-Closed MCP**, and **SQLite / PostgreSQL 17 (`pgvector`)** persistence.

---

## 1. Quickstart & Launch Modes

### Mode A — Zero-Dependency Offline Mode (Fastest / CI Demo)
Uses the deterministic `fake-grc-v1` reasoning engine and `hash-embed-64-v1` vectors (zero external APIs, zero GPU required):

```powershell
# Windows PowerShell (from repo root)
.\start.ps1
# or directly:
.venv-test\Scripts\python.exe run.py
```

### Mode B — Full Local GPU Mode (Recommended · 8 GB VRAM · $0 API Cost)
Runs 100% locally on an 8 GB GPU (benchmarked on NVIDIA RTX 5060) via [Ollama](https://ollama.com):

1. Pull the three local models once:
   ```powershell
   ollama pull qwen3:8b-q4_K_M      # ~4.9 GB · Audit Reasoning & JSON Schema
   ollama pull qwen3.5:4b           # ~3.1 GB · Vision OCR (Screenshots & Scanned PDFs)
   ollama pull nomic-embed-text     # ~0.3 GB · 768-dim Local Semantic Embeddings
   ```
2. Launch AlphaShield GRC:
   ```powershell
   .venv-test\Scripts\python.exe run.py --llm ollama --ollama-model qwen3:8b-q4_K_M --embed ollama --vision-model qwen3.5:4b
   ```
3. Open **http://127.0.0.1:8000/** (Swagger OpenAPI: `/api/docs`, MCP endpoint: `/mcp`).

> **Tip**: You can switch Vision models anytime via `--vision-model qwen2.5vl:7b` or `OLLAMA_VISION_MODEL` without modifying code.

### Mode C — Production Dual-Backend Mode: Docker PostgreSQL 17 + `pgvector` (v1.4)
Upgrade from single-file SQLite to **PostgreSQL 17 + `pgvector` (HNSW cosine index) + native `tsvector` (GIN) + LangGraph `PostgresSaver` + database-level WORM trigger** on `audit_decisions`:

1. Install optional PostgreSQL extras once (already included if using Docker):
   ```powershell
   .venv-test\Scripts\pip.exe install -e ".[postgres]"
   ```
2. Start PostgreSQL 17 (`pgvector/pgvector:pg17`) locally via Docker Compose:
   ```powershell
   docker compose --profile postgres up -d postgres
   ```
3. *(Optional)* Migrate your existing SQLite documents, chunks, audit ledger, and traces into PostgreSQL:
   ```powershell
   .venv-test\Scripts\python.exe -m src.migrate_sqlite_to_pg --sqlite data/alphashield_mvp.db --pg-url postgresql://alphashield:alphashield_dev@127.0.0.1:5432/alphashield_grc
   ```
4. Launch AlphaShield GRC connected to PostgreSQL + Local Ollama GPU:
   ```powershell
   .venv-test\Scripts\python.exe run.py --db-url postgresql://alphashield:alphashield_dev@127.0.0.1:5432/alphashield_grc --llm ollama --ollama-model qwen3:8b-q4_K_M --embed ollama --vision-model qwen3.5:4b
   ```
   Verify the sidebar badge switches to **`PostgreSQL + pgvector + MCP`** and `/health` reports `"db_backend": "postgresql"`, `"vector_engine": "pgvector-hnsw"`, `"ledger_immutability": "pg-trigger"`, `"langgraph_checkpointer": "PostgresSaver"`.

---

## 2. How the 8 GB VRAM Orchestrator Works

On an 8 GB GPU, keeping `qwen3:8b-q4_K_M` (~5.2 GB) and a Vision model (~3.1 GB) resident simultaneously risks spilling layers into system RAM. AlphaShield GRC coordinates GPU memory automatically (`src/gpu_manager.py`):

| Model Role | Default Model | Residency (`keep_alive`) | Switching Behavior |
| :--- | :--- | :---: | :--- |
| **Embeddings** | `nomic-embed-text` (~0.3 GB) | `30m` | Always pinned for instant indexing and search |
| **Audit Reasoning** | `qwen3:8b-q4_K_M` (~4.9 GB) | `10m` | Default active model; auto pre-warms in background when switching back to Tab 1 |
| **Vision OCR** | `qwen3.5:4b` (~3.1 GB) | `90s` | Loaded only for screenshots / scanned PDFs via 1.5s micro-batching; explicitly evicts chat (`keep_alive: 0`) first |

Watch the live **GPU Status Pill** in the top-right header (`GPU: qwen3:8b-q4_K_M Ready` · `GPU: Vision Parsing 2/5` · `GPU: Switching Model…`).

---

## 3. Dual View Modes & Tab-by-Tab Operations Guide

Use the **Auditor / Engineering** switcher at the top of the left sidebar:
- **Auditor Mode (Default)**: Clean, jargon-free workbench showing 4 tabs (**Evidence Screening**, **Audit Q&A**, **Evidence Vault**, **Audit Ledger**), hiding internal chunking, 4-mode retrieval matrices, LangGraph DAG graphs, and JSON-RPC panels.
- **Engineering Mode**: Unlocks all 5 tabs and full technical internals (**Evidence Screening**, **Agent Studio + DAG**, **RAG & Rerank Lab**, **25-Case Golden Eval**, **Traces & Live MCP Playground**).

### Tab 0 — Evidence Screening (Preliminary Red / Amber / Green Triage · v2.0)
Your starting point for auditing an entire evidence package top-down before deep-dive Q&A:

1. **Set Organization Context & ISMS Scope (ISO Clause 4–5)**:
   - Expand **Organization Context & ISMS Scope** to define or edit the audited entity's **Vision**, **ISMS Scope**, **Industry**, **Jurisdiction**, **Risk Appetite**, and **Key Assets**. Screening evaluates evidence against this top-down context — not just isolated clause text.
2. **Automatic Pre-Warm, Auto-Screening & Standards-Change Re-Scan**:
   - Switching to **Evidence Screening** or **Audit Q&A** triggers `POST /api/screening/auto-sync`, which pre-warms `qwen3:8b` (when Vision OCR is idle) and automatically screens all newly uploaded or stale evidence in the background.
   - Whenever you upload, update, or delete a **Standard / Policy** document (`policy`, `tax_standard`, `procedure`, or `Public Standard`), AlphaShield increments `Standards Rev #N` and marks **all evidence for automatic re-screening**.
3. **Review Traffic-Light Cards & Filter/Export**:
   - Click any KPI card (**Readiness %**, **Red**, **Amber**, **Green**, **Pending**, **Signed Off**) or use the multi-dimensional filter bar (`Traffic Light`, `Organization`, `Control Tag`, `Auditor Review`, `Search`).
   - Every card shows **Why (Assessment & Reason)**, **Objective Facts Observed**, and **Recommended Next Step (Evidence Guidance)**.
   - Click **View Original** to inspect the raw source file, **Deep-Verify in Audit Q&A** to jump into Tab 1 with a pre-filled verification question, or open **Auditor Decision** right inside the card to **Approve / Override / Reject** (enforcing Fail-Closed MCP RBAC onto the Immutable Audit Ledger).
   - Click **Export Report (CSV)** to download the filtered screening report (`alphashield_evidence_screening.csv`).

### Tab 1 — Audit Q&A / Agent Studio (Deep-Dive Verification & HITL Sign-Off)
Use Tab 1 to run compliance assessments against your Knowledge Vault and record tamper-evident auditor sign-offs.

1. **Scope Your Audit (Optional)**:
   - Use **Org** dropdown (e.g., `KiwiPay`, `Aotearoa FinPay`) — selecting an organization automatically includes shared **`Public Standard`** documents (NIST, NZISM, NZ NCSC, ISO clauses).
   - Use **Control** dropdown (e.g., `A.5.15`, `A.8.13`, `NZ-TAX-01`) to narrow retrieval to tagged evidence.
2. **Enter Your Audit Query** (or click a Demo Scenario chip) and ensure **Require Human Approval Gate** is checked for formal decisions.
3. **Watch the 6-Node LangGraph DAG**:
   `Planner → Retriever (MCP) → Assessor (LLM) → Critic/Verifier ⟲ → Human Gate → Finalize`
   - If prompt injection is embedded in retrieved evidence, the red **Prompt Injection Shield** activates and forces `review_required`.
4. **Review & Sign Off at the Approval Gate** (`SqliteSaver: PAUSED`):
   - Inspect the **Proposed Posture**, **Frozen Checkpoint ID**, **Payload SHA-256**, and **Grounded Citations**.
   - **Disagree with the AI?** Use **Final Posture (Auditor Override)** to set your own determination (e.g., override `insufficient_evidence` → `green`). Both AI proposal and final human posture are preserved on the ledger.
   - **Track Follow-Ups**: Pick an **Evidence Action** (`Compliant`, `Supplement Evidence`, `Replace Stale Evidence`, `Remediate Conflict (CAPA)`, or `Further Review`).
   - Enter **Reviewer Identity** & **Justification**, then click **Approve & Resume** (or **Reject & Resume**).
5. **Manage Persistent Threads**:
   - Interrupted threads survive server restarts. Click **Clear Pending** to dismiss abandoned `awaiting_approval` threads.

---

### Tab 2 — RAG & Rerank Lab (Multi-Format Evidence Vault & Comparator)

#### A. Uploading Multi-Format Evidence
Drag & drop **one or multiple files** into **Ingest Multi-Format Evidence**:

- **Path A (`Native Fast` — 0 GPU, instant)**: `.docx`, `.xlsx`, `.pptx` (via `MarkItDown`), `.csv` (auto-split into atomic Markdown tables), `.json`, `.log`, `.md`, `.txt`, and text-selectable `.pdf`.
- **Path B (`Local VLM` — queued micro-batch)**: `.png`, `.jpg`, `.jpeg`, `.webp`, and scanned image-only `.pdf` pages (`< 80` native chars/page rendered via `pypdfium2` and transcribed by `qwen3.5:4b`). Unreadable/blurred regions are marked `[ILLEGIBLE]` instead of guessed.
- **Duplicate Protection**: Identical files (matching SHA-256) are detected and skipped automatically.

#### B. Tagging Which Control Each Evidence Belongs To (Manual or Auto)
Before clicking **Ingest & Index**:
- Set **Organization** (e.g., `KiwiPay` or `Public Standard`).
- Choose **Control Tagging Mode**:
  - `Auto-detect if blank (Recommended)` — leave **Control Tags** empty to let AlphaShield classify controls automatically (`A.5.15`, `A.8.5`, `A.8.13`, `A.8.15`, `A.5.23`, `A.5.30`, `NZ-TAX-01`, `NZ-GST-02`, `NIST-AI-RMF`, `NZ-NCSC`, `ISO-27001`), or click **Quick Control Chips** to tag manually.
  - `Manual tags only` — apply only the tags you select/type (`tag_source: Manual`).
  - `Auto-detect only` — always classify from document text & filename (`tag_source: Auto`).
  - `Merge Manual + Auto-detect` — combine your manual tags with auto-detected controls (`tag_source: Manual+Auto`).

#### C. Inspecting Chunks, Viewing Original Files, Editing Tags & Rollback
Click any document in **Knowledge Vault Documents** (each card shows its upload timestamp, chunk count, extraction method `Native`/`VLM OCR`, and tag source `Auto`/`Manual`):
- **View Original**: Opens the **Original Source Viewer** modal to verify raw uploaded images inline, open native PDFs in a new tab, download original Office files (`.xlsx`/`.docx`), or view raw text/CSV/JSON/Log bytes. For built-in seeded or pre-v1.3 uploads without archived binaries, it gracefully displays reconstructed chunks with a clear notice.
- **Edit Tags / Organization Inline**: Adjust tags right inside the Chunk Inspector header and click **Save Tags** (updates `tag_source` to `Manual`).
- **Retry Vision**: If Ollama was offline during an image upload (`Pending VLM`), start Ollama and click **Retry Vision** — the raw file is preserved on disk.
- **Delete Doc**: Cleanly rolls back an uploaded document (removes DB row, chunks, FTS5 index entries, and archived raw file) while keeping Tab 4's immutable Audit Ledger untouched. Built-in `FIN-*` demo documents are protected by default.

#### D. 4-Mode Retrieval Comparator & Re-Indexing
- Compare `BM25`, `Dense`, `Hybrid RRF`, and `Hybrid + Rerank` side-by-side with **Rank Lift** badges and `VLM OCR` provenance indicators.
- Switch between `Hash 64d (Offline)` and `Ollama nomic-embed-text (768d)` using **Re-index**.

---

### Tab 3 — Golden Eval & Bad Cases (25-Case Benchmark)
- Select any local Ollama LLM (or `fake-grc-v1`) and embedding engine, then click **Run 25-Case Golden Evaluation**.
- Inspect:
  - **6 Core KPIs**: Task Success, Citation Grounding, Prompt Injection Defense, Hybrid+Rerank Recall@3, P95 Latency, Avg Tokens/Cost.
  - **Critic & Schema Telemetry**: JSON Schema validity rate, Fault-Injection Probe status (`VERIFIED`), Pass-1 Clean rate, Critic retries, and `max_steps` halts.
  - **4-Mode Retrieval Ablation**: Quantifies exact MRR@5 / Recall@3 lift across retrieval strategies.
  - **Bad Case Diagnosis**: Filterable 25-case table with automated root-cause diagnostics.

---

### Tab 4 — Traces & MCP Lab (Observability · Audit Ledger · RBAC Sandbox)
1. **Trace & Cost Waterfall**: Click any recent trace (with local timestamp) to inspect per-node span latency (`planner_router`, `retriever_agent`, `assessor_agent`, `critic_verifier`, `human_approval_gate`), token counts, prompt version, and active compute duration across pause/resume.
2. **Immutable Audit Decisions Ledger**:
   - Every Tab 1 sign-off records `AI → Final Posture` (highlighting `OVERRIDE`), `Evidence Action`, `Reviewer`, pinned `checkpoint_id`, and `payload_sha256`.
   - Click **Export Checklist (CSV)** to download `alphashield_compliance_checklist.csv` (UTF-8 BOM, Excel-ready) for remediation tracking.
3. **Live MCP (JSON-RPC 2.0) Playground**:
   - Click **List MCP Tools (`tools/list`)** to inspect tool schemas, risk levels, and allowed roles.
   - Run the 5 **Governance Quick Tests** to verify fail-closed security live:
     - `RBAC Block (read_only)` → returns `-32003 PERMISSION_DENIED`
     - `HITL Gate (approved=false)` → returns `-32004 HUMAN_APPROVAL_REQUIRED`
     - `Approved Write (auditor)` → succeeds (`200 OK`) and appends to the ledger.

---

## 4. Recommended Real-World Audit Workflow

1. **Load Standards Once**: Upload public/licensed framework PDFs (e.g., NIST CSF 2.0, NIST AI RMF, NZ NCSC, ISO 27001) with `Organization = Public Standard`.
2. **Upload Target Client Evidence**: Drag & drop screenshots (Okta/IAM), scanned PDFs (physical badge logs, backup drills), Excel registers, Word vendor reports, CSV reconciliations, and SIEM JSON/logs with `Organization = <Client Name>` and `Auto-detect if blank`.
3. **Verify VLM Transcriptions**: Click **View Original** on `VLM OCR` items to cross-check AI-extracted Markdown against the source image and confirm/adjust Control Tags.
4. **Run Scoped Audits in Tab 1**: Filter `Org = <Client Name>`, audit each control, review grounded citations, override posture if needed, assign Evidence Actions (`Supplement` / `Replace Stale` / `CAPA`), and sign off.
5. **Deliver Compliance Checklist**: Go to **Tab 4** → **Export Checklist (CSV)** to produce your signed, traceable evidence remediation tracker.

---

## 5. Configuration Reference (`.env` / Environment Variables)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `fake` | `fake` \| `ollama` \| `openai_compatible` |
| `OLLAMA_MODEL` | `qwen3:8b-q4_K_M` | Primary audit reasoning model |
| `OLLAMA_VISION_MODEL` | `qwen3.5:4b` | Vision OCR model for images & scanned PDFs |
| `EMBEDDING_PROVIDER` | `hash` | `hash` (64d offline) \| `ollama` (768d semantic) |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Local embedding model |
| `OLLAMA_EMBED_KEEP_ALIVE` | `30m` | Embedding VRAM residency |
| `OLLAMA_CHAT_KEEP_ALIVE` | `10m` | Chat LLM VRAM residency |
| `OLLAMA_VISION_KEEP_ALIVE` | `90s` | Vision LLM VRAM residency after batch completes |
| `INGEST_BATCH_DEBOUNCE_SEC` | `1.5` | Micro-batch collection window for multi-image drops |
| `PDF_VLM_MIN_CHARS_PER_PAGE` | `80` | PDF pages below this threshold route to Vision OCR |
| `CHUNK_STRATEGY` | `sentence` | `fixed` \| `sentence` \| `semantic` |
| `SQLITE_PATH` | `data/alphashield_mvp.db` | Local SQLite database path |
| `UPLOADS_DIR` | `data/uploads` | Local archive directory for original uploaded artifacts |

---

## 6. Troubleshooting

- **Port 8000 already in use (`WinError 10048`)**: Stop any previous `run.py` terminal with `Ctrl+C`, or launch on another port via `python run.py --port 8080`.
- **UI buttons return 404 after code updates**: Restart `run.py` so Uvicorn loads updated backend routes, then hard-refresh the browser (`Ctrl+F5`).
- **Image stuck in `Pending VLM`**: Confirm Ollama is running (`http://127.0.0.1:11434`) and `qwen3.5:4b` is pulled (`ollama list`), then click **Retry Vision** inside the document's Chunk Inspector.
- **Keep private standards out of Git**: Store private standards/evidence under `standards_library/` and runtime data under `data/` — both are gitignored by default.
