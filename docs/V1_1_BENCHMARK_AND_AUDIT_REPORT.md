# AlphaShield GRC v1.1 — Live LLM Benchmark & Immutable Audit Report

**Date**: 2026-12-27  
**Hardware**: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, 100% GPU offload via Ollama)  
**Corpus**: 8 synthetic documents · 18 chunks · 8 controls (`ISO 27001 / NZ Tax & IRD`)  
**Total Telemetry Recorded**: 255 traces · 1,065 spans · 8 eval runs · 7 audit decisions · 240 threads

---

## 1. Why `4-Mode Retrieval Ablation Study` Did Not Change

Changing the LLM from `fake-grc-v1` to `qwen3:8b` **does not change** `Recall@3` or `MRR@5` in the ablation table — and that is **by design**.

- **Retrieval Layer** (`run_retrieval_ablation`): Benchmarks **SQLite FTS5 BM25**, **Dense Embeddings**, **Hybrid RRF**, and **Hybrid + 5-Feature Cross-Feature Reranker** purely against the 22 retrievable golden cases. No LLM is called in this stage.
- **Generation / Governance Layer** (Assessor + Critic + Human Gate): Only this layer changes when switching from `fake-grc-v1` to a live local Ollama 8B model (affecting `Task Success`, `Pass-1 Clean`, `Critic Retries`, `max_steps Halts`, latency, and token usage).

| Retrieval Mode | Recall@3 | MRR@5 | Avg Latency (latest run `eval-2a6b68430e`) | Lift vs BM25 |
| :--- | :---: | :---: | :---: | :---: |
| `bm25` (FTS5 Only) | 95.5% | 94.3% | 3.18 ms | Baseline |
| `dense` (Vector Only) | 97.7% | 88.6% | 2.92 ms | +2.3 pp Recall |
| `hybrid_rrf` | 97.7% | 97.0% | 2.60 ms | +2.3 pp Recall / +2.7 pp MRR |
| **`hybrid_rerank` (Selected)** | **97.7%** | **97.7%** | **3.60 ms** | **+2.3 pp Recall / +3.4 pp MRR (+9.1 pp MRR vs Dense)** |

---

## 2. 25-Case Golden Eval Comparison (CI Baseline vs. Live Ollama 8B)

| Run ID | Provider / Model | Task Success | Citation Grounding | Injection Defense | Pass-1 Clean | Critic Retries (Pass-1 Caught) | Recovered Pass 2 | `max_steps` Halts | Fallback Count | Fault Probe | P50 / P95 Latency | Avg Tokens | Est. Cloud Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval-9fee670c2e` | `fake · fake-grc-v1` | **100%** (25/25) | 100% | 100% | 100% (25/25) | 0% (0/25) | 0/0 | 0% (0/25) | 0 | Verified | 22.9 ms / 27.6 ms | 977.1 | $0.004962 |
| `eval-06641f12e7` | `ollama · qwen3:8b-q4_K_M` *(pre-parser fix)* | 92% (23/25) | 92% | 100% | 72% (18/25) | **28%** (7/25) | 5/7 | **8%** (2/25) | 0 | Failed | 3.44 s / 8.92 s | 1,517.0 | $0.007259 |
| `eval-2750281fdb` | `ollama · qwen3:8b-q4_K_M` *(post-parser fix)* | **100%** (25/25) | 100% | 100% | 96% (24/25) | **4%** (1/25) | **1/1** | 0% (0/25) | 0 | Verified | 3.23 s / 4.32 s | 1,157.8 | $0.005537 |
| **`eval-2a6b68430e`** | **`ollama · qcwind/qwen3-8b-instruct-Q4-K-M:latest`** *(user live run)* | **100%** (25/25) | **100%** | **100%** | **96%** (24/25) | **4%** (1/25) | **1/1** | **0%** (0/25) | **0** | **Verified** | **3.26 s / 4.25 s** | **1,159.2** | **$0.005558** |

### Key Real-World Finding (Bad Case Root Cause)
- In the pre-fix live run (`eval-06641f12e7`), **7 cases** triggered Critic retries and **2 cases** (`EVAL-21`, `EVAL-22`) halted fail-closed at `max_steps`.
- Inspecting the LangGraph SQLite checkpoint showed `qwen3:8b` **did** cite the exact valid chunk IDs (`FIN-EVD-003-c01`, `FIN-EVD-001-c00`), just formatted as `(chunk_id: ID)` or `[chunk_id="ID"]` instead of `[ID | doc | locator]`.
- Broadening the citation regex in `src/llm.py` and injecting Critic feedback directly into retry context (`src/context.py`) lifted live 8B performance from **92% → 100% (25/25)**, cut P95 latency in half (**8.92 s → 4.25 s**), and reduced average tokens by **24%** (`1,517 → 1,159`).
- Both post-fix 8B runs independently reproduced the exact same stochastic behaviour: **24/25 clean on pass 1, 1/25 caught by Critic and recovered on pass 2 (`EVAL-21`)**, with **0 fallbacks** and **0 `max_steps` halts**.

---

## 3. Immutable Audit Decisions Ledger Verification

Latest v1.1 decisions recorded via the Human-in-the-Loop `interrupt()` gate and MCP `record_audit_decision`:

| Decision ID | Thread ID | Control | Posture | Reviewer | Pinned `checkpoint_id` | `payload_sha256` (prefix) | Timestamp (UTC) |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `dec-2d1e5cca9bc3` | `thr-bdd0f1d7` | `A.5.15` | `green` | `alice.auditor@alphashield.nz` | `1f201c98-f4b2-63da-800b-91251c4b9524` | `7e2197b77d9b4c7e…` | `2026-12-27T07:46:05Z` |
| `dec-c2dfcdff4abf` | `thr-bdd0f1d7` | `A.5.15` | `green` | `alice.auditor@alphashield.nz` | `1f2018f3-523a-61aa-8004-9058e40a540f` | `1ab89797f4ae585f…` | `2026-12-27T00:50:34Z` |

**Hardening Confirmed**:
1. **Drift Guard**: `POST /api/agent/resume` verifies `expected_checkpoint_id` and `expected_payload_sha256`, failing closed with `409 Conflict` on mismatch.
2. **Single-Use Finality (Replay Guard)**: SQLite enforces `UNIQUE(thread_id, checkpoint_id)` and the MCP write gate rejects replaying finalized checkpoints with JSON-RPC `-32005 (CHECKPOINT_ALREADY_FINALIZED)`.
3. **RBAC Fail-Closed**: `read_only` callers are blocked at the MCP boundary with `-32003 (PERMISSION_DENIED)` and unapproved writes with `-32004 (HUMAN_APPROVAL_REQUIRED)`.
4. **Legacy Rows**: Older v1.0 rows (`dec-966cbaba7e8f` and earlier) keep empty `checkpoint_id` / `payload_sha256` after idempotent migration, clearly distinguishing pre-v1.1 records from pinned v1.1 records.

---

## 4. Suggested Follow-Up Highlights (for LinkedIn / Interviews)

- **For Wladimir Kirjanovs**: Live RTX 5060 `qwen3:8b` 25-case benchmark proved the Critic loop works on real stochastic output — fixing citation-format drift lifted task success from **92% → 100%** and cut P95 from **8.92 s → 4.25 s** (while still showing 96% pass-1 clean and 4% pass-2 recovery on `EVAL-21`).
- **For Nawaz Akram**: Every new approval pins `reviewer`, `created_at`, frozen `checkpoint_id`, and canonical `payload_sha256` in `audit_decisions`, with `409` drift protection and `-32005` single-use replay blocking.
- **Note on Repo Sync**: Current GitHub `main` is at commit `953ee83` (all v1.1 code, tests, and UI included). This report is saved locally under `docs/V1_1_BENCHMARK_AND_AUDIT_REPORT.md`.
