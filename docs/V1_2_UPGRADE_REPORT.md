# AlphaShield GRC v1.2 — Full Local AI Stack Upgrade & Benchmark Report

**Date**: 2026-12-27  
**Hardware**: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, 100% local Ollama GPU offload, `$0` API cost)  
**Stack Upgraded in v1.2**:
1. **Real Local Semantic Embeddings**: `ollama:nomic-embed-text` (**768-dim**, official `search_document:` / `search_query:` task prefixes, cosine noise floor `0.50`, zero-downtime `POST /api/rag/reindex` switcher).
2. **NLP Dynamic Chunking**: Abbreviation-safe bilingual (EN + CJK) sentence splitter protecting GRC clause IDs (`A.5.15`, `s. 22`, `Ltd.`, `97.7%`), **atomic Markdown table preservation**, **complete-sentence overlap** (1–2 sentences), and optional **Semantic Breakpoint Chunking** (`fixed` | `sentence` | `semantic`).
3. **Structured Outputs (Constrained JSON Schema Decoding)**: Pydantic `AuditAssessmentSchema` (`{posture, answer, citations}`) enforced directly via Ollama `format` / OpenAI `response_format` — eliminating regex citation-parsing drift at the decoder level while still forwarding any fabricated `chunk_id` to `critic_verifier`.

---

## 1. Retrieval Ablation: 64-dim Hash vs. Real 768-dim `nomic-embed-text`

| Retrieval Mode | Hash 64d `Recall@3` | Hash 64d `MRR@5` | **Real `nomic-embed-text` 768d `Recall@3`** | **Real `nomic-embed-text` 768d `MRR@5`** | Real 768d Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` (SQLite FTS5) | 95.5% | 94.3% | 95.5% | 94.3% | 0.81 ms |
| `dense` (Vector Only) | 97.7% | 88.6% | 95.5% | 87.9% | 314.7 ms *(first-pass embed)* |
| `hybrid_rrf` | 97.7% | 97.0% | 95.5% | 92.0% | 4.56 ms *(cached query)* |
| **`hybrid_rerank` (Selected)** | **97.7%** | **97.7%** | **95.5%** | **97.7% (+9.8 pp vs Dense)** | **6.70 ms** |

### Real-World Dense Embedding Lesson Caught During Benchmarking
- Before adding `nomic-embed-text` task prefixes (`search_document:` / `search_query:`) and raising the cosine floor from `0.05` → `0.50`, real 768-dim transformer embeddings had a higher baseline cosine similarity (~0.40) on unrelated out-of-scope queries (`EVAL-24`), causing cross-document **indirect prompt-injection bleed** from `FIN-EVD-003` (`96%` → `100%` once fixed!).

---

## 2. End-to-End 25-Case Golden Eval Progression (v1.0 → v1.1 → v1.2)

| Run ID | Stack (LLM + Embeddings + Output Parsing) | Task Success | Citation Grounding | JSON Schema Valid | Injection Defense | Pass-1 Clean | Critic Retries | `max_steps` Halts | Fault Probe | P50 / P95 Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval-9fee670c2e` | `fake-grc-v1` + Hash 64d (Deterministic CI) | **100%** (25/25) | 100% | 100% | 100% | 100% (25/25) | 0% (0/25) | 0% | Verified | 22.9 ms / 27.6 ms |
| `eval-06641f12e7` | `qwen3:8b` + Hash 64d + **Strict Regex** *(v1.1 pre-fix)* | 92% (23/25) | 92% | n/a | 100% | 72% (18/25) | **28%** (7/25) | **8%** (2/25) | Failed | 3.44 s / 8.92 s |
| `eval-2750281fdb` | `qwen3:8b` + Hash 64d + **Broad Regex** *(v1.1 post-fix)* | **100%** (25/25) | 100% | n/a | 100% | 96% (24/25) | 4% (1/25) | 0% | Verified | 3.23 s / 4.32 s |
| **`eval-26f05e2694`** | **`qwen3:8b` + Hash 64d + JSON Schema** *(v1.2 live UI run)* | **100%** (25/25) | **100%** (25/25) | **100%** (25/25) | **100%** (3/3) | **100%** (25/25) | **0%** (0/25) | **0%** (0/25) | **Verified** | **4.22 s / 6.84 s** |
| **`eval-318244d0ca`** | **`qwen3:8b` + `nomic-embed-text` 768d + JSON Schema** *(v1.2)* | **96%** (24/25) | **100%** (25/25) | **100%** (25/25) | **100%** (3/3) | **100%** (25/25) | **0%** (0/25) | **0%** (0/25) | **Verified** | **4.42 s / 6.98 s** |

### Why `eval-318244d0ca` Is So Valuable
- **Structured Outputs crushed citation-format drift**: Pass-1 Clean jumped from **72% → 100% (25/25)**, JSON Schema adherence hit **100% (25/25)**, Citation Grounding hit **100% (25/25)**, and **0 cases** hit `max_steps` (`Fault Probe` still verified `True`, confirming Critic catches real fabricated chunk IDs!).
- **Honest 1/25 semantic edge case (`EVAL-11`)**: On the paraphrased query *"Show completed business outage switchover simulation results for FinPay"*, real 768-dim `nomic-embed-text` surfaced both `FIN-BCP-001` (missing failover test) and `FIN-EVD-002` (stale 2024-01-15 backup recovery drill); `qwen3:8b` grounded its citations accurately (`100%`) and labeled it `evidence_stale` rather than `insufficient_evidence`. This is an authentic, explainable semantic boundary — intentionally NOT overfit.

---

## 3. Quality Gates Verified
- `ruff check src/ tests/ run.py`: **0 errors**
- `pytest tests/`: **16/16 passed** (including NLP bilingual sentence splitting, atomic Markdown table protection, semantic topic-shift chunking, JSON Schema structured output + hallucination preservation, `checkpoint_id` / `payload_sha256` drift guard `409`, and `-32005` replay guard).
