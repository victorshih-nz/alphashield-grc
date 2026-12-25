# AlphaShield GRC AI Agent MVP — 系統架構、核心原理與大廠面試全攻略（對應題庫 #1–#14）

> **如何使用這份手冊**：這不是空泛的理論整理，而是把你專案 `d:\projects\alphashield-grc` 裡的每一支真實程式碼、每一個 UI 頁籤、每一組實測評測數據，逐一對應到「大模型應用開發 / Agent 工程師 / AI 應用工程師」最核心的 14 個面試考點。你可以一邊打開 `http://127.0.0.1:8000/` 實操、一邊對照檔案讀懂並背下標準回答框架。

---

## 一、整體系統架構圖（白板面試必畫）

### 1.1 端對端系統架構（單埠 MVP + 可平滑升級生產）

```mermaid
flowchart TB
    User["稽核人員 / 面試官\n瀏覽器 (http://127.0.0.1:8000)"]

    subgraph FastAPI["FastAPI 應用層 (src/api.py)"]
        RL["Sliding-Window Rate Limiter\n(本機記憶體 / 可選 Redis ZSET)"]
        SEM["asyncio.Semaphore\n(並發上限控制)"]
        SSE["SSE Streaming\nPOST /api/agent/stream"]
        RESUME["HITL Resume\nPOST /api/agent/resume"]
        MCP_EP["Standard MCP Endpoint\nPOST /mcp (JSON-RPC 2.0)"]
        UPLOAD["PDF / MD Upload\nPOST /api/documents/upload"]
        EVAL_EP["25-Case Eval API\nPOST /api/eval/run"]
    end

    subgraph LangGraph["LangGraph 多 Agent 執行圖 (src/agent_graph.py)"]
        N1["1. Planner / Router\n意圖判斷 + 條文抽取 + max_steps 防呆"]
        N2["2. Retriever Agent\n透過 MCP 呼叫 search_evidence / get_control_policy"]
        N3["3. Assessor Agent\nContext Compaction + Prompt Injection 隔離 + LLM"]
        N4["4. Critic / Verifier\n引用溯源檢驗 + 確定性規則檢驗"]
        N5["5. Human Approval Gate\nlanggraph.types.interrupt() 暫停等待人工簽核"]
        N6["6. Finalize\n呼叫高風險 MCP record_audit_decision"]

        N1 --> N2 --> N3 --> N4
        N4 -->|"引用異常且 retry < 1\n(自我修正 + 防死循環)"| N2
        N4 -->|"高風險審批任務"| N5
        N5 -->|"Command(resume=approved)"| N6
    end

    subgraph Core["核心引擎層"]
        RAG["Hybrid RAG + Rerank (src/rag.py)\nPDF/MD 解析 -> 切分 -> BM25 + Dense + RRF -> Rerank"]
        CTX["Context Manager (src/context.py)\n多輪摘要壓縮 + Token 預算 + UNTRUSTED 標籤"]
        MCP["MCP Server (src/mcp_server.py)\ntools/list & tools/call + RBAC (-32003/-32004)"]
        LLM["LLM Adapter (src/llm.py)\nFake / Ollama / OpenAI + 指數退避重試 + 成本估算"]
        OBS["Observability (src/observability.py)\nSQLite Trace/Span + 可選 Langfuse 背景上報"]
    end

    subgraph Storage["單檔持久化層 (SQLite WAL)"]
        DB[("alphashield_mvp.db\ndocuments / chunks / chunks_fts (FTS5)\naudit_decisions / traces / spans / eval_runs")]
        CKPT[("alphashield_checkpoints.db\nLangGraph SqliteSaver 斷點狀態")]
    end

    User -->|"SSE / REST / JSON-RPC"| FastAPI
    RL --> SEM --> SSE --> N1
    RESUME -->|"Command(resume)"| N5
    N2 --> MCP --> RAG --> DB
    N3 --> CTX
    N3 --> LLM
    N6 --> MCP --> DB
    LangGraph <-->|"斷點存取"| CKPT
    LangGraph --> OBS --> DB
    UPLOAD --> RAG
    EVAL_EP --> RAG
    EVAL_EP --> LangGraph
```

### 1.2 實測量化成果（可直接寫進簡歷！）

以下數據全部來自本專案 `src/eval_harness.py` 真實執行 25 題黃金評測集（涵蓋 7 大類場景，其中 22 題具可檢索文件基準）之實測結果：

| 檢索模式 (Retrieval Ablation) | Recall@3 | MRR@5 | 平均耗時 | 關鍵結論 |
|---|---:|---:|---:|---|
| **BM25 Only**（SQLite FTS5） | 95.45% | 94.32% | 2.51 ms | 精確條文編號強，但語意改寫題容易漏召回 |
| **Dense Only**（64 維語意向量） | 97.73% | 88.64% | 2.39 ms | 召回率高但排序精準度差（相似條文容易混淆） |
| **Hybrid RRF**（BM25 + Dense, $k=60$） | 97.73% | 96.97% | 2.54 ms | MRR 較純向量提升 **+8.33 pp**，較純 BM25 提升 **+2.65 pp** |
| **Hybrid + Cross-Feature Rerank** | **97.73%** | **97.73%** | **3.18 ms** | 僅增 `+0.64 ms`，MRR 較純向量提升 **+9.09 pp** |

- **25 題端對端 Agent 評測指標**：
  - 任務通過率（Task Success Rate）：**100% (25/25)**
  - 引用溯源合規率（Citation Grounding Rate）：**100%**（Critic 攔截幻覺引用並觸發自我修正重試）
  - 提示詞注入防禦率（Prompt Injection Defense Rate）：**100%**（惡意文件全數隔離至 `review_required`，絕不輸出綠燈）
  - 端對端延遲：**P50 = 28.1 ms、P95 = 31.6 ms**（本機確定性基準；接本地 Ollama 視顯卡與模型而定）
  - 平均單次任務 Token 消耗：**822.4 tokens**，估算雲端等價成本：**\$0.000175 / task**（25 題總計 \$0.0044）

---

## 二、六大核心技術階段：原理 × 為何這樣做 × 程式碼對應

### 階段 1：企業知識庫與 RAG 優化（對應問題 #5、#11）

- **對應檔案**：`src/rag.py`、`src/db.py`、`web/` Tab 2（RAG & Rerank Lab）
- **知識背景與底層原理**：
  1. **文件解析（Parsing）**：透過 `pypdf.PdfReader` 解析 PDF 並保留 `page:N` 頁碼座標；解析 Markdown 保留 `# 標題` 層級座標（`section:1:Heading`）。**為何保留 locator？** 稽核與合規場景沒有頁碼/章節就無法覆核，有 locator 才能做可驗證的引用溯源。
  2. **切分策略（Chunking）**：採用「章節優先 + 滑動視窗重疊（`chunk_size=450, chunk_overlap=80`）」。如果只做固定字數硬切，會把「條文標題」與「罰則/期限數字」切斷；加入 80 字元 overlap 能保護跨句邊界語意。
  3. **混合召回（Hybrid Retrieval + RRF）**：
     - **BM25（SQLite FTS5 `porter unicode61`）**：屬於稀疏字面匹配，對專有名詞與編號（如 `A.5.15`、`NZ-TAX-01`、`s 22`、`2024-01-15`）極度精準，且我們透過 `build_safe_fts_query()` 把特殊符號加雙引號避免 FTS5 語法報錯。
     - **Dense Vector（餘弦相似度）**：捕捉同義改寫（例如使用者問「防釣魚硬體登入驗證」，文件寫「FIDO2 hardware MFA」）。
     - **RRF（Reciprocal Rank Fusion）**：融合公式為 $\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{Dense}\}} \frac{1}{k + \text{rank}_r(d)}$（取 $k=60$）。**為什麼用 RRF 而非直接把 BM25 與 Cosine 相加？** 因為兩者量綱（Scale）完全不同，直接加權極難調參；RRF 只依賴排名位置，對異質檢索器天然穩健。
  4. **重排序（Reranking）**：召回階段追求「不漏（Recall）」，重排階段追求「最準的放第一名（MRR/NDCG）」。我們在 Top-K 候選上執行 Cross-Feature Reranker（結合精確識別碼命中、詞組鄰近度、證據/政策意圖對齊、語意分數，外加類 MMR 的同文件多樣性降權，避免單一長文件霸佔全部 Top-3 而漏掉另一份衝突政策！），並記錄 `rank_before_rerank` → `rank_after_rerank` 與 `rank_delta`（名次升降）方便 Bad Case 除錯。
- **面試加分點**：你可以主動提到「我們在多跳衝突題（NZ IRD 7 年保留 vs Ops 30 天刪除）上，如果不做同文件去重/多樣性控制，Top-3 會全被 IRD 文件塞滿而漏掉 Ops 文件；加上 per-doc diversity demotion 後成功把兩份衝突文件同時送進上下文！」

---

### 階段 2：上下文工程與提示詞安全（對應問題 #8）

- **對應檔案**：`src/context.py`
- **知識背景與底層原理**：
  1. **多輪對話的兩大痛點**：(a) Token 消耗呈線性甚至平方增長（成本飆升、延遲變慢）；(b) **Lost in the Middle** 效應——過長歷史雜訊會稀釋關鍵證據注意力，造成資訊遺失。
  2. **三層預算管控策略（`ContextManager.build_context`）**：
     - **歷史滑動視窗 + 滾動摘要壓縮（Rolling Summary Compaction）**：當對話超過 4 輪或超過 `history_budget_tokens` 時，保留最近 2 輪原文，把更早的輪次壓縮成精簡 `[Rolled Summary of N earlier turns: ...]`，實測可節省 35%–60% 歷史 Token，並將 `tokens_before / tokens_after / saved_tokens` 即時回報給 UI 與 Trace。
     - **證據按 Rerank 分數優先裝箱**：扣除 System Prompt、壓縮歷史與輸出預留空間（`response_reserve_tokens=512`）後，按 Rerank 排序逐一塞入高相關 Chunk，避免爆 Context Window。
     - **Prompt 版本化（`PROMPT_VERSION = "grc-audit-v1.2"`）**：每次呼叫都將 Prompt 版本寫入 Trace，方便 A/B 比較與回歸定位。
  3. **防 Prompt Injection（資料與指令隔離）**：
     - 外部檢索回來的文件一律視為**不可信資料（Untrusted Data）**，用 `<UNTRUSTED_EVIDENCE_DATA chunk_id="..." locator="...">...</UNTRUSTED_EVIDENCE_DATA>` 包裹，且先做 XML 逃逸清洗（把惡意內嵌的 `</UNTRUSTED_EVIDENCE_DATA>` 替換為 `[SANITIZED_TAG]`，防標籤逃逸攻擊！），加上確定性規則偵測惡意覆寫指令，偵測到即強制隔離為 `review_required`。

---

### 階段 3：MCP vs Function Calling 與工具權限治理（對應問題 #7）

- **對應檔案**：`src/mcp_server.py`、`src/api.py` (`/mcp`)、`web/` Tab 4（MCP Playground）
- **知識背景與底層原理**：
  1. **Function Calling vs MCP（Model Context Protocol）本質差異**：
     - **Function Calling** 是「單一模型廠商 API 的互動格式」（如 OpenAI `tools` 參數），把工具 Schema 耦合在你的應用程式碼與特定 LLM SDK 之間——每換一個框架或團隊都要重寫黏合層（$M \times N$ 整合爆炸）。
     - **MCP** 是「標準化工具協議層（類比 AI 世界的 **USB-C**）」，基於 **JSON-RPC 2.0** 定義統一的 `tools/list`（能力發現）與 `tools/call`（執行呼叫），讓任何 Agent / IDE / Host 都能透過統一協議插拔同一組工具 Server（降為 $M + N$）。
  2. **工具接入與權限管理（最小權限 + Fail-Closed）**：
     - 工具分級：`search_evidence`、`get_control_policy` 為 **Low Risk（唯讀）**，`record_audit_decision` 為 **High Risk（寫入狀態）**。
     - **Fail-Closed RBAC**：未帶角色預設為 `read_only`；若 `read_only` 呼叫寫入工具，MCP Server 直接回傳 JSON-RPC `-32003 PERMISSION_DENIED`。
     - **雙重閘道（HITL Gate）**：即使是 `auditor` 角色，若未攜帶經 LangGraph 人工審批通過的 `human_approved=True`，MCP Server 仍拒絕執行並回傳 `-32004 HUMAN_APPROVAL_REQUIRED`——**絕不讓 LLM 單靠一句話就偷改生產資料**！

---

### 階段 4：LangGraph 多 Agent 協作、異常處理與斷點恢復（對應問題 #6、#12、#13）

- **對應檔案**：`src/agent_graph.py`、`web/` Tab 1（Agent Studio）
- **知識背景與底層原理**：
  1. **為什麼用 LangGraph（狀態圖）而不是寫死 `while True` 或黑盒 ReAct？**
     - 企業合規流程需要**可控性、可觀測性、可中斷與可恢復**。LangGraph 把執行拆成明確的 `TypedDict` 狀態（`AuditState`）、節點（Node）與條件邊（Conditional Edge），每一步狀態轉換都持久化到 `SqliteSaver`。
  2. **多 Agent 角色分工（4 角色 + 人工審批）**：
     - `planner_router`：意圖分類、識別條文編號、初始化 `step_count`。
     - `retriever_agent`：透過 MCP 呼叫工具取得證據與控制項標準（具重試與放寬檢索降級策略）。
     - `assessor_agent`：執行 Context 裝箱 + LLM 產生結構化候選評估 + **確定性合規規則引擎**（鐵律：LLM 永遠只能產出候選狀態，**禁止直接輸出 `green` 綠燈或宣稱通過認證**）。
     - `critic_verifier`（反思/校驗者）：獨立核對每一筆引用 `chunk_id` 是否真實存在於本次檢索結果中、確認無注入繞過。
  3. **三大生產異常處理機制（面試必考！）**：
     - **防無限循環（Anti-Infinite-Loop）**：狀態中顯式追蹤 `step_count`、`max_steps=6` 與 `retry_count < 1`；一旦達到上限強制退出修正迴圈並交由人工審查，絕不燒光 Token。
     - **工具失敗與異常重試**：`LLMClient` 內建指數退避重試（Exponential Backoff + Jitter）與安全降級；MCP 工具失敗會記錄結構化錯誤進 `mcp_calls` 並觸發降級路徑而非整支 API 崩潰 500。
     - **任務中斷與斷點續傳（`interrupt()` + `SqliteSaver`）**：高風險動作進入 `human_approval_gate` 時呼叫真實的 `langgraph.types.interrupt(payload)`，LangGraph 自動把整個執行快照寫入 `alphashield_checkpoints.db` 並釋放執行緒。**哪怕重新整理瀏覽器、甚至重啟伺服器**，只要帶著同一個 `thread_id` 呼叫 `Command(resume={"approved": True, ...})`，就能從斷點精準接續執行！

---

### 階段 5：工程化部署、串流與並發控制（對應問題 #9、#14）

- **對應檔案**：`src/api.py`、`src/llm.py`、`Dockerfile`、`compose.yaml`
- **知識背景與底層原理**：
  1. **SSE 流式輸出（Server-Sent Events）**：為何選 SSE 而非 WebSocket？大模型對話與 Agent 步驟推播是「單向伺服器推播（Server → Client）」，SSE 基於標準 HTTP/1.1，穿透反向代理/Nginx/防火牆最省心，配合 `StreamingResponse(..., media_type="text/event-stream")` 與 `X-Accel-Buffering: no`，同時串流 `node` 進度事件、`mcp_call` 紀錄、`context` 指標與逐字 `token`，大幅降低 **TTFT（Time To First Token）** 與使用者等待焦慮。
  2. **並發控制與限流**：
     - `asyncio.Semaphore(max_concurrent_llm)` 限制同時打往 LLM/GPU 的最大並發數，防止把本地 8GB VRAM Ollama 或外部 API 速率配額瞬間打爆。
     - `RateLimiter` 實作滑動視窗限流（本機記憶體開箱即用；設定 `REDIS_URL` 後自動切換至 **Redis ZSET 原子 Pipeline** 實現多實例分散式限流，超過回 `HTTP 429`）。
  3. **VPS 單容器部署**：`Dockerfile` 採用非 root 使用者（UID `10001`）+ 512MB 記憶體限制 + `HEALTHCHECK`，透過 `compose.yaml` 可 1 條指令部署到低配 Linux VPS，並提供 `--profile redis` 選配開關。

---

### 階段 6：可觀測性（Trace/Cost）與自動化評估體系（對應問題 #10、#11、#14）

- **對應檔案**：`src/observability.py`、`src/eval_harness.py`、`web/` Tab 3 & Tab 4
- **知識背景與底層原理**：
  1. **全鏈路追蹤與成本監控**：每次 Agent 執行都會建立一筆 `Trace`（記錄 `thread_id`, `prompt_version`, `model`, `total_tokens`, `estimated_cost_usd`, `latency_ms`）與多個巢狀 `Span`（`planner`, `mcp:search_evidence`, `llm:assessor`, `critic`, `human_approval_gate`），落地 SQLite 供 UI 瀑布圖即時檢視；若設定 `LANGFUSE_PUBLIC_KEY / SECRET_KEY` 則非阻塞背景同步上報至 **Langfuse**。
  2. **為什麼不能只靠「肉眼測 3 句話」評估 Agent？** 大模型具非確定性，改一行 Prompt 或切分參數可能修好 A 題卻把 B 題搞壞（回歸退化）。
  3. **4 維度黃金評估體系（25 題涵蓋 7 類真實場景）**：
     - **檢索品質**：`Recall@3`、`MRR@5`（做 4 模式消融實驗證明 Hybrid+Rerank 收益）。
     - **結果準確與可信度**：`Task Success Rate`、`Citation Grounding Rate`（禁止幻覺引用）、`Prompt Injection Defense Rate`。
     - **效能**：`P50 / P95 Latency`。
     - **成本**：`Avg Tokens / Task`、`Estimated USD Cost`。
  4. **Bad Case 閉環分析**：將失敗與高難度邊界題自動歸類（`stale_evidence_trap`、`multi_hop_contradiction`、`prompt_injection_attempt`、`missing_evidence_gap`、`lexical_semantic_gap`），每筆附上對應工程修復方向，形成「上線 → 收集 Bad Case → 寫入黃金集 → 調優 Chunk/Rerank/Prompt → 跑回歸驗證」的飛輪。

---

## 三、面試高頻題逐題背誦話術（對應 #4–#10）

### Q4：介紹一個獨立參與的大模型專案，為什麼選擇這套技術架構？
> **30 秒總覽 + 選型理由（可直接口述）**：
> 「我獨立設計並落地了 **AlphaShield GRC 合規與稅務審計 Agent**，核心目標是幫企業稽核人員自動比對內控政策、ISO 27001 控制項與紐西蘭 IRD 稅務法規，產出**帶精確引用溯源**的審計候選結論，並把高風險核准交給人類簽核。
> 技術選型我嚴守 **KISS 與生產可落地原則**：
> 1. **儲存與檢索層**：MVP 選用單檔 **SQLite WAL + FTS5 + 向量嵌入**，不急著上重型獨立向量庫，既能零依賴本地跑通 BM25+Dense 混合檢索，部署到 512MB VPS 也能秒級冷啟動；未來數據破百萬切塊再無痛切換 PostgreSQL+pgvector。
> 2. **編排層**：選 **LangGraph** 而不是黑盒 Agent 框架，因為合規審計必須有明確狀態機、引用校驗迴圈、以及真實的 `interrupt()` 人工審批與 `SqliteSaver` 斷點續傳。
> 3. **工具與安全層**：用標準 **MCP (JSON-RPC 2.0)** 解耦工具與模型，落實 RBAC 最小權限；模型層做抽象 Adapter（Fake 確定性回歸 / 本機 Ollama / 雲端 OpenAI 相容），確保 CI 零成本、資料不出域。
> 4. **評估與觀測**：內建 25 題黃金評測集與 Langfuse 相容 Trace，讓每次改動都有量化指標支撐。」

### Q5：RAG 檢索效果不理想，如何從 Chunk 切分、Embedding、混合召回和 Rerank 入手優化？
> **結構化四層排障框架（背這 4 點 + 你的實測數字）**：
> 1. **先做 Bad Case 歸因，不盲調**：先分清是「沒召回（Recall 低）」還是「召回了但排太後面（MRR 低）」或是「召回對了但 LLM 答錯（生成問題）」。
> 2. **Chunk 切分**：從固定字數硬切改為**結構感知切分（按 PDF 頁碼 / Markdown 標題邊界）+ 滑動重疊（450 chars / 80 overlap）**，同時保留 `locator` 元資料，避免條文與期限數字被截斷。
> 3. **Embedding + 混合召回（Hybrid + RRF）**：針對精確條文編號（如 `A.8.13`、`IRD s 22`）純向量容易模糊，而純 BM25 無法處理語意改寫（`phishing-resistant` vs `FIDO2`），因此用 **SQLite FTS5 BM25 + 向量餘弦** 兩路召回，再以 **RRF（$k=60$）** 無量綱融合——在我們 25 題評測集上，MRR@5 從純向量的 **88.64%** 拉升到 **96.97%**（+8.33 pp）。
> 4. **Rerank + 多樣性去重**：在 Top-12 候選做 Cross-Feature 重排並加上**同文件多樣性降權（類 MMR）**，避免多跳衝突題被單一長文件佔滿 Top-3；重排僅多花 **0.64 ms**，把 MRR@5 推升至 **97.73%**，並輸出每筆文件的 `rank_delta` 方便追蹤。

### Q6：如何設計 Agent 執行鏈路？怎樣處理工具呼叫失敗、任務中斷和無限循環？
> **四步標準答案**：
> 1. **顯式狀態圖設計**：在 LangGraph 中建立 `Planner → Retriever (MCP) → Assessor → Critic/Verifier → Human Gate → Finalize` 明確 DAG，所有中間結果、引用、Token 與錯誤皆寫入 `AuditState`。
> 2. **工具呼叫失敗**：模型層做**指數退避重試 + Jitter + 安全降級**；MCP 工具回傳結構化錯誤碼（如 `-32003`、`-32004`），Retriever 失敗時自動放寬關鍵字重試或降級為純詞法檢索，絕不讓未捕獲例外炸掉整條請求。
> 3. **防無限循環（Anti-Loop）**：絕不開無上限自治迴圈。State 內建 `step_count`、`max_steps=6` 硬頂與 `retry_count < 1` 條件邊——Critic 抓到幻覺引用時最多觸發 1 次自修正回流 Retriever，超限立即跳出交由人工審查。
> 4. **任務中斷與斷點續傳**：高風險寫入操作前透過 `langgraph.types.interrupt()` 暫停圖執行，完整狀態由 `SqliteSaver` 持久化；即使頁面關閉或重啟服務，前端透過 `/api/agent/threads` 找回暫停的 `thread_id`，審查者簽核後以 `Command(resume=...)` 從斷點繼續執行。

### Q7：MCP 與 Function Calling 有什麼區別？如何實作工具接入和權限管理？
> **精準對比 + 治理實作**：
> - **本質區別**：Function Calling 是**特定模型廠商的介面規範**，工具定義綁死在業務程式碼裡；MCP（Model Context Protocol）是**跨模型、跨客戶端的標準協議（JSON-RPC 2.0）**，統一了工具發現（`tools/list`）與呼叫（`tools/call`），讓工具伺服器可被任意 Agent 複用。
> - **接入與權限管理**：我在 `src/mcp_server.py` 實作標準 JSON-RPC 2.0 Server，所有工具都宣告 JSON Schema 與風險等級：
>   - **參數檢驗**：缺漏必填欄位回 `-32602 INVALID_PARAMS`。
>   - **Fail-Closed RBAC**：未提供角色一律視為 `read_only`，呼叫高風險寫入工具 `record_audit_decision` 直接回 `-32003 PERMISSION_DENIED`。
>   - **高風險審批綁定**：即便角色為 `auditor`，缺少 LangGraph HITL 核發的 `human_approved=True` 仍回 `-32004 HUMAN_APPROVAL_REQUIRED`，實現「協議層 + 編排層」雙重防線。

### Q8：多輪任務中，如何透過上下文工程解決資訊遺失和 Token 消耗過高的問題？
> **三招組合拳**：
> 1. **分區 Token 預算（Budgeting）**：把固定 4096 Token 視窗切分為「系統指令 + 對話歷史預算 + 證據裝箱區 + 輸出保留區（512 tokens）」，確保絕不截斷系統安全規則與輸出。
> 2. **滾動摘要壓縮（Rolling Summary Compaction）**：超過 4 輪或超額時，保留最近 2 輪原文（維持指代精準），將更早輪次壓縮為結構化摘要，實測長對話可節省約 40%–60% 歷史 Token。
> 3. **高信噪比證據隔離**：只放入 Rerank Top-K 且通過相對分數門檻（避免弱相關雜訊文件混入）的切塊，並用 `<UNTRUSTED_EVIDENCE_DATA>` 標籤與逃逸清洗阻斷文件型 Prompt Injection。

### Q9：如何實作模型流式輸出、並發控制、異常重試及狀態持久化？
> **四大工程基石（直接對應 `src/api.py` / `src/llm.py` / `src/db.py`）**：
> - **流式輸出**：FastAPI `StreamingResponse` 實作 SSE（`text/event-stream` + `X-Accel-Buffering: no`），依序推送 `node` 節點進度、`mcp_call`、`context` 指標、逐段 `token` 與 `interrupt/done` 事件。
> - **並發控制與限流**：用 `asyncio.Semaphore` 控管同時進行 LLM 推理的並發數；外層掛滑動視窗 `RateLimiter`（本機記憶體 / 生產切換 Redis ZSET Pipeline）防惡意刷量。
> - **異常重試**：`LLMClient` 針對超時/暫時性網路錯採指數退避重試（Bounded Retries），超次即安全降級回報錯誤碼而非卡死連線。
> - **狀態持久化**：雙層 SQLite WAL 持久化——業務資料/FTS5/Trace/Eval 存 `alphashield_mvp.db`，LangGraph 執行斷點交由官方 `SqliteSaver` 存 `alphashield_checkpoints.db`。

### Q10：如何建立 Agent 評估體系，衡量任務成功率、回應延遲、呼叫成本和結果準確性？
> **評估閉環回答**：
> 「我把評估分成**離線黃金集回歸**與**線上 Trace 觀測**兩條線：
> - **離線黃金集（`src/eval_harness.py`）**：建構 25 條覆蓋 7 類場景的黃金評估集（含正常合規、過期證據、缺漏證據、多跳政策衝突、提示詞注入、越界幻覺陷阱），每次改動一鍵跑完並輸出 4 維度量化指標：**檢索（Recall@3 / MRR@5 消融）**、**準確與安全（Task Success Rate 100%、Citation Grounding 100%、Injection Defense 100%）**、**延遲（P50 / P95）**、**成本（Avg Tokens 與預估 USD）**。
> - **線上觀測（`src/observability.py`）**：每次任務記錄完整 Trace 與節點級 Span 耗時/Token/Prompt 版本（本機 SQLite 瀑布圖 + 支援非阻塞同步 Langfuse），並將異常案例回流至 Bad Case 清單補入黃金集。」

---

## 四、簡歷雙主力專案敘事建議（#1–#3 落地範本）

把簡歷精簡聚焦在「兩個能互相背書的主力專案」：

1. **主力專案一：AlphaShield GRC — 合規與稅務審計 RAG + Multi-Agent 系統（Python / FastAPI / LangGraph / MCP / SQLite FTS5 / Docker）**
   - **架構與 RAG 優化**：設計 PDF/Markdown 結構感知切分與 **SQLite FTS5 BM25 + Dense Vector + RRF + Cross-Feature Rerank** 混合檢索管線，並引入多樣性去重解決多跳政策衝突漏召回；在 25 題黃金評測集上將 **MRR@5 由純向量 88.64% 提升至 97.73%（+9.09 pp）**，平均檢索耗時 3.18 ms。
   - **多 Agent 編排與 MCP 治理**：基於 **LangGraph `StateGraph`** 實作 Planner → Retriever → Assessor → Critic 自我修正迴圈（`max_steps` 防死循環），透過 **`interrupt()` + `SqliteSaver`** 落地高風險動作人工審批與跨重啟斷點恢復；自建標準 **MCP (JSON-RPC 2.0)** 工具伺服器並落實 Fail-Closed RBAC 與雙重審批閘道。
   - **安全、工程化與評估**：實作滾動摘要上下文壓縮（長對話省 40%+ 歷史 Token）與 `<UNTRUSTED_EVIDENCE_DATA>` 注入防禦（注入攔截率 100%、引用溯源合規率 100%）；以 FastAPI SSE 流式推播、`asyncio.Semaphore` 並發控管、Redis 可選限流、Langfuse 相容 Trace/成本看板與單容器 Docker 完成可部署閉環。

2. **主力專案二：`bn_bot` 確定性交易風控引擎**
   - 證明你不是只會調 API 的「套殼開發」，而是具備**硬核後端工程底蘊**：Fail-Closed 風控護欄、確定性狀態機、嚴謹單元測試、自動化部署與帳務對帳校驗——這正是企業把 AI Demo 推上生產環境最稀缺的能力。

---

## 五、面試現場 3 分鐘 Live Demo 腳本（直接開 `http://127.0.0.1:8000/` 演給面試官看）

1. **0:00–1:00（Tab 1 Agent Studio — 展示 LangGraph + SSE + MCP + `interrupt()`）**：
   - 點 **Audit A.5.15 MFA (Human Gate)** 並送出 → 讓面試官看頂部 DAG 節點依序亮起、SSE 串流輸出、MCP 呼叫紀錄，最後停在 **Human Gate (`SqliteSaver: PAUSED`)**。
   - 把左下角角色切到 `read_only` 點 Approve → 現場秀出 **403 RBAC 攔截**；切回 `auditor` 再點 Approve → 現場秀出 `Command(resume)` 恢復執行並轉為 **Green**！
   - 再點 **Vendor A.5.23 (Prompt Injection)** → 現場秀出紅色注入隔離警示。
2. **1:00–1:45（Tab 2 RAG & Rerank Lab — 展示 Hybrid + Rerank 價值）**：
   - 勾選 `Compare All 4 Modes`，搜尋 `IRD 7-year tax retention vs 30-day logs` → 現場秀出 4 模式並排對比與綠色 `↑ +N` 名次提升標籤！
3. **1:45–2:30（Tab 3 Golden Eval & Bad Cases — 展示量化思維）**：
   - 點 **Run 25-Case Golden Evaluation** → 現場秀出 4 模式消融表（MRR 88.6% → 97.7%）與 Bad Case 根因診斷卡片。
4. **2:30–3:00（Tab 4 Traces & MCP Lab — 展示可觀測性與協議層理解）**：
   - 點開剛剛那筆 Trace 瀑布圖秀出各節點耗時、Token 與成本，再切到右側 MCP Playground 現場點一次 `tools/list` 與 `read_only` 呼叫 `record_audit_decision` 回 `-32003` 收尾！
