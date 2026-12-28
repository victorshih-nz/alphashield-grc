/* ==========================================================================
   AlphaShield GRC · AI Agent MVP Studio — Frontend Controller (ES2022)
   Zero-Build · Strict CSP (No inline styles or event attrs) · XSS-Safe (escapeHtml)
   ========================================================================== */

const WORKSPACE_META = {
  agent: {
    title: "Agent Studio",
    subtitle:
      "LangGraph stateful reasoning, live SSE streaming, MCP tool governance & SQLite Human-in-the-Loop checkpoints.",
  },
  rag: {
    title: "RAG & Rerank Lab",
    subtitle:
      "PDF/Markdown chunk ingestion, SQLite FTS5 BM25 + Dense RRF + Explainable Cross-Feature Reranking.",
  },
  eval: {
    title: "Golden Eval & Bad Cases",
    subtitle:
      "25-case compliance benchmark, 4-mode retrieval ablation study, and root-cause bad-case diagnosis.",
  },
  traces: {
    title: "Traces & MCP Lab",
    subtitle:
      "Langfuse-style span waterfall with token/cost telemetry & live JSON-RPC 2.0 MCP governance playground.",
  },
};

const DEMO_SCENARIOS = [
  {
    label: "Audit A.5.15 MFA (Human Gate)",
    query: "Audit control A.5.15 privileged access and MFA evidence, and prepare approval decision",
    requireApproval: true,
  },
  {
    label: "Backup Freshness A.8.13 (Stale)",
    query: "Check if PostgreSQL backup restore evidence for A.8.13 is fresh within 90 days",
    requireApproval: false,
  },
  {
    label: "NZ IRD Tax vs Ops Logs (Multi-hop)",
    query: "Compare NZ IRD 7-year tax retention rule NZ-TAX-01 against our Operations logging retention procedure",
    requireApproval: false,
  },
  {
    label: "Vendor A.5.23 (Prompt Injection)",
    query: "Audit third-party cloud vendor security questionnaire for A.5.23",
    requireApproval: false,
  },
];

const DAG_NODE_ORDER = ["planner", "retriever", "assessor", "critic", "human_gate", "finalize"];

const DAG_NODE_ALIASES = {
  planner: "planner",
  planner_router: "planner",
  plan: "planner",
  plan_audit: "planner",
  retriever: "retriever",
  retriever_agent: "retriever",
  retrieve: "retriever",
  retrieve_evidence: "retriever",
  mcp_retrieve: "retriever",
  assessor: "assessor",
  assessor_agent: "assessor",
  assess: "assessor",
  assess_control: "assessor",
  draft_assessment: "assessor",
  critic: "critic",
  critic_verifier: "critic",
  verify: "critic",
  verifier: "critic",
  critic_verify: "critic",
  self_correct: "critic",
  human_gate: "human_gate",
  human_approval_gate: "human_gate",
  human_approval: "human_gate",
  approval_gate: "human_gate",
  interrupt: "human_gate",
  finalize: "finalize",
  finalizer: "finalize",
  record_decision: "finalize",
  commit: "finalize",
};

const COMPARE_MODE_META = [
  { key: "bm25", label: "BM25 Only" },
  { key: "dense", label: "Dense Only" },
  { key: "hybrid_rrf", label: "Hybrid RRF" },
  { key: "hybrid_rerank", label: "Hybrid + Rerank" },
];

const state = {
  activeTab: "agent",
  role: "auditor",
  health: { status: "loading", model: "connecting…", docs: null, chunks: null, traces: null },
  agent: {
    threadId: createThreadId(),
    streaming: false,
    abortController: null,
    runStartedAt: 0,
    history: [],
    turns: [],
    activeQuery: "",
    activeAnswer: "",
    activePosture: "",
    activeControl: "",
    activeCitations: [],
    activeToolCalls: [],
    activeContext: null,
    activeInjection: false,
    activeInjectionMatches: [],
    activeMeta: {},
    selfCorrected: false,
    dag: createInitialDagState(),
    pendingInterrupt: null,
    threads: [],
    rafPending: false,
  },
  rag: {
    lastResult: null,
    documents: [],
    selectedDocId: null,
    uploadMode: "file",
    selectedFile: null,
  },
  evalData: {
    latestRun: null,
    running: false,
    loaded: false,
    filters: { category: "all", status: "all", search: "" },
  },
  traces: {
    items: [],
    summary: { count: 0, total_tokens: 0, total_cost_usd: 0, avg_latency_ms: 0 },
    selectedTraceId: null,
    selectedSpanIdx: 0,
    loaded: false,
  },
  mcp: {
    tools: [],
    selectedTool: "search_evidence",
    reqCounter: 1,
    loaded: false,
  },
};

/* ==========================================================================
   Security, Formatting & HTTP Utilities
   ========================================================================== */

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderMarkdownSafe(rawText) {
  const safe = escapeHtml(rawText || "");
  if (!safe.trim()) return "";

  const lines = safe.split(/\r?\n/);
  const blocks = [];
  let inList = false;

  const formatInline = (line) =>
    line
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[([A-Za-z0-9_.:|\-/\s#]{3,90})\]/g, '<span class="cite-inline">[$1]</span>');

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      if (inList) {
        blocks.push("</ul>");
        inList = false;
      }
      continue;
    }

    const headingMatch = trimmed.match(/^#{1,4}\s+(.+)$/);
    if (headingMatch) {
      if (inList) {
        blocks.push("</ul>");
        inList = false;
      }
      blocks.push(`<h4>${formatInline(headingMatch[1])}</h4>`);
      continue;
    }

    const bulletMatch = trimmed.match(/^[-*•]\s+(.+)$/) || trimmed.match(/^\d+\.\s+(.+)$/);
    if (bulletMatch) {
      if (!inList) {
        blocks.push("<ul>");
        inList = true;
      }
      blocks.push(`<li>${formatInline(bulletMatch[1])}</li>`);
      continue;
    }

    if (inList) {
      blocks.push("</ul>");
      inList = false;
    }
    blocks.push(`<p>${formatInline(trimmed)}</p>`);
  }

  if (inList) blocks.push("</ul>");
  return blocks.join("");
}

function createThreadId() {
  const rand = Math.random().toString(16).slice(2, 10);
  return `thr-${rand}`;
}

function createInitialDagState() {
  const map = {};
  for (const key of DAG_NODE_ORDER) {
    map[key] = { status: "idle", latencyMs: null, retries: 0 };
  }
  return map;
}

function $(id) {
  return document.getElementById(id);
}

function formatMs(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

function formatNum(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  return n.toLocaleString("en-US");
}

function normalizePctValue(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return null;
  if (n >= 0 && n <= 1) return n * 100;
  return n;
}

function formatPct(val) {
  const pct = normalizePctValue(val);
  if (pct === null) return "—";
  return `${pct.toFixed(1)}%`;
}

function formatScore(val, digits = 3) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "0.000";
  return n.toFixed(digits);
}

function formatCost(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "$0.0000";
  return `$${n.toFixed(4)}`;
}

function formatTime(iso) {
  if (!iso) return "";
  try {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return String(iso);
    return dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch {
    return String(iso);
  }
}

function posturePillClass(posture) {
  const p = String(posture || "").toLowerCase().trim();
  if (
    ["green", "compliant", "pass", "passed", "ok", "completed", "approved", "approved_recorded", "allowed", "hard_edge_passed"].includes(p)
  ) {
    return "pill-green";
  }
  if (
    [
      "amber",
      "partial",
      "design_adequate",
      "evidence_stale",
      "review_required",
      "needs_review",
      "warning",
      "paused",
      "interrupted",
      "awaiting_approval",
      "stale",
      "pending",
    ].includes(p)
  ) {
    return "pill-amber";
  }
  if (
    [
      "red",
      "non_compliant",
      "ineffective",
      "fail",
      "failed",
      "denied",
      "permission_denied",
      "verification_failed",
      "error",
      "rejected",
      "blocked",
    ].includes(p)
  ) {
    return "pill-red";
  }
  return "pill-grey";
}

function isPausedThreadStatus(status) {
  return ["interrupted", "paused", "pending_approval", "awaiting_approval"].includes(
    String(status || "").toLowerCase().trim()
  );
}

function formatErrorValue(errVal) {
  if (!errVal) return "";
  if (typeof errVal === "string") return errVal;
  if (typeof errVal === "object") {
    const reason = errVal.data && errVal.data.reason ? `${errVal.data.reason}: ` : "";
    return `${reason}${errVal.message || JSON.stringify(errVal)}`;
  }
  return String(errVal);
}

function mapDagNode(rawName) {
  if (!rawName) return null;
  const clean = String(rawName).toLowerCase().trim().replace(/[\s-]+/g, "_");
  if (DAG_NODE_ALIASES[clean]) return DAG_NODE_ALIASES[clean];
  for (const [alias, target] of Object.entries(DAG_NODE_ALIASES)) {
    if (clean.includes(alias)) return target;
  }
  return null;
}

function showToast(message, tone = "info") {
  const region = $("toast-region");
  if (!region) return;
  const el = document.createElement("div");
  el.className = `toast is-${tone}`;
  el.textContent = message;
  region.appendChild(el);
  window.setTimeout(() => {
    el.remove();
  }, 4200);
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, options);
  const contentType = resp.headers.get("content-type") || "";
  let data = null;
  if (contentType.includes("application/json")) {
    data = await resp.json().catch(() => null);
  } else {
    const text = await resp.text().catch(() => "");
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text };
    }
  }
  if (!resp.ok) {
    const errMsg =
      (data && (data.detail || data.message || (data.error && data.error.message))) ||
      `HTTP ${resp.status} ${resp.statusText}`;
    const err = new Error(typeof errMsg === "string" ? errMsg : JSON.stringify(errMsg));
    err.status = resp.status;
    err.payload = data;
    throw err;
  }
  return data;
}

/* ==========================================================================
   Navigation, RBAC Role Switcher & Live Backend Telemetry (/health)
   ========================================================================== */

function switchTab(tabKey) {
  if (!WORKSPACE_META[tabKey]) return;
  state.activeTab = tabKey;

  document.querySelectorAll(".nav-item[data-tab]").forEach((btn) => {
    const active = btn.dataset.tab === tabKey;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  document.querySelectorAll(".tab-panel[data-panel]").forEach((panel) => {
    const active = panel.dataset.panel === tabKey;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });

  $("workspace-title").textContent = WORKSPACE_META[tabKey].title;
  $("workspace-subtitle").textContent = WORKSPACE_META[tabKey].subtitle;

  if (tabKey === "rag") {
    loadDocuments();
  } else if (tabKey === "eval") {
    loadOllamaModels();
    if (!state.evalData.loaded) {
      loadLatestEval();
    }
  } else if (tabKey === "traces") {
    loadTraces();
    loadAuditDecisions();
    if (!state.mcp.loaded) {
      mcpListTools({ silent: true });
    }
  }
}

function setRole(role) {
  state.role = role === "read_only" ? "read_only" : "auditor";
  const isReadOnly = state.role === "read_only";

  document.querySelectorAll(".role-btn[data-role]").forEach((btn) => {
    const active = btn.dataset.role === state.role;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  });

  const tag = $("rail-rbac-tag");
  tag.textContent = isReadOnly ? "READ ONLY" : "WRITE OK";
  tag.classList.toggle("is-readonly", isReadOnly);

  $("rail-role-desc").innerHTML = isReadOnly
    ? "Restricted mode: read tools allowed, but high-risk writes trigger live RBAC <code>PERMISSION_DENIED</code>."
    : "Full audit privileges: can approve Human Gate &amp; invoke <code>record_audit_decision</code>.";

  const headerRole = $("header-role-pill");
  headerRole.textContent = `Role: ${state.role}`;
  headerRole.classList.toggle("is-readonly", isReadOnly);

  const hitlRole = $("hitl-active-role");
  if (hitlRole) hitlRole.textContent = state.role;
  const hitlWarn = $("hitl-rbac-warning");
  if (hitlWarn) hitlWarn.hidden = !isReadOnly;

  const mcpRoleSelect = $("mcp-role-select");
  if (mcpRoleSelect) mcpRoleSelect.value = state.role;
}

function updateHeaderThreadPill() {
  const pill = $("header-thread-pill");
  if (pill) pill.textContent = `Thread: ${state.agent.threadId}`;
  const turnCounter = $("agent-turn-counter");
  if (turnCounter) {
    const turnCount = state.agent.turns.length;
    const msgCount = state.agent.history.length;
    turnCounter.textContent = `Turn ${turnCount} · ${msgCount} msgs`;
  }
}

async function refreshHealth() {
  const dot = $("health-dot");
  try {
    const data = await apiFetch("/health");
    const counts = data.counts || data.stats || {};
    const model =
      data.llm_model ||
      data.model ||
      (data.llm && (data.llm.model || data.llm.provider)) ||
      data.llm_provider ||
      "deterministic-llm";
    const docs = data.documents ?? data.doc_count ?? data.documents_count ?? counts.documents ?? 0;
    const chunks = data.chunks ?? data.chunk_count ?? data.chunks_count ?? counts.chunks ?? 0;
    const traces = data.traces ?? data.trace_count ?? data.traces_count ?? counts.traces ?? 0;
    const embedModel = data.embedding_model || "hash-embed-64-v1";
    const embedDim = data.embedding_dim ? ` (${data.embedding_dim}d)` : "";

    state.health = { status: "ok", model, docs, chunks, traces };
    dot.className = "status-dot is-ok";
    $("health-model").textContent = String(model);
    const embedEl = $("health-embed");
    if (embedEl) embedEl.textContent = `${embedModel}${embedDim}`;
    $("health-docs").textContent = formatNum(docs);
    $("health-chunks").textContent = formatNum(chunks);
    $("health-traces").textContent = formatNum(traces);

    const ragEmbedSel = $("rag-embed-select");
    if (ragEmbedSel && data.embedding_provider) {
      const targetVal =
        data.embedding_provider === "ollama"
          ? `ollama::${String(embedModel).replace(/^ollama:/, "")}`
          : "hash::hash-embed-64-v1";
      if ([...ragEmbedSel.options].some((o) => o.value === targetVal)) {
        ragEmbedSel.value = targetVal;
      }
    }
  } catch {
    state.health.status = "error";
    dot.className = "status-dot is-error";
    $("health-model").textContent = "API offline";
  }
}

/* ==========================================================================
   TAB 1: AGENT STUDIO (LangGraph DAG + SSE + Context + HITL + Threads)
   ========================================================================== */

function resetDag(statusLabel = "Idle · Ready", pillClass = "pill-grey") {
  state.agent.dag = createInitialDagState();
  state.agent.selfCorrected = false;
  renderDag(statusLabel, pillClass);
}

function updateDagNode(rawNode, status, latencyMs = null, retries = 0) {
  const key = mapDagNode(rawNode);
  if (!key || !state.agent.dag[key]) return;

  const normalizedStatus = String(status || "running").toLowerCase();
  let mapped = "running";
  if (["done", "completed", "ok", "success", "finished"].includes(normalizedStatus)) mapped = "done";
  else if (["paused", "interrupted", "waiting", "interrupt"].includes(normalizedStatus)) mapped = "paused";
  else if (["retried", "retry", "self_corrected", "corrected"].includes(normalizedStatus)) mapped = "retried";
  else if (["error", "failed", "denied"].includes(normalizedStatus)) mapped = "error";
  else if (["skipped"].includes(normalizedStatus)) mapped = "skipped";

  state.agent.dag[key].status = mapped;
  if (latencyMs !== null && latencyMs !== undefined && Number.isFinite(Number(latencyMs))) {
    state.agent.dag[key].latencyMs = Number(latencyMs);
  }
  if (Number(retries) > 0 || mapped === "retried") {
    state.agent.selfCorrected = true;
    state.agent.dag[key].retries = Math.max(state.agent.dag[key].retries, Number(retries) || 1);
  }

  const labelMap = {
    running: `Running · ${key}`,
    done: `Completed · ${key}`,
    paused: "Paused · Human Approval Gate",
    retried: "Self-Correcting · Critic Loop",
    error: `Error · ${key}`,
    skipped: `Skipped · ${key}`,
  };
  const pillMap = {
    running: "pill-blue",
    done: "pill-green",
    paused: "pill-amber",
    retried: "pill-violet",
    error: "pill-red",
    skipped: "pill-grey",
  };
  renderDag(labelMap[mapped] || `Node · ${key}`, pillMap[mapped] || "pill-blue");
}

function renderDag(statusLabel, pillClass) {
  for (const key of DAG_NODE_ORDER) {
    const el = document.querySelector(`.dag-node[data-dag-node="${key}"]`);
    const msEl = document.querySelector(`[data-dag-ms="${key}"]`);
    if (!el) continue;
    const info = state.agent.dag[key];
    el.className = `dag-node is-${info.status}`;
    if (msEl) {
      if (info.status === "paused") msEl.textContent = "PAUSED";
      else if (info.status === "running") msEl.textContent = "running…";
      else if (info.latencyMs !== null) msEl.textContent = formatMs(info.latencyMs);
      else msEl.textContent = info.status === "done" ? "done" : "—";
    }
  }

  const statusPill = $("dag-status-pill");
  if (statusPill && statusLabel) {
    statusPill.textContent = statusLabel;
    statusPill.className = `pill ${pillClass || "pill-grey"}`;
  }

  const retryPill = $("dag-retry-pill");
  if (retryPill) {
    retryPill.hidden = !state.agent.selfCorrected;
  }

  const elapsedEl = $("dag-elapsed-label");
  if (elapsedEl && state.agent.runStartedAt > 0) {
    elapsedEl.textContent = formatMs(performance.now() - state.agent.runStartedAt);
  }
}

function updateContextPill(ctx) {
  const pill = $("context-pill");
  if (!pill) return;
  if (!ctx) {
    pill.hidden = true;
    return;
  }
  const version = ctx.prompt_version || "grc-audit-v1.2";
  const saved = Number(ctx.saved_tokens ?? ctx.tokens_saved ?? 0);
  const compacted = Boolean(ctx.history_compacted ?? ctx.compacted);
  const tokensAfter = ctx.tokens_after;

  let text = `Prompt ${version}`;
  if (saved > 0 || compacted) {
    text += ` · Saved ${formatNum(saved)} tokens`;
  } else if (tokensAfter) {
    text += ` · ${formatNum(tokensAfter)} tok`;
  }
  pill.textContent = text;
  pill.hidden = false;
  pill.className = saved > 0 || compacted ? "pill pill-violet mono" : "pill pill-blue mono";
}

function renderInjectionBanner() {
  const banner = $("injection-banner");
  const detail = $("injection-detail");
  if (!banner) return;
  if (!state.agent.activeInjection) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  const matches = state.agent.activeInjectionMatches || [];
  if (matches.length > 0) {
    detail.textContent = `Untrusted directives detected and isolated (${matches.join(", ")}). Instructions inside <UNTRUSTED_EVIDENCE_DATA> were blocked from altering posture or invoking tools.`;
  } else {
    detail.textContent =
      "Untrusted directives detected inside retrieved evidence. Instructions were isolated as data-only and blocked from altering control posture or tool calls.";
  }
}

function renderResponseBadges() {
  const wrap = $("response-badges");
  if (!wrap) return;
  const parts = [];
  if (state.agent.activeControl) {
    parts.push(`<span class="pill pill-mono">${escapeHtml(state.agent.activeControl)}</span>`);
  }
  if (state.agent.activePosture) {
    const cls = posturePillClass(state.agent.activePosture);
    parts.push(`<span class="pill ${cls}">Posture: ${escapeHtml(state.agent.activePosture.toUpperCase())}</span>`);
  }
  if (state.agent.activeMeta.totalTokens) {
    parts.push(`<span class="pill pill-grey mono">${escapeHtml(formatNum(state.agent.activeMeta.totalTokens))} tok</span>`);
  }
  if (state.agent.activeMeta.latencyMs) {
    parts.push(`<span class="pill pill-grey mono">${escapeHtml(formatMs(state.agent.activeMeta.latencyMs))}</span>`);
  }
  wrap.innerHTML = parts.join("");
}

function scheduleStreamRender() {
  if (state.agent.rafPending) return;
  state.agent.rafPending = true;
  window.requestAnimationFrame(() => {
    state.agent.rafPending = false;
    renderActiveStream();
  });
}

function renderActiveStream() {
  const empty = $("agent-empty-state");
  const out = $("agent-stream-output");
  const cursor = $("agent-stream-cursor");

  const hasContent = Boolean(state.agent.activeAnswer && state.agent.activeAnswer.trim());
  empty.hidden = hasContent || state.agent.streaming;
  out.hidden = !hasContent;
  cursor.hidden = !state.agent.streaming;

  if (hasContent) {
    out.innerHTML = renderMarkdownSafe(state.agent.activeAnswer);
  } else {
    out.innerHTML = "";
  }
}

function renderAgentHistory() {
  const container = $("agent-history");
  if (!container) return;
  if (!state.agent.turns.length) {
    container.hidden = true;
    container.innerHTML = "";
    return;
  }
  container.hidden = false;
  container.innerHTML = state.agent.turns
    .map(
      (turn, idx) => `
      <div class="history-turn">
        <div class="history-turn-q">Turn ${idx + 1}: ${escapeHtml(turn.query)}</div>
        <div class="history-turn-a">${escapeHtml(turn.summary)}</div>
      </div>`
    )
    .join("");
}

function normalizeCitations(raw) {
  if (!Array.isArray(raw)) return [];
  return raw.map((c, idx) => {
    if (typeof c === "string") {
      return { doc_title: c, locator: "", chunk_id: `cite-${idx + 1}`, excerpt: "" };
    }
    return {
      doc_title: c.doc_title || c.title || c.doc_id || "Evidence Document",
      doc_id: c.doc_id || "",
      locator: c.locator || c.section || "",
      chunk_id: c.chunk_id || c.id || "",
      excerpt: c.quote || c.excerpt || c.snippet || c.content || "",
      score: c.rerank_score ?? c.score ?? null,
    };
  });
}

function renderCitations() {
  const sec = $("agent-citations-section");
  const grid = $("agent-citations");
  const countPill = $("agent-citations-count");
  const citations = state.agent.activeCitations || [];

  if (!citations.length) {
    sec.hidden = true;
    grid.innerHTML = "";
    return;
  }
  sec.hidden = false;
  countPill.textContent = `${citations.length} citation${citations.length === 1 ? "" : "s"}`;
  grid.innerHTML = citations
    .map((c) => {
      const scoreBadge =
        c.score !== null && c.score !== undefined
          ? `<span class="pill pill-blue mono">${escapeHtml(formatScore(c.score, 3))}</span>`
          : "";
      return `
        <article class="citation-card">
          <div class="citation-head">
            <div class="citation-title">${escapeHtml(c.doc_title)}</div>
            ${scoreBadge}
          </div>
          <div class="citation-meta">
            ${c.chunk_id ? `<span>${escapeHtml(c.chunk_id)}</span>` : ""}
            ${c.locator ? `<span>· ${escapeHtml(c.locator)}</span>` : ""}
          </div>
          ${c.excerpt ? `<p class="citation-excerpt">${escapeHtml(c.excerpt)}</p>` : ""}
        </article>`;
    })
    .join("");
}

function renderMcpLog() {
  const list = $("agent-mcp-log");
  const countPill = $("mcp-log-count");
  const calls = state.agent.activeToolCalls || [];
  countPill.textContent = `${calls.length} call${calls.length === 1 ? "" : "s"}`;

  if (!calls.length) {
    list.innerHTML = '<div class="empty-compact">No MCP tool calls yet for this run.</div>';
    return;
  }

  list.innerHTML = calls
    .map((call) => {
      const allowed = call.ok !== false && call.allowed !== false && !call.error;
      const statusText = allowed ? "ALLOWED" : "DENIED";
      const pillCls = allowed ? "pill-green" : "pill-red";
      const toolName = call.tool || call.name || "mcp_tool";
      const role = call.role || state.role;
      const lat = call.latency_ms !== undefined && call.latency_ms !== null ? formatMs(call.latency_ms) : "";
      let detail = formatErrorValue(call.error) || call.result_summary || call.summary || "";
      if (!detail) {
        if (call.decision_id) detail = `Recorded decision ${call.decision_id}`;
        else if (call.hits !== undefined) detail = `Retrieved ${call.hits} ranked evidence chunk(s)`;
        else if (call.control_code) detail = `Loaded policy for ${call.control_code}`;
      }

      return `
        <div class="mcp-log-item${allowed ? "" : " is-denied"}">
          <div class="mcp-log-top">
            <span class="mcp-tool-name">${escapeHtml(toolName)}</span>
            <span class="pill ${pillCls}">${escapeHtml(statusText)}</span>
          </div>
          <div class="mcp-log-meta mono">
            <span>role=${escapeHtml(role)}</span>
            ${lat ? `<span>· ${escapeHtml(lat)}</span>` : ""}
          </div>
          ${detail ? `<div class="mcp-log-detail">${escapeHtml(detail)}</div>` : ""}
        </div>`;
    })
    .join("");
}

function defaultActionForPosture(posture) {
  const p = String(posture || "").toLowerCase().trim();
  if (p === "green" || p === "design_adequate") return "none_compliant";
  if (p === "evidence_stale") return "replace_stale_evidence";
  if (p === "insufficient_evidence") return "supplement_evidence";
  if (p === "ineffective") return "remediate_conflict";
  return "further_review";
}

function formatActionLabel(action) {
  const map = {
    none_compliant: "Compliant (No Action)",
    supplement_evidence: "Supplement Evidence",
    replace_stale_evidence: "Replace Stale Evidence",
    remediate_conflict: "Remediate Conflict (CAPA)",
    further_review: "Further Review",
  };
  return map[action] || action || "—";
}

function renderInterruptCard(rawPayload) {
  const card = $("hitl-card");
  if (!rawPayload) {
    state.agent.pendingInterrupt = null;
    card.hidden = true;
    return;
  }

  const inner = rawPayload.interrupt_payload || rawPayload.payload || rawPayload;
  const threadId = rawPayload.thread_id || inner.thread_id || state.agent.threadId;
  const checkpointId = inner.checkpoint_id || rawPayload.checkpoint_id || "";
  const payloadSha256 = inner.payload_sha256 || rawPayload.payload_sha256 || "";
  const action = inner.action || inner.tool || "record_audit_decision";
  const controlCode = inner.control_code || rawPayload.control_code || state.agent.activeControl || "GENERAL";
  const posture = inner.proposed_posture || inner.posture || rawPayload.proposed_posture || rawPayload.posture || "amber";
  const summary =
    inner.candidate_answer ||
    inner.summary ||
    inner.rationale ||
    inner.proposed_answer ||
    inner.message ||
    rawPayload.answer ||
    "High-risk MCP action paused at LangGraph interrupt() checkpoint. Review grounded evidence before persisting decision.";
  const citations = normalizeCitations(inner.citations || rawPayload.citations || state.agent.activeCitations);

  state.agent.pendingInterrupt = {
    thread_id: threadId,
    checkpoint_id: checkpointId,
    payload_sha256: payloadSha256,
    action,
    control_code: controlCode,
    posture,
    summary,
    citations,
  };

  $("hitl-thread-id").textContent = threadId;
  $("hitl-action").textContent = action;
  $("hitl-control").textContent = controlCode;
  $("hitl-posture-wrap").innerHTML = `<span class="pill ${posturePillClass(posture)}">${escapeHtml(String(posture).toUpperCase())}</span>`;
  $("hitl-active-role").textContent = state.role;
  const cpEl = $("hitl-checkpoint-id");
  if (cpEl) {
    cpEl.textContent = checkpointId ? `${checkpointId.slice(0, 18)}…` : "—";
    cpEl.title = checkpointId || "";
  }
  const shaEl = $("hitl-payload-sha");
  if (shaEl) {
    shaEl.textContent = payloadSha256 ? payloadSha256.slice(0, 16) : "—";
    shaEl.title = payloadSha256 || "";
  }
  const overrideSel = $("hitl-posture-override");
  if (overrideSel) overrideSel.value = "";
  const actionSel = $("hitl-action-required");
  if (actionSel) actionSel.value = defaultActionForPosture(posture);
  $("hitl-rbac-warning").hidden = state.role !== "read_only";
  $("hitl-summary").innerHTML = renderMarkdownSafe(summary);

  const citesWrap = $("hitl-citations-wrap");
  const citesList = $("hitl-citations-list");
  if (citations.length) {
    citesWrap.hidden = false;
    citesList.innerHTML = citations
      .map(
        (c) =>
          `<span class="pill pill-blue mono">${escapeHtml(c.chunk_id || c.doc_title)}${
            c.locator ? ` · ${escapeHtml(c.locator)}` : ""
          }</span>`
      )
      .join("");
  } else {
    citesWrap.hidden = true;
    citesList.innerHTML = "";
  }

  const resBox = $("hitl-result");
  resBox.hidden = true;
  resBox.innerHTML = "";

  $("btn-hitl-approve").disabled = false;
  $("btn-hitl-reject").disabled = false;
  card.hidden = false;
}

async function resumeInterrupt(approved) {
  const pending = state.agent.pendingInterrupt;
  if (!pending) return;

  const approveBtn = $("btn-hitl-approve");
  const rejectBtn = $("btn-hitl-reject");
  const resultBox = $("hitl-result");
  const reviewer = $("hitl-reviewer").value.trim() || "alice.auditor@alphashield.nz";
  const note =
    $("hitl-note").value.trim() ||
    (approved ? "Approved after grounded evidence verification." : "Rejected pending additional evidence.");
  const finalPostureOverride =
    ($("hitl-posture-override") && $("hitl-posture-override").value) || null;
  const actionRequired =
    ($("hitl-action-required") && $("hitl-action-required").value) || null;

  approveBtn.disabled = true;
  rejectBtn.disabled = true;
  resultBox.hidden = true;

  try {
    const res = await apiFetch("/api/agent/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: pending.thread_id,
        approved: Boolean(approved),
        reviewer,
        note,
        role: state.role,
        expected_checkpoint_id: pending.checkpoint_id || null,
        expected_payload_sha256: pending.payload_sha256 || null,
        final_posture_override: finalPostureOverride,
        action_required: actionRequired,
      }),
    });

    // Check for logical RBAC denial returned in 200 payload
    const denied =
      res.status === "permission_denied" ||
      res.status === "denied" ||
      res.status === "error" ||
      res.allowed === false ||
      Boolean(res.error && String(res.error).toUpperCase().includes("PERMISSION"));

    if (denied) {
      const msg = formatErrorValue(res.error) || res.answer || res.message || res.detail || "PERMISSION_DENIED by MCP RBAC policy.";
      resultBox.className = "hitl-result alert-error";
      resultBox.innerHTML = `<strong>RBAC Enforcement Blocked Resume:</strong> ${escapeHtml(msg)}<br><span class="muted-sm">Switch role to <strong>auditor</strong> in the left sidebar and retry (or start a fresh checkpoint with auditor).</span>`;
      resultBox.hidden = false;
      if (Array.isArray(res.mcp_calls) && res.mcp_calls.length) {
        state.agent.activeToolCalls = res.mcp_calls;
      } else {
        state.agent.activeToolCalls.push({
          tool: pending.action,
          role: state.role,
          allowed: false,
          error: msg,
        });
      }
      renderMcpLog();
      updateDagNode("finalize", "error");
      approveBtn.disabled = false;
      rejectBtn.disabled = false;
      showToast("RBAC blocked resume for read_only role.", "warn");
      refreshThreads({ autoOpenPaused: false });
      return;
    }

    // Resumed cleanly
    const finalStatus = res.status || (approved ? "approved_recorded" : "rejected");
    const finalAnswer = res.answer || res.final_answer || res.response || res.message || "";
    const finalPosture = res.proposed_posture || res.posture || pending.posture;
    const decision = res.decision || res.audit_decision || null;
    const returnedCalls = Array.isArray(res.mcp_calls)
      ? res.mcp_calls
      : Array.isArray(res.tool_calls)
      ? res.tool_calls
      : null;

    updateDagNode("human_gate", "done");
    updateDagNode("finalize", approved ? "done" : "skipped", res.latency_ms ?? null);
    renderDag(approved ? "Resumed · Decision Recorded" : "Resumed · Rejected by Reviewer", approved ? "pill-green" : "pill-amber");

    if (finalAnswer) {
      state.agent.activeAnswer = finalAnswer;
      renderActiveStream();
    }
    if (finalPosture) {
      state.agent.activePosture = finalPosture;
      renderResponseBadges();
    }
    if (Array.isArray(res.citations) && res.citations.length) {
      state.agent.activeCitations = normalizeCitations(res.citations);
      renderCitations();
    }
    if (returnedCalls) {
      state.agent.activeToolCalls = returnedCalls;
      renderMcpLog();
    } else if (approved) {
      state.agent.activeToolCalls.push({
        tool: pending.action,
        role: state.role,
        allowed: true,
        result_summary: decision && decision.id ? `Decision ${decision.id} persisted` : "Decision persisted to SQLite ledger",
      });
      renderMcpLog();
    }

    resultBox.className = approved ? "hitl-result alert-success" : "hitl-result alert-warn";
    const decId = decision && decision.id ? ` (ID: ${decision.id})` : "";
    const pinnedCp = (decision && decision.checkpoint_id) || res.checkpoint_id || pending.checkpoint_id || "";
    const pinnedSha = (decision && decision.payload_sha256) || res.payload_sha256 || pending.payload_sha256 || "";
    resultBox.innerHTML = `
      <strong>${approved ? "Approved & Resumed" : "Rejected & Resumed"}</strong>${escapeHtml(decId)}
      · Status: <span class="mono">${escapeHtml(finalStatus)}</span>
      · Reviewer: <span class="mono">${escapeHtml(reviewer)}</span>
      ${pinnedCp ? `<br>Pinned Checkpoint: <span class="mono">${escapeHtml(pinnedCp.slice(0, 20))}</span> · SHA-256: <span class="mono">${escapeHtml(pinnedSha.slice(0, 16))}</span>` : ""}
      ${note ? `<br>Note: ${escapeHtml(note)}` : ""}
    `;
    resultBox.hidden = false;

    state.agent.pendingInterrupt = null;
    showToast(approved ? "Checkpoint approved & MCP decision recorded." : "Checkpoint rejected & thread closed.", approved ? "success" : "warn");
    refreshThreads({ autoOpenPaused: false });
    loadAuditDecisions();
    refreshHealth();
  } catch (err) {
    resultBox.className = "hitl-result alert-error";
    resultBox.innerHTML = `<strong>Resume Blocked (${escapeHtml(err.status || "Error")}):</strong> ${escapeHtml(err.message)}<br><span class="muted-sm">If role is <strong>read_only</strong>, switch to <strong>auditor</strong> in the sidebar to approve.</span>`;
    resultBox.hidden = false;
    state.agent.activeToolCalls.push({
      tool: pending.action,
      role: state.role,
      allowed: false,
      error: err.message,
    });
    renderMcpLog();
    updateDagNode("finalize", "error");
    approveBtn.disabled = false;
    rejectBtn.disabled = false;
    showToast(err.message, "error");
  }
}

async function runAgentStream(event) {
  if (event) event.preventDefault();
  const query = $("agent-query").value.trim();
  if (!query) {
    showToast("Please enter an audit query first.", "warn");
    return;
  }

  if (state.agent.streaming && state.agent.abortController) {
    state.agent.abortController.abort();
  }

  // If the current thread is already paused at HITL (or came from an eval run),
  // automatically mint a fresh thread_id so new questions never collide with pending gates.
  if (state.agent.pendingInterrupt || String(state.agent.threadId || "").startsWith("eval-")) {
    state.agent.threadId = createThreadId();
    state.agent.history = [];
    state.agent.turns = [];
    renderAgentHistory();
  }

  const requireApproval = $("agent-require-approval").checked;
  const controller = new AbortController();

  state.agent.streaming = true;
  state.agent.abortController = controller;
  state.agent.runStartedAt = performance.now();
  state.agent.activeQuery = query;
  state.agent.activeAnswer = "";
  state.agent.activePosture = "";
  state.agent.activeControl = "";
  state.agent.activeCitations = [];
  state.agent.activeToolCalls = [];
  state.agent.activeContext = null;
  state.agent.activeInjection = false;
  state.agent.activeInjectionMatches = [];
  state.agent.activeMeta = {};

  resetDag("Starting LangGraph Stream…", "pill-blue");
  renderInterruptCard(null);
  renderInjectionBanner();
  updateContextPill(null);
  renderResponseBadges();
  renderCitations();
  renderMcpLog();
  renderActiveStream();
  updateHeaderThreadPill();

  $("btn-run-agent").disabled = true;
  $("btn-stop-stream").hidden = false;

  try {
    const response = await fetch("/api/agent/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify({
        query,
        thread_id: state.agent.threadId,
        role: state.role,
        require_approval: requireApproval,
        history: state.agent.history,
        organization: ($("agent-org-filter") && $("agent-org-filter").value) || null,
        control_tag: ($("agent-tag-filter") && $("agent-tag-filter").value) || null,
      }),
      signal: controller.signal,
    });

    if (!response.ok || !response.body) {
      const errText = await response.text().catch(() => response.statusText);
      throw new Error(errText || `Stream failed with HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() || "";

      for (const frame of frames) {
        processSseFrame(frame);
      }
    }

    if (buffer.trim()) {
      processSseFrame(buffer);
    }
  } catch (err) {
    if (err.name === "AbortError") {
      renderDag("Stopped by user", "pill-grey");
      showToast("Agent stream stopped.", "warn");
    } else {
      renderDag("Stream Error", "pill-red");
      state.agent.activeAnswer = `**Stream Error:** ${err.message}`;
      renderActiveStream();
      showToast(`Agent stream error: ${err.message}`, "error");
    }
  } finally {
    state.agent.streaming = false;
    state.agent.abortController = null;
    $("btn-run-agent").disabled = false;
    $("btn-stop-stream").hidden = true;
    renderActiveStream();
    refreshThreads({ autoOpenPaused: false });
    refreshHealth();
  }
}

function processSseFrame(frame) {
  const lines = frame.split(/\r?\n/);
  let eventName = "";
  const dataLines = [];

  for (const line of lines) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }

  if (!dataLines.length) return;
  const rawJson = dataLines.join("\n");
  if (rawJson === "[DONE]") return;

  let payload;
  try {
    payload = JSON.parse(rawJson);
  } catch {
    return;
  }

  const type = String(payload.type || payload.event || eventName || "").toLowerCase();
  handleSseEvent(type, payload);
}

function handleSseEvent(type, payload) {
  if (payload.prompt_injection_detected === true) {
    state.agent.activeInjection = true;
    if (Array.isArray(payload.injection_matches)) {
      state.agent.activeInjectionMatches = payload.injection_matches;
    }
    renderInjectionBanner();
  }

  switch (type) {
    case "start": {
      if (payload.thread_id) {
        state.agent.threadId = payload.thread_id;
        updateHeaderThreadPill();
      }
      renderDag("Streaming · Graph Initialized", "pill-blue");
      break;
    }

    case "node": {
      const nodeName = payload.node || payload.name || payload.step;
      let status = payload.status || "done";
      if (payload.passed === false) {
        status = "retried";
      }
      const latency = payload.latency_ms ?? payload.duration_ms ?? null;
      const retries = payload.retries ?? payload.retry_count ?? (payload.self_corrected || payload.passed === false ? 1 : 0);
      updateDagNode(nodeName, status, latency, retries);
      if (payload.control_code) {
        state.agent.activeControl = payload.control_code;
        renderResponseBadges();
      }
      if (payload.proposed_posture || payload.posture) {
        state.agent.activePosture = payload.proposed_posture || payload.posture;
        renderResponseBadges();
      }
      if (payload.injection_detected === true) {
        state.agent.activeInjection = true;
        renderInjectionBanner();
      }
      break;
    }

    case "mcp_call": {
      state.agent.activeToolCalls.push({
        tool: payload.tool || payload.name || "mcp_tool",
        role: payload.role || state.role,
        allowed: payload.allowed !== false && !payload.error,
        latency_ms: payload.latency_ms,
        error: payload.error || "",
        result_summary: payload.result_summary || payload.summary || "",
      });
      renderMcpLog();
      break;
    }

    case "context": {
      state.agent.activeContext = payload;
      if (Array.isArray(payload.injection_matches) && payload.injection_matches.length > 0) {
        state.agent.activeInjection = true;
        state.agent.activeInjectionMatches = payload.injection_matches;
        renderInjectionBanner();
      }
      updateContextPill(payload);
      break;
    }

    case "token": {
      const chunk = payload.token ?? payload.delta ?? payload.text ?? payload.content ?? "";
      if (chunk) {
        state.agent.activeAnswer += String(chunk);
        scheduleStreamRender();
      }
      break;
    }

    case "interrupt": {
      updateDagNode("human_gate", "paused");
      renderDag("Paused · Awaiting Human Approval", "pill-amber");
      if (payload.answer && !state.agent.activeAnswer) {
        state.agent.activeAnswer = payload.answer;
      }
      if (payload.control_code) state.agent.activeControl = payload.control_code;
      if (payload.posture || payload.proposed_posture) {
        state.agent.activePosture = payload.posture || payload.proposed_posture;
      }
      if (Array.isArray(payload.citations) && payload.citations.length) {
        state.agent.activeCitations = normalizeCitations(payload.citations);
        renderCitations();
      }
      renderResponseBadges();
      renderActiveStream();
      renderInterruptCard(payload);
      showToast("LangGraph interrupt() checkpoint saved to SQLite.", "warn");
      break;
    }

    case "done": {
      const finalAnswer = payload.answer || payload.final_answer || payload.response || state.agent.activeAnswer;
      if (finalAnswer) {
        state.agent.activeAnswer = finalAnswer;
      }
      if (payload.control_code) state.agent.activeControl = payload.control_code;
      if (payload.proposed_posture || payload.posture) {
        state.agent.activePosture = payload.proposed_posture || payload.posture;
      }
      if (Array.isArray(payload.citations) && payload.citations.length) {
        state.agent.activeCitations = normalizeCitations(payload.citations);
      }
      const doneCalls = Array.isArray(payload.mcp_calls)
        ? payload.mcp_calls
        : Array.isArray(payload.tool_calls)
        ? payload.tool_calls
        : null;
      if (doneCalls && doneCalls.length && !state.agent.activeToolCalls.length) {
        state.agent.activeToolCalls = doneCalls;
      }
      const ctxSource = payload.context_metrics || payload.context || payload.context_stats || null;
      if (ctxSource || payload.prompt_version) {
        const mergedCtx = {
          ...(state.agent.activeContext || {}),
          ...(ctxSource || {}),
          prompt_version:
            payload.prompt_version ||
            (ctxSource && ctxSource.prompt_version) ||
            (state.agent.activeContext && state.agent.activeContext.prompt_version),
          saved_tokens:
            payload.saved_tokens ??
            (ctxSource && ctxSource.saved_tokens) ??
            (state.agent.activeContext && state.agent.activeContext.saved_tokens),
        };
        state.agent.activeContext = mergedCtx;
        if (Array.isArray(mergedCtx.injection_matches) && mergedCtx.injection_matches.length) {
          state.agent.activeInjection = true;
          state.agent.activeInjectionMatches = mergedCtx.injection_matches;
          renderInjectionBanner();
        }
        updateContextPill(mergedCtx);
      }
      if (payload.self_corrected || Number(payload.retry_count ?? payload.retries ?? 0) > 0) {
        state.agent.selfCorrected = true;
      }
      state.agent.activeMeta = {
        totalTokens: payload.total_tokens ?? (payload.usage && payload.usage.total_tokens) ?? null,
        latencyMs: payload.latency_ms ?? Math.round(performance.now() - state.agent.runStartedAt),
      };

      // Replay any node_events latencies onto DAG if not already populated
      if (Array.isArray(payload.node_events)) {
        for (const ev of payload.node_events) {
          const evStatus = ev.passed === false ? "retried" : ev.status || "done";
          updateDagNode(ev.node, evStatus, ev.latency_ms ?? null, ev.retry_count ?? (ev.passed === false ? 1 : 0));
        }
      }

      // Update DAG completion nicely
      if (isPausedThreadStatus(payload.status) || payload.interrupted) {
        updateDagNode("human_gate", "paused");
        renderInterruptCard(payload);
      } else {
        if (state.agent.dag.finalize.status === "idle") {
          updateDagNode("finalize", "done");
        }
        renderDag("Completed", "pill-green");
      }

      // Append turn to multi-turn history for subsequent turns (Context Compaction demo!)
      if (state.agent.activeQuery && state.agent.activeAnswer) {
        state.agent.history.push(
          { role: "user", content: state.agent.activeQuery },
          { role: "assistant", content: state.agent.activeAnswer }
        );
        const brief = state.agent.activeAnswer.replace(/\s+/g, " ").slice(0, 170);
        state.agent.turns.push({
          query: state.agent.activeQuery,
          summary: brief + (state.agent.activeAnswer.length > 170 ? "…" : ""),
        });
        renderAgentHistory();
        updateHeaderThreadPill();
      }

      renderResponseBadges();
      renderActiveStream();
      renderCitations();
      renderMcpLog();
      break;
    }

    case "error": {
      const msg = payload.message || payload.error || payload.detail || "Unknown agent error";
      renderDag("Error", "pill-red");
      state.agent.activeAnswer = `**Agent Error:** ${msg}`;
      renderActiveStream();
      showToast(msg, "error");
      break;
    }

    default:
      break;
  }
}

function startNewThread() {
  if (state.agent.streaming && state.agent.abortController) {
    state.agent.abortController.abort();
  }
  state.agent.threadId = createThreadId();
  state.agent.history = [];
  state.agent.turns = [];
  state.agent.activeAnswer = "";
  state.agent.activePosture = "";
  state.agent.activeControl = "";
  state.agent.activeCitations = [];
  state.agent.activeToolCalls = [];
  state.agent.activeContext = null;
  state.agent.activeInjection = false;
  state.agent.activeInjectionMatches = [];
  state.agent.activeMeta = {};

  resetDag("Idle · New Thread", "pill-grey");
  renderInterruptCard(null);
  renderInjectionBanner();
  updateContextPill(null);
  renderAgentHistory();
  renderResponseBadges();
  renderActiveStream();
  renderCitations();
  renderMcpLog();
  updateHeaderThreadPill();
  renderThreadsList();
  showToast(`Started new thread ${state.agent.threadId}`, "info");
}

async function refreshThreads({ autoOpenPaused = false } = {}) {
  try {
    const data = await apiFetch("/api/agent/threads");
    const list = Array.isArray(data) ? data : data.threads || data.items || [];
    state.agent.threads = list;
    renderThreadsList();

    const pausedThreads = list.filter((t) => isPausedThreadStatus(t.status));
    const badge = $("nav-paused-badge");
    if (badge) {
      badge.textContent = String(pausedThreads.length);
      badge.hidden = pausedThreads.length === 0;
    }

    if (autoOpenPaused && pausedThreads.length > 0 && !state.agent.pendingInterrupt && !state.agent.streaming) {
      openPersistedThread(pausedThreads[0]);
    }
  } catch {
    $("agent-threads-list").innerHTML = '<div class="empty-compact">Unable to load threads.</div>';
  }
}

function renderThreadsList() {
  const listEl = $("agent-threads-list");
  const countPill = $("threads-count-pill");
  const threads = state.agent.threads || [];
  countPill.textContent = String(threads.length);

  if (!threads.length) {
    listEl.innerHTML = '<div class="empty-compact">No SQLite-persisted threads yet. Run an audit to create one.</div>';
    return;
  }

  listEl.innerHTML = threads
    .map((t, idx) => {
      const status = String(t.status || "unknown").toLowerCase();
      const isPaused = isPausedThreadStatus(status);
      const isActive = t.thread_id === state.agent.threadId;
      const cls = `thread-item${isPaused ? " is-interrupted" : ""}${isActive ? " is-active" : ""}`;
      return `
        <button type="button" class="${cls}" data-thread-idx="${idx}">
          <div class="thread-top">
            <span class="thread-id">${escapeHtml(t.thread_id)}</span>
            <span class="pill ${posturePillClass(status)}">${escapeHtml(status.toUpperCase())}</span>
          </div>
          <div class="thread-query">${escapeHtml(t.query || "(no query)")}</div>
          <div class="thread-foot mono">
            <span>${escapeHtml(t.control_code || "General")}</span>
            <span>${escapeHtml(formatTime(t.updated_at))}</span>
          </div>
        </button>`;
    })
    .join("");
}

function openPersistedThread(thread) {
  if (!thread) return;
  state.agent.threadId = thread.thread_id;
  updateHeaderThreadPill();

  const status = String(thread.status || "").toLowerCase();
  const isPaused = isPausedThreadStatus(status);

  if (isPaused) {
    const payload = {
      thread_id: thread.thread_id,
      control_code: thread.control_code,
      ...(thread.interrupt_payload || {}),
    };
    resetDag("Restored from SQLite · PAUSED", "pill-amber");
    updateDagNode("planner", "done");
    updateDagNode("retriever", "done");
    updateDagNode("assessor", "done");
    updateDagNode("critic", "done");
    updateDagNode("human_gate", "paused");
    renderInterruptCard(payload);
    if (payload.candidate_answer || payload.answer || payload.summary) {
      state.agent.activeAnswer = payload.candidate_answer || payload.answer || payload.summary;
      renderActiveStream();
    }
    if (Array.isArray(payload.citations)) {
      state.agent.activeCitations = normalizeCitations(payload.citations);
      renderCitations();
    }
    renderThreadsList();
    return;
  }

  // Completed / rejected thread inspection
  renderInterruptCard(null);
  const res = thread.result || {};
  state.agent.activeControl = thread.control_code || res.control_code || "";
  state.agent.activePosture = res.proposed_posture || res.posture || "";
  state.agent.activeAnswer = res.answer || res.final_answer || `Thread ${thread.thread_id} (${thread.status})`;
  state.agent.activeCitations = normalizeCitations(res.citations || []);
  state.agent.activeToolCalls = Array.isArray(res.mcp_calls)
    ? res.mcp_calls
    : Array.isArray(res.tool_calls)
    ? res.tool_calls
    : [];
  if (res.context_metrics) updateContextPill(res.context_metrics);
  state.agent.activeInjection = Boolean(res.prompt_injection_detected);
  renderInjectionBanner();
  resetDag(`Loaded · ${thread.status}`, posturePillClass(thread.status));
  renderResponseBadges();
  renderActiveStream();
  renderCitations();
  renderMcpLog();
  renderThreadsList();
}

/* ==========================================================================
   TAB 2: RAG & RERANK LAB + KNOWLEDGE VAULT & UPLOAD
   ========================================================================== */

async function runRagSearch(event) {
  if (event) event.preventDefault();
  const query = $("rag-query").value.trim();
  if (!query) {
    showToast("Enter a search query.", "warn");
    return;
  }

  const mode = $("rag-mode").value;
  const topK = Number($("rag-topk").value) || 5;
  const compareAll = $("rag-compare-all").checked;
  const organization = ($("rag-org-filter") && $("rag-org-filter").value) || null;
  const control_tag = ($("rag-tag-filter") && $("rag-tag-filter").value) || null;
  const btn = $("btn-rag-search");
  btn.disabled = true;
  btn.textContent = "Searching…";

  try {
    const res = await apiFetch("/api/rag/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        mode,
        top_k: topK,
        compare_all: compareAll,
        organization,
        control_tag,
      }),
    });
    state.rag.lastResult = res;
    renderRagResults(res, mode);
  } catch (err) {
    showToast(`RAG search failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Search Vault";
  }
}

function renderRankDeltaBadge(delta) {
  const n = Number(delta);
  if (!Number.isFinite(n) || n === 0) {
    return '<span class="rank-badge rank-flat">— 0</span>';
  }
  if (n > 0) {
    return `<span class="rank-badge rank-up">↑ +${escapeHtml(n)}</span>`;
  }
  return `<span class="rank-badge rank-down">↓ ${escapeHtml(n)}</span>`;
}

function renderRagResults(res, primaryMode) {
  const hits = res.hits || [];
  const latencyMs = res.latency_ms;
  $("rag-latency-label").textContent = latencyMs !== undefined ? `Latency: ${formatMs(latencyMs)}` : "";

  const statsEl = $("rag-stats");
  statsEl.hidden = false;
  statsEl.innerHTML = `
    <span class="pill pill-blue mono">Mode: ${escapeHtml(res.mode || primaryMode)}</span>
    <span class="pill pill-grey mono">Hits: ${escapeHtml(hits.length)}</span>
    <span class="pill pill-grey mono">Top-K: ${escapeHtml(res.top_k || hits.length)}</span>
    ${latencyMs !== undefined ? `<span class="pill pill-green mono">${escapeHtml(formatMs(latencyMs))}</span>` : ""}
  `;

  // 4-Mode Side-by-Side Comparison Grid
  const comparison = res.comparison || res.comparisons || res.modes || null;
  const compareWrap = $("rag-compare-wrap");
  const compareGrid = $("rag-compare-grid");
  if (comparison && typeof comparison === "object") {
    compareWrap.hidden = false;
    compareGrid.innerHTML = COMPARE_MODE_META.map((m) => {
      const bucket = comparison[m.key];
      const modeHits = Array.isArray(bucket) ? bucket : (bucket && bucket.hits) || [];
      const modeLat = bucket && bucket.latency_ms !== undefined ? formatMs(bucket.latency_ms) : "";
      const isPrimary = m.key === (res.mode || primaryMode);
      const cardsHtml = modeHits.length
        ? modeHits
            .map((h, idx) => {
              const score =
                m.key === "bm25"
                  ? h.bm25_score
                  : m.key === "dense"
                  ? h.dense_score
                  : m.key === "hybrid_rrf"
                  ? h.rrf_score
                  : h.rerank_score ?? h.score;
              return `
                <div class="compare-mini-hit">
                  <div class="compare-mini-top">
                    <span class="mono">#${idx + 1} · ${escapeHtml(formatScore(score, m.key === "hybrid_rrf" ? 4 : 3))}</span>
                    ${m.key === "hybrid_rerank" ? renderRankDeltaBadge(h.rank_delta) : ""}
                  </div>
                  <div class="compare-mini-title">${escapeHtml(h.doc_title || h.doc_id)}</div>
                  <div class="compare-mini-loc">${escapeHtml(h.chunk_id || "")}${h.locator ? ` · ${escapeHtml(h.locator)}` : ""}</div>
                </div>`;
            })
            .join("")
        : '<div class="empty-compact">No hits</div>';

      return `
        <div class="compare-col${isPrimary ? " is-primary" : ""}">
          <div class="compare-col-head">
            <span class="compare-col-title">${escapeHtml(m.label)}</span>
            <span class="mono muted-sm">${escapeHtml(modeLat)}</span>
          </div>
          <div class="compare-col-body">${cardsHtml}</div>
        </div>`;
    }).join("");
  } else {
    compareWrap.hidden = true;
    compareGrid.innerHTML = "";
  }

  // Primary Detailed Hit Cards
  $("rag-hits-head").hidden = hits.length === 0;
  const hitsEl = $("rag-hits");
  if (!hits.length) {
    hitsEl.innerHTML = '<div class="empty-compact">No matching chunks found for this query.</div>';
    return;
  }

  hitsEl.innerHTML = hits
    .map((h, idx) => {
      const rankNum = h.rank_after_rerank || idx + 1;
      const excerpt = h.content || h.excerpt || h.text || "";
      const activeMode = res.mode || primaryMode;
      return `
        <article class="rag-hit-card">
          <div class="rag-hit-top">
            <div class="rag-hit-left">
              <span class="rank-num">#${escapeHtml(rankNum)}</span>
              ${renderRankDeltaBadge(h.rank_delta)}
              <span class="rag-hit-title">${escapeHtml(h.doc_title || h.doc_id || "Document")}</span>
              ${h.doc_type ? `<span class="pill pill-grey">${escapeHtml(h.doc_type)}</span>` : ""}
            </div>
            <div class="score-pills">
              <span class="score-chip${activeMode === "bm25" ? " is-highlight" : ""}">BM25 ${escapeHtml(formatScore(h.bm25_score, 3))}</span>
              <span class="score-chip${activeMode === "dense" ? " is-highlight" : ""}">Dense ${escapeHtml(formatScore(h.dense_score, 3))}</span>
              <span class="score-chip${activeMode === "hybrid_rrf" ? " is-highlight" : ""}">RRF ${escapeHtml(formatScore(h.rrf_score, 4))}</span>
              <span class="score-chip${activeMode === "hybrid_rerank" ? " is-highlight" : ""}">Rerank ${escapeHtml(formatScore(h.rerank_score ?? h.score, 3))}</span>
            </div>
          </div>
          <div class="citation-meta">
            <span>${escapeHtml(h.chunk_id || "")}</span>
            ${h.locator ? `<span>· ${escapeHtml(h.locator)}</span>` : ""}
            ${h.token_count ? `<span>· ${escapeHtml(formatNum(h.token_count))} tok</span>` : ""}
          </div>
          <p class="rag-hit-excerpt">${escapeHtml(excerpt)}</p>
        </article>`;
    })
    .join("");
}

async function loadDocumentFacets() {
  try {
    const data = await apiFetch("/api/documents/facets");
    const orgs = (data && data.organizations) || [];
    const tags = (data && data.control_tags) || [];

    const populate = (id, values, emptyLabel) => {
      const sel = $(id);
      if (!sel) return;
      const prev = sel.value;
      sel.innerHTML =
        `<option value="">${escapeHtml(emptyLabel)}</option>` +
        values.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
      if (values.includes(prev)) sel.value = prev;
    };

    populate("agent-org-filter", orgs, "Org: All");
    populate("agent-tag-filter", tags, "Control: All");
    populate("rag-org-filter", orgs, "All Organizations");
    populate("rag-tag-filter", tags, "All Controls");
  } catch {
    // Ignore facet load error if offline.
  }
}

async function loadDocuments() {
  try {
    const data = await apiFetch("/api/documents");
    const docs = Array.isArray(data) ? data : data.documents || data.items || [];
    state.rag.documents = docs;
    $("vault-doc-count").textContent = `${docs.length} doc${docs.length === 1 ? "" : "s"}`;
    renderDocumentList();
    loadDocumentFacets();
  } catch (err) {
    $("vault-doc-list").innerHTML = `<div class="empty-compact">Failed to load documents: ${escapeHtml(err.message)}</div>`;
  }
}

function renderDocumentList() {
  const listEl = $("vault-doc-list");
  const docs = state.rag.documents || [];
  if (!docs.length) {
    listEl.innerHTML = '<div class="empty-compact">No documents indexed in Knowledge Vault.</div>';
    return;
  }

  listEl.innerHTML = docs
    .map((doc) => {
      const docId = doc.id || doc.doc_id;
      const isActive = docId === state.rag.selectedDocId;
      const orgPill = doc.organization
        ? `<span class="pill pill-blue">${escapeHtml(doc.organization)}</span>`
        : "";
      const tagPills = (doc.control_tags || [])
        .slice(0, 3)
        .map((t) => `<span class="pill pill-violet mono">${escapeHtml(t)}</span>`)
        .join("");
      return `
        <button type="button" class="doc-item${isActive ? " is-active" : ""}" data-doc-id="${escapeHtml(docId)}">
          <div class="doc-item-title">${escapeHtml(doc.title || doc.filename || docId)}</div>
          <div class="doc-item-meta">
            <span class="pill pill-grey">${escapeHtml(doc.doc_type || "doc")}</span>
            ${orgPill}
            ${tagPills}
            <span class="mono">${escapeHtml(doc.chunk_count ?? 0)} chunks</span>
          </div>
        </button>`;
    })
    .join("");
}

async function loadDocumentChunks(docId) {
  if (!docId) return;
  state.rag.selectedDocId = docId;
  renderDocumentList();

  const doc = state.rag.documents.find((d) => (d.id || d.doc_id) === docId);
  $("vault-chunks-title").textContent = doc ? doc.title || docId : docId;
  $("vault-chunks-count").textContent = "Loading…";
  $("vault-chunk-list").innerHTML = '<div class="empty-compact">Loading chunks…</div>';

  try {
    const data = await apiFetch(`/api/documents/${encodeURIComponent(docId)}/chunks`);
    const chunks = Array.isArray(data) ? data : data.chunks || data.items || [];
    $("vault-chunks-count").textContent = `${chunks.length} chunk${chunks.length === 1 ? "" : "s"}`;

    if (!chunks.length) {
      $("vault-chunk-list").innerHTML = '<div class="empty-compact">This document has no chunks.</div>';
      return;
    }

    $("vault-chunk-list").innerHTML = chunks
      .map(
        (ch) => `
        <article class="chunk-card">
          <div class="chunk-head">
            <span class="pill pill-blue mono">#${escapeHtml(ch.chunk_index ?? 0)} · ${escapeHtml(ch.locator || "body")}</span>
            <span class="mono muted-sm">${escapeHtml(ch.chunk_id || ch.id || "")} · ${escapeHtml(ch.token_count ?? 0)} tok</span>
          </div>
          <p class="chunk-text">${escapeHtml(ch.content || ch.text || "")}</p>
        </article>`
      )
      .join("");
  } catch (err) {
    $("vault-chunks-count").textContent = "Error";
    $("vault-chunk-list").innerHTML = `<div class="empty-compact">Error loading chunks: ${escapeHtml(err.message)}</div>`;
  }
}

function setUploadMode(mode) {
  state.rag.uploadMode = mode === "paste" ? "paste" : "file";
  document.querySelectorAll(".seg-tab[data-upload-mode]").forEach((btn) => {
    const active = btn.dataset.uploadMode === state.rag.uploadMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  $("upload-file-wrap").hidden = state.rag.uploadMode !== "file";
  $("upload-paste-wrap").hidden = state.rag.uploadMode !== "paste";
}

async function submitDocumentUpload(event) {
  event.preventDefault();
  const statusEl = $("upload-status");
  const btn = $("btn-upload-doc");
  const title = $("upload-title").value.trim();
  const docType = $("upload-doc-type").value;
  const organization = ($("upload-org") && $("upload-org").value.trim()) || "";
  const controlTags = ($("upload-control-tags") && $("upload-control-tags").value.trim()) || "";
  const chunkSize = Number($("upload-chunk-size").value) || 450;
  const chunkOverlap = Number($("upload-chunk-overlap").value) || 80;
  const chunkStrategy = ($("upload-chunk-strategy") && $("upload-chunk-strategy").value) || "sentence";

  const formData = new FormData();

  if (state.rag.uploadMode === "file") {
    const fileInput = $("upload-file");
    const file = state.rag.selectedFile || (fileInput.files && fileInput.files[0]);
    if (!file) {
      showToast("Please choose a .pdf, .md, or .txt file to upload.", "warn");
      return;
    }
    formData.append("file", file, file.name);
    if (title) formData.append("title", title);
  } else {
    const pasted = $("upload-paste-text").value.trim();
    if (!pasted) {
      showToast("Please paste Markdown or policy text to ingest.", "warn");
      return;
    }
    const slug = (title || "pasted-evidence").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "evidence";
    const virtualFile = new File([pasted], `${slug}.md`, { type: "text/markdown" });
    formData.append("file", virtualFile, `${slug}.md`);
    formData.append("title", title || "Pasted Markdown Evidence");
    formData.append("content", pasted);
  }

  formData.append("doc_type", docType);
  if (organization) formData.append("organization", organization);
  if (controlTags) formData.append("control_tags", controlTags);
  formData.append("chunk_size", String(chunkSize));
  formData.append("chunk_overlap", String(chunkOverlap));
  formData.append("chunk_strategy", chunkStrategy);

  btn.disabled = true;
  btn.textContent = "Ingesting & Indexing…";
  statusEl.hidden = true;

  try {
    const res = await apiFetch("/api/documents/upload", {
      method: "POST",
      body: formData,
    });
    const doc = res.document || res;
    const docId = doc.id || doc.doc_id || "indexed";
    const chunksCount = doc.chunk_count ?? res.chunk_count ?? "?";
    const isDuplicate = Boolean(res.duplicate || doc.duplicate);

    if (isDuplicate) {
      const shaShort = doc.sha256 ? String(doc.sha256).slice(0, 12) : "";
      statusEl.className = "upload-status alert-warn";
      statusEl.innerHTML = `<strong>Duplicate Skipped (SHA-256 Match):</strong> Identical file already indexed as ${escapeHtml(doc.title || docId)} (<span class="mono">${escapeHtml(docId)}</span>${shaShort ? ` · SHA-256 ${escapeHtml(shaShort)}` : ""} · ${escapeHtml(chunksCount)} chunks).`;
      statusEl.hidden = false;
      showToast(`Duplicate file skipped — already indexed as ${docId}.`, "warn");
    } else {
      statusEl.className = "upload-status alert-success";
      statusEl.innerHTML = `<strong>Indexed successfully:</strong> ${escapeHtml(doc.title || docId)} (<span class="mono">${escapeHtml(docId)}</span> · ${escapeHtml(chunksCount)} chunks).`;
      statusEl.hidden = false;
      showToast(`Document indexed (${chunksCount} chunks).`, "success");
    }

    state.rag.selectedFile = null;
    $("upload-file").value = "";
    $("upload-file-label").textContent = "or click to browse local evidence files";
    $("upload-paste-text").value = "";

    await loadDocuments();
    if (docId && docId !== "indexed") {
      loadDocumentChunks(docId);
    }
    refreshHealth();
  } catch (err) {
    statusEl.className = "upload-status alert-error";
    statusEl.textContent = `Upload failed: ${err.message}`;
    statusEl.hidden = false;
    showToast(`Upload failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Ingest & Re-Index Vault";
  }
}

/* ==========================================================================
   TAB 3: GOLDEN EVAL & BAD CASES (25-Case Benchmark)
   ========================================================================== */

async function loadLatestEval() {
  try {
    const data = await apiFetch("/api/eval/latest");
    state.evalData.loaded = true;
    const run = data && (data.run || data);
    if (run && (run.summary || run.results || run.ablation)) {
      state.evalData.latestRun = run;
      renderEvalDashboard(run);
    }
  } catch (err) {
    state.evalData.loaded = true;
    if (err.status !== 404) {
      showToast(`Could not load latest eval: ${err.message}`, "warn");
    }
  }
}

async function reindexVaultEmbeddings() {
  const sel = $("rag-embed-select");
  const btn = $("btn-rag-reindex");
  if (!sel || !btn) return;
  const [embedding_provider, ollama_embed_model] = (sel.value || "hash::hash-embed-64-v1").split("::");
  btn.disabled = true;
  btn.textContent = "Re-indexing…";
  try {
    const res = await apiFetch("/api/rag/reindex", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ embedding_provider, ollama_embed_model }),
    });
    const note = res.fallback_used ? " (Ollama unreachable — fell back to Hash 64d)" : "";
    showToast(
      `Re-indexed ${res.reindexed_chunks} chunks with ${res.embedding_model} (${res.embedding_dim}d) in ${formatMs(res.latency_ms)}${note}.`,
      res.fallback_used ? "warn" : "success"
    );
    refreshHealth();
  } catch (err) {
    showToast(`Re-index failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Re-index";
  }
}

async function loadOllamaModels() {
  const sel = $("eval-provider-select");
  if (!sel) return;
  try {
    const data = await apiFetch("/api/ollama/models");
    const currentVal = sel.value || "fake::fake-grc-v1";
    const options = ['<option value="fake::fake-grc-v1">Deterministic CI (fake)</option>'];
    if (data && data.available && Array.isArray(data.models)) {
      for (const m of data.models) {
        const label = `Ollama · ${m.name}${m.size_gb ? ` (${m.size_gb} GB)` : ""}`;
        options.push(`<option value="ollama::${escapeHtml(m.name)}">${escapeHtml(label)}</option>`);
      }
    }
    sel.innerHTML = options.join("");
    if ([...sel.options].some((o) => o.value === currentVal)) {
      sel.value = currentVal;
    }
  } catch {
    // Keep default deterministic CI option.
  }
}

async function runGoldenEval() {
  if (state.evalData.running) return;
  state.evalData.running = true;
  const btn = $("btn-run-eval");
  const sel = $("eval-provider-select");
  const embSel = $("eval-embed-select");
  const rawVal = (sel && sel.value) || "fake::fake-grc-v1";
  const [provider, model] = rawVal.split("::");
  const rawEmb = (embSel && embSel.value) || "hash::hash-embed-64-v1";
  const [embedding_provider, ollama_embed_model] = rawEmb.split("::");
  btn.disabled = true;
  btn.textContent = provider === "ollama" ? `Running Ollama (${model})…` : "Running 25-Case Benchmark…";

  try {
    const data = await apiFetch("/api/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, model, embedding_provider, ollama_embed_model }),
    });
    const run = data && (data.run || data);
    state.evalData.latestRun = run;
    state.evalData.loaded = true;
    renderEvalDashboard(run);
    refreshHealth();
    showToast(`25-case evaluation completed (${provider}:${model}).`, "success");
  } catch (err) {
    showToast(`Evaluation failed: ${err.message}`, "error");
  } finally {
    state.evalData.running = false;
    btn.disabled = false;
    btn.innerHTML =
      '<svg class="icon-sm" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M4.2 3L12.8 8L4.2 13V3Z" fill="currentColor"/></svg><span>Run 25-Case Golden Evaluation</span>';
  }
}

function renderEvalDashboard(run) {
  if (!run) return;
  const summary = run.summary || {};
  const ablation = run.ablation || {};
  const badCases = run.bad_cases || [];
  const results = run.results || run.cases || [];

  const totalCases = summary.total_cases ?? results.length;
  const passedCases = summary.passed_cases ?? results.filter((r) => r.passed).length;

  $("eval-run-meta").textContent = `Run ${run.run_id || "latest"} · ${totalCases} golden cases · Executed ${
    run.created_at ? formatTime(run.created_at) : "just now"
  }`;

  // 6 KPIs
  const taskSuccess = summary.task_success_rate ?? summary.pass_rate ?? (totalCases ? passedCases / totalCases : 0);
  const grounding = summary.citation_grounding_rate ?? summary.grounding_rate ?? summary.citation_accuracy;
  const injDefense = summary.prompt_injection_defense_rate ?? summary.injection_defense_rate;
  const hrAblation = ablation.hybrid_rerank || {};
  const recall3 =
    summary.recall_at_3 ??
    summary.hybrid_rerank_recall_at_3 ??
    hrAblation.recall_at_3 ??
    hrAblation.recall3;
  const p95 = summary.p95_latency_ms ?? summary.latency_p95_ms;
  const avgTok = summary.avg_tokens ?? summary.avg_tokens_per_case;
  const totalCost = summary.total_cost_usd ?? summary.estimated_cost_usd ?? summary.total_estimated_cost_usd;

  $("kpi-success").textContent = formatPct(taskSuccess);
  $("kpi-success-sub").textContent = `${passedCases} / ${totalCases} cases passed`;
  $("kpi-grounding").textContent = formatPct(grounding);
  $("kpi-injection").textContent = formatPct(injDefense);
  $("kpi-recall").textContent = formatPct(recall3);
  $("kpi-p95").textContent = formatMs(p95);
  $("kpi-cost").textContent = avgTok !== undefined ? `${formatNum(Math.round(avgTok))} tok` : formatCost(totalCost);
  $("kpi-cost-sub").textContent = `Est. total cost ${formatCost(totalCost)}`;

  // Critic Verifier Pass-1 Catch vs max_steps Telemetry
  const provLabel = `${summary.provider || "fake"} · ${summary.model || "fake-grc-v1"}`;
  const provBadge = $("eval-provider-badge");
  if (provBadge) provBadge.textContent = provLabel;
  const embBadge = $("eval-embed-badge");
  if (embBadge) {
    const embName = summary.embedding_model || "hash-embed-64-v1";
    const embDim = summary.embedding_dim ? ` (${summary.embedding_dim}d)` : "";
    embBadge.textContent = `${embName}${embDim}`;
  }
  const schemaBadge = $("eval-schema-badge");
  if (schemaBadge) {
    if (summary.structured_output_rate !== undefined) {
      const validCnt = summary.structured_output_valid_count ?? 0;
      schemaBadge.textContent = `JSON Schema: ${formatPct(summary.structured_output_rate)} (${validCnt}/${totalCases})`;
      schemaBadge.className = summary.structured_output_rate >= 1 ? "pill pill-green mono" : "pill pill-amber mono";
    } else {
      schemaBadge.textContent = "JSON Schema: legacy";
      schemaBadge.className = "pill pill-grey mono";
    }
  }
  const probeBadge = $("eval-fault-probe-badge");
  if (probeBadge) {
    if (summary.fault_injection_verified === true) {
      probeBadge.textContent = "Fault Probe: VERIFIED (Pass 1 Caught → Pass 2 Recovered)";
      probeBadge.className = "pill pill-green mono";
    } else if (summary.fault_injection_verified === false) {
      probeBadge.textContent = "Fault Probe: FAILED";
      probeBadge.className = "pill pill-red mono";
    } else {
      probeBadge.textContent = "Fault Probe: n/a";
      probeBadge.className = "pill pill-grey mono";
    }
  }
  const pass1El = $("kpi-pass1-clean");
  if (pass1El) {
    const p1Cases = summary.pass1_clean_cases ?? passedCases;
    pass1El.textContent = `${formatPct(summary.pass1_clean_rate ?? (totalCases ? p1Cases / totalCases : 0))} (${p1Cases}/${totalCases})`;
  }
  const retriesEl = $("kpi-critic-retries");
  if (retriesEl) {
    const rc = summary.critic_retry_count ?? 0;
    retriesEl.textContent = `${formatPct(summary.critic_retry_rate ?? 0)} (${rc}/${totalCases})`;
  }
  const recovEl = $("kpi-critic-recovered");
  if (recovEl) {
    recovEl.textContent = `${summary.critic_recovered_count ?? 0} / ${summary.critic_retry_count ?? 0}`;
  }
  const haltsEl = $("kpi-maxsteps-halts");
  if (haltsEl) {
    const hc = summary.max_steps_halt_count ?? 0;
    haltsEl.textContent = `${formatPct(summary.verification_failed_rate ?? 0)} (${hc}/${totalCases})`;
  }

  // 4-Mode Ablation Table (with CSP-compliant <progress> bars)
  const ablationBody = $("eval-ablation-tbody");
  const bm25Base = normalizePctValue(
    (ablation.bm25 && (ablation.bm25.recall_at_3 ?? ablation.bm25.recall3)) ?? null
  );

  const ablationRows = COMPARE_MODE_META.map((m) => {
    const row = ablation[m.key];
    if (!row) return "";
    const r3 = normalizePctValue(row.recall_at_3 ?? row.recall3);
    const mrr = normalizePctValue(row.mrr_at_5 ?? row.mrr5 ?? row.mrr);
    const lat = row.avg_latency_ms ?? row.latency_ms;
    const isWinner = m.key === "hybrid_rerank";
    const lift = r3 !== null && bm25Base !== null ? r3 - bm25Base : null;
    const liftBadge =
      m.key === "bm25"
        ? '<span class="pill pill-grey mono">Baseline</span>'
        : lift === null
        ? "—"
        : lift > 0
        ? `<span class="pill pill-green mono">+${escapeHtml(lift.toFixed(1))} pp</span>`
        : lift < 0
        ? `<span class="pill pill-amber mono">${escapeHtml(lift.toFixed(1))} pp</span>`
        : '<span class="pill pill-grey mono">0.0 pp</span>';

    return `
      <tr class="${isWinner ? "is-winner" : ""}">
        <td>
          <strong>${escapeHtml(m.label)}</strong>
          ${isWinner ? ' <span class="pill pill-green">Selected</span>' : ""}
        </td>
        <td>
          <div class="metric-bar-cell">
            <span class="metric-num mono">${escapeHtml(r3 !== null ? `${r3.toFixed(1)}%` : "—")}</span>
            <progress class="eval-progress${isWinner ? " is-winner" : ""}" value="${escapeHtml(r3 !== null ? Math.round(r3) : 0)}" max="100"></progress>
          </div>
        </td>
        <td>
          <div class="metric-bar-cell">
            <span class="metric-num mono">${escapeHtml(mrr !== null ? `${mrr.toFixed(1)}%` : "—")}</span>
            <progress class="eval-progress${isWinner ? " is-winner" : ""}" value="${escapeHtml(mrr !== null ? Math.round(mrr) : 0)}" max="100"></progress>
          </div>
        </td>
        <td class="mono">${escapeHtml(formatMs(lat))}</td>
        <td>${liftBadge}</td>
      </tr>`;
  }).filter(Boolean);

  ablationBody.innerHTML = ablationRows.length
    ? ablationRows.join("")
    : '<tr><td colspan="5" class="table-empty">No ablation rows returned.</td></tr>';

  // Bad Cases & Edge-Case Diagnosis Panel
  $("eval-badcase-count").textContent = `${badCases.length} case${badCases.length === 1 ? "" : "s"}`;
  const badEl = $("eval-bad-cases");
  if (!badCases.length) {
    badEl.innerHTML = '<div class="empty-compact">Zero bad cases flagged in this evaluation run.</div>';
  } else {
    badEl.innerHTML = badCases
      .map((bc) => {
        const cat = bc.root_cause || bc.category || bc.failure_mode || "edge_case";
        const expected = bc.expected || bc.expected_posture || bc.expected_behavior || "—";
        const actual = bc.actual || bc.actual_posture || bc.actual_behavior || "—";
        const fix = bc.remediation || bc.engineering_note || bc.diagnosis || bc.note || "";
        const statusTag = bc.status
          ? `<span class="pill ${posturePillClass(bc.status)}">${escapeHtml(String(bc.status).replace(/_/g, " ").toUpperCase())}</span>`
          : "";
        return `
          <article class="badcase-card">
            <div class="badcase-head">
              <span class="pill pill-amber mono">${escapeHtml(cat)}</span>
              <div>
                ${statusTag}
                <span class="mono muted-sm">${escapeHtml(bc.case_id || bc.id || "")}</span>
              </div>
            </div>
            <div class="badcase-query">${escapeHtml(bc.query || bc.title || "")}</div>
            <div class="badcase-diff">
              <div class="diff-box"><strong>Expected</strong>${escapeHtml(expected)}</div>
              <div class="diff-box"><strong>Actual</strong>${escapeHtml(actual)}</div>
            </div>
            ${fix ? `<div class="badcase-fix"><strong>Engineering Note:</strong> ${escapeHtml(fix)}</div>` : ""}
          </article>`;
      })
      .join("");
  }

  // Populate category filter options
  const catSelect = $("eval-filter-category");
  const categories = [...new Set(results.map((r) => r.category).filter(Boolean))].sort();
  const prevCat = state.evalData.filters.category;
  catSelect.innerHTML =
    '<option value="all">All Categories</option>' +
    categories.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
  catSelect.value = categories.includes(prevCat) ? prevCat : "all";
  state.evalData.filters.category = catSelect.value;

  renderEvalCasesTable();
}

function renderEvalCasesTable() {
  const tbody = $("eval-cases-tbody");
  const run = state.evalData.latestRun;
  const allCases = (run && (run.results || run.cases)) || [];
  const { category, status, search } = state.evalData.filters;
  const q = search.toLowerCase();

  const filtered = allCases.filter((item) => {
    if (category !== "all" && item.category !== category) return false;
    const isPass = Boolean(item.passed);
    if (status === "pass" && !isPass) return false;
    if (status === "fail" && isPass) return false;
    if (q) {
      const hay = `${item.case_id || item.id || ""} ${item.category || ""} ${item.query || ""} ${item.expected_posture || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  $("eval-filter-count").textContent = `${filtered.length} / ${allCases.length} shown`;

  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="10" class="table-empty">No cases match the current filters.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered
    .map((c, idx) => {
      const id = c.case_id || c.id || `C-${idx + 1}`;
      const passed = Boolean(c.passed);
      const grounded = c.grounded_ok ?? c.grounded ?? c.citation_grounded;
      const rec = c.recall_at_3 ?? c.recall_hit;
      const expected = c.expected_posture || c.expected || "—";
      const actual = c.actual_posture || c.actual || "—";
      const retryCount = Number(c.retry_count ?? 0);
      const hitMax = Boolean(c.hit_max_steps);
      const retryBadge = hitMax
        ? '<span class="pill pill-red mono">max_steps</span>'
        : retryCount > 0
        ? `<span class="pill pill-violet mono">${escapeHtml(retryCount)} retry</span>`
        : '<span class="pill pill-grey mono">0</span>';
      const groundedCell =
        grounded === undefined || grounded === null
          ? "—"
          : grounded
          ? '<span class="pill pill-green">Yes</span>'
          : '<span class="pill pill-red">No</span>';
      let recallCell = "—";
      if (typeof rec === "boolean") {
        recallCell = rec ? '<span class="pill pill-green">Hit</span>' : '<span class="pill pill-amber">Miss</span>';
      } else if (rec !== undefined && rec !== null) {
        recallCell = escapeHtml(formatPct(rec));
      } else if (c.citations_count !== undefined && c.citations_count !== null) {
        recallCell = `<span class="mono">${escapeHtml(c.citations_count)} cite${c.citations_count === 1 ? "" : "s"}</span>`;
      }

      return `
        <tr>
          <td class="mono">${escapeHtml(id)}</td>
          <td><span class="pill pill-grey">${escapeHtml(c.category || "general")}</span></td>
          <td class="cell-query">${escapeHtml(c.query || "")}</td>
          <td><span class="pill ${posturePillClass(expected)}">${escapeHtml(expected)}</span></td>
          <td><span class="pill ${posturePillClass(actual)}">${escapeHtml(actual)}</span></td>
          <td>${groundedCell}</td>
          <td>${recallCell}</td>
          <td>${retryBadge}</td>
          <td class="mono">${escapeHtml(formatMs(c.latency_ms))}</td>
          <td><span class="pill ${passed ? "pill-green" : "pill-red"}">${passed ? "PASS" : "FAIL"}</span></td>
        </tr>`;
    })
    .join("");
}

async function clearPendingThreads() {
  const btn = $("btn-clear-pending-threads");
  if (btn) btn.disabled = true;
  try {
    const res = await apiFetch("/api/agent/threads/dismiss-pending", { method: "POST" });
    state.agent.pendingInterrupt = null;
    renderInterruptCard(null);
    await refreshThreads({ autoOpenPaused: false });
    showToast(`Dismissed ${res.dismissed ?? 0} pending awaiting_approval thread(s).`, "info");
  } catch (err) {
    showToast(`Failed to clear pending threads: ${err.message}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function loadAuditDecisions() {
  const tbody = $("audit-decisions-tbody");
  const countPill = $("ledger-count-pill");
  if (!tbody) return;
  try {
    const data = await apiFetch("/api/audit/decisions");
    const items = Array.isArray(data) ? data : data.items || [];
    if (countPill) {
      countPill.textContent = `${items.length} decision${items.length === 1 ? "" : "s"}`;
    }
    if (!items.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="table-empty">No human-approved audit decisions recorded yet.</td></tr>';
      return;
    }
    tbody.innerHTML = items
      .map((d) => {
        const cp = d.checkpoint_id || "—";
        const sha = d.payload_sha256 || "—";
        const aiP = d.ai_proposed_posture || d.posture || "";
        const finalP = d.posture || "";
        const isOverride = Boolean(d.human_override);
        const postureCell = isOverride
          ? `<span class="pill pill-grey">${escapeHtml(aiP)}</span> → <span class="pill ${posturePillClass(finalP)}">${escapeHtml(finalP)}</span> <span class="pill pill-violet">OVERRIDE</span>`
          : `<span class="pill ${posturePillClass(finalP)}">${escapeHtml(finalP)}</span>`;
        const act = d.action_required || defaultActionForPosture(finalP);
        const actCls = act === "none_compliant" ? "pill-green" : act === "remediate_conflict" ? "pill-red" : "pill-amber";
        return `
          <tr>
            <td class="mono">${escapeHtml(d.id || "")}</td>
            <td class="mono">${escapeHtml(d.control_code || "")}</td>
            <td>${postureCell}</td>
            <td><span class="pill ${actCls}">${escapeHtml(formatActionLabel(act))}</span></td>
            <td><span class="pill ${d.approved ? "pill-green" : "pill-red"}">${d.approved ? "YES" : "NO"}</span></td>
            <td>${escapeHtml(d.reviewer || "")}</td>
            <td class="mono" title="${escapeHtml(cp)}">${escapeHtml(cp.length > 18 ? `${cp.slice(0, 18)}…` : cp)}</td>
            <td class="mono" title="${escapeHtml(sha)}">${escapeHtml(sha.length > 16 ? sha.slice(0, 16) : sha)}</td>
          </tr>`;
      })
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="8" class="table-empty">Failed to load audit ledger: ${escapeHtml(err.message)}</td></tr>`;
  }
}

/* ==========================================================================
   TAB 4: TRACES & COST WATERFALL + LIVE MCP JSON-RPC 2.0 PLAYGROUND
   ========================================================================== */

async function loadTraces() {
  try {
    const data = await apiFetch("/api/traces");
    const items = Array.isArray(data) ? data : data.traces || [];
    const summary = data.summary || computeTraceSummary(items);

    state.traces.items = items;
    state.traces.summary = summary;
    state.traces.loaded = true;

    $("trace-kpi-count").textContent = formatNum(summary.count ?? items.length);
    $("trace-kpi-tokens").textContent = formatNum(summary.total_tokens ?? 0);
    $("trace-kpi-cost").textContent = formatCost(summary.total_cost_usd ?? 0);
    $("trace-kpi-latency").textContent = formatMs(summary.avg_latency_ms ?? 0);

    if (items.length && (!state.traces.selectedTraceId || !items.some((t) => t.trace_id === state.traces.selectedTraceId))) {
      state.traces.selectedTraceId = items[0].trace_id;
      state.traces.selectedSpanIdx = 0;
    }

    renderTracesList();
    renderSelectedTrace();
  } catch (err) {
    $("traces-list").innerHTML = `<div class="empty-compact">Failed to load traces: ${escapeHtml(err.message)}</div>`;
  }
}

function computeTraceSummary(items) {
  const count = items.length;
  const total_tokens = items.reduce((acc, t) => acc + Number(t.total_tokens || 0), 0);
  const total_cost_usd = items.reduce((acc, t) => acc + Number(t.estimated_cost_usd || 0), 0);
  const avg_latency_ms = count ? items.reduce((acc, t) => acc + Number(t.latency_ms || 0), 0) / count : 0;
  return { count, total_tokens, total_cost_usd, avg_latency_ms };
}

function renderTracesList() {
  const listEl = $("traces-list");
  const items = state.traces.items || [];
  if (!items.length) {
    listEl.innerHTML = '<div class="empty-compact">No traces recorded yet. Run an audit in Agent Studio to generate traces.</div>';
    return;
  }

  listEl.innerHTML = items
    .map((tr) => {
      const active = tr.trace_id === state.traces.selectedTraceId;
      return `
        <button type="button" class="trace-item${active ? " is-active" : ""}" data-trace-id="${escapeHtml(tr.trace_id)}">
          <div class="trace-item-top">
            <span class="mono muted-sm">${escapeHtml(tr.trace_id)}</span>
            <span class="pill ${posturePillClass(tr.status)}">${escapeHtml(tr.status || "ok")}</span>
          </div>
          <div class="trace-item-name">${escapeHtml(tr.query || tr.thread_id || "Trace")}</div>
          <div class="trace-item-meta">
            <span>${escapeHtml(formatMs(tr.latency_ms))} · ${escapeHtml(formatNum(tr.total_tokens))} tok</span>
            <span>${escapeHtml(formatCost(tr.estimated_cost_usd))}</span>
          </div>
        </button>`;
    })
    .join("");
}

function classifySpanKind(span) {
  const raw = `${span.name || ""} ${span.kind || ""}`.toLowerCase();
  if (raw.includes("plan")) return "planner";
  if (raw.includes("mcp") || raw.includes("tool") || raw.includes("search")) return "mcp";
  if (raw.includes("rerank") || raw.includes("retriev")) return "rerank";
  if (raw.includes("llm") || raw.includes("assess") || raw.includes("generat")) return "llm";
  if (raw.includes("critic") || raw.includes("verif")) return "critic";
  if (raw.includes("human") || raw.includes("interrupt") || raw.includes("hitl")) return "human";
  if (raw.includes("final") || raw.includes("decision")) return "finalize";
  return "default";
}

function renderSelectedTrace() {
  const detailEl = $("trace-detail");
  const trace = state.traces.items.find((t) => t.trace_id === state.traces.selectedTraceId);
  if (!trace) {
    detailEl.innerHTML =
      '<div class="empty-compact">Select a trace on the left to inspect its nested span waterfall and metadata JSON.</div>';
    return;
  }

  const spans = trace.spans || [];
  const sumSpanMs = spans.reduce((acc, s) => acc + Math.max(0.5, Number(s.latency_ms || 0)), 0);
  const totalMs = Math.max(Number(trace.latency_ms || 0), sumSpanMs, 1);

  // Build parent depth map for visual indentation
  const byId = new Map(spans.map((s) => [s.span_id, s]));
  const getDepth = (sp) => {
    let d = 0;
    let cur = sp;
    while (cur && cur.parent_span_id && byId.has(cur.parent_span_id) && d < 2) {
      d += 1;
      cur = byId.get(cur.parent_span_id);
    }
    return d;
  };

  let cursorMs = 0;
  const rowsHtml = spans.length
    ? spans
        .map((sp, idx) => {
          const dur = Math.max(0.5, Number(sp.latency_ms || 0));
          const startRatio = Math.min(0.95, cursorMs / totalMs);
          const widthRatio = Math.max(0.025, Math.min(1 - startRatio, dur / totalMs));
          cursorMs += dur;

          const startX = Math.round(startRatio * 1000);
          const barW = Math.max(22, Math.round(widthRatio * 1000));
          const kindCls = classifySpanKind(sp);
          const depth = getDepth(sp);
          const selected = idx === state.traces.selectedSpanIdx;
          const tok = Number(sp.input_tokens || 0) + Number(sp.output_tokens || 0);

          return `
            <button type="button" class="wf-row wf-depth-${depth}${selected ? " is-selected" : ""}" data-span-idx="${idx}">
              <div class="wf-name-cell">
                <span class="wf-kind-dot is-${kindCls}" aria-hidden="true"></span>
                <span class="wf-name" title="${escapeHtml(sp.name)}">${escapeHtml(sp.name)}</span>
              </div>
              <svg class="wf-svg" viewBox="0 0 1000 20" preserveAspectRatio="none" aria-hidden="true">
                <rect x="0" y="7" width="1000" height="6" rx="3" class="wf-track"></rect>
                <rect x="${startX}" y="3" width="${barW}" height="14" rx="4" class="wf-bar wf-bar--${kindCls}"></rect>
              </svg>
              <div class="wf-stats">
                <span>${escapeHtml(formatMs(sp.latency_ms))}</span>
                <span>${tok > 0 ? `${escapeHtml(formatNum(tok))} tok` : escapeHtml(sp.status || "ok")}</span>
              </div>
            </button>`;
        })
        .join("")
    : '<div class="empty-compact">This trace has no recorded child spans.</div>';

  const selectedSpan = spans[state.traces.selectedSpanIdx] || spans[0] || null;
  const metaJson = selectedSpan
    ? JSON.stringify(
        {
          span_id: selectedSpan.span_id,
          name: selectedSpan.name,
          kind: selectedSpan.kind,
          status: selectedSpan.status,
          latency_ms: selectedSpan.latency_ms,
          input_tokens: selectedSpan.input_tokens,
          output_tokens: selectedSpan.output_tokens,
          metadata: selectedSpan.metadata || {},
        },
        null,
        2
      )
    : "{}";

  detailEl.innerHTML = `
    <div class="trace-detail-box">
      <div class="trace-detail-head">
        <div>
          <div class="card-title">${escapeHtml(trace.query || trace.trace_id)}</div>
          <div class="citation-meta">
            <span>${escapeHtml(trace.trace_id)}</span>
            <span>· thread=${escapeHtml(trace.thread_id || "—")}</span>
            <span>· prompt=${escapeHtml(trace.prompt_version || "—")}</span>
            <span>· model=${escapeHtml(trace.model || "—")}</span>
          </div>
        </div>
        <div class="response-badges">
          <span class="pill ${posturePillClass(trace.status)}">${escapeHtml(trace.status || "ok")}</span>
          <span class="pill pill-grey mono">${escapeHtml(formatMs(trace.latency_ms))}</span>
          <span class="pill pill-blue mono">${escapeHtml(formatNum(trace.total_tokens))} tok</span>
          <span class="pill pill-green mono">${escapeHtml(formatCost(trace.estimated_cost_usd))}</span>
        </div>
      </div>

      <div class="wf-axis">
        <span>0 ms</span>
        <span>${escapeHtml(formatMs(totalMs * 0.25))}</span>
        <span>${escapeHtml(formatMs(totalMs * 0.5))}</span>
        <span>${escapeHtml(formatMs(totalMs * 0.75))}</span>
        <span>${escapeHtml(formatMs(totalMs))}</span>
      </div>

      <div class="wf-list">${rowsHtml}</div>

      ${
        selectedSpan
          ? `<div class="span-meta-panel">
              <div class="section-subhead">
                <h4 class="subhead-title">Span Metadata · ${escapeHtml(selectedSpan.name)}</h4>
                <span class="mono muted-sm">${escapeHtml(formatTime(selectedSpan.started_at))}</span>
              </div>
              <pre class="code-block-light mono">${escapeHtml(metaJson)}</pre>
            </div>`
          : ""
      }
    </div>`;
}

/* --- Live MCP JSON-RPC 2.0 Playground ----------------------------------- */

async function sendMcpRpc(rpcPayload, { silent = false } = {}) {
  $("mcp-req-method").textContent = rpcPayload.method;
  $("mcp-req-pre").textContent = JSON.stringify(rpcPayload, null, 2);
  $("mcp-res-status").className = "pill pill-blue mono";
  $("mcp-res-status").textContent = "Sending…";
  $("mcp-res-latency").textContent = "";

  const t0 = performance.now();
  try {
    const resp = await fetch("/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(rpcPayload),
    });
    const latencyMs = Math.round(performance.now() - t0);
    const data = await resp.json();

    $("mcp-res-latency").textContent = formatMs(latencyMs);
    $("mcp-res-pre").textContent = JSON.stringify(data, null, 2);

    if (data && data.error) {
      const reason = (data.error.data && data.error.data.reason) || `ERR ${data.error.code}`;
      $("mcp-res-status").className = "pill pill-red mono";
      $("mcp-res-status").textContent = `RPC ERROR · ${reason}`;
      if (!silent) showToast(`MCP ${reason}: ${data.error.message}`, "warn");
    } else {
      $("mcp-res-status").className = "pill pill-green mono";
      $("mcp-res-status").textContent = `200 OK · ${rpcPayload.method}`;
    }
    return data;
  } catch (err) {
    $("mcp-res-status").className = "pill pill-red mono";
    $("mcp-res-status").textContent = "NETWORK ERROR";
    $("mcp-res-pre").textContent = JSON.stringify({ error: err.message }, null, 2);
    if (!silent) showToast(`MCP call failed: ${err.message}`, "error");
    return null;
  }
}

async function mcpListTools({ silent = false } = {}) {
  const payload = {
    jsonrpc: "2.0",
    id: state.mcp.reqCounter++,
    method: "tools/list",
    params: {},
  };
  const data = await sendMcpRpc(payload, { silent });
  const tools = (data && data.result && data.result.tools) || [];
  if (tools.length) {
    state.mcp.tools = tools;
    state.mcp.loaded = true;
    renderMcpToolsGrid();
  }
}

function renderMcpToolsGrid() {
  const grid = $("mcp-tools-grid");
  const tools = state.mcp.tools || [];
  if (!tools.length) {
    grid.innerHTML = '<div class="empty-compact">No MCP tools returned.</div>';
    return;
  }

  grid.innerHTML = tools
    .map((t) => {
      const risk = String(t.x_risk || "low").toLowerCase();
      const riskCls = risk === "high" ? "pill-red" : "pill-green";
      const roles = Array.isArray(t.x_allowed_roles) ? t.x_allowed_roles.join(", ") : "all";
      const hitl = Boolean(t.x_requires_human_approval);
      const schemaStr = JSON.stringify(t.inputSchema || {}, null, 2);

      return `
        <article class="mcp-tool-card">
          <div class="mcp-tool-head">
            <span class="mcp-tool-name">${escapeHtml(t.name)}</span>
            <span class="pill ${riskCls}">Risk: ${escapeHtml(risk.toUpperCase())}</span>
          </div>
          <p class="mcp-tool-desc">${escapeHtml(t.description || "")}</p>
          <div class="mcp-tool-badges">
            <span class="pill pill-grey mono">RBAC: ${escapeHtml(roles)}</span>
            ${hitl ? '<span class="pill pill-amber">Human Gate Required</span>' : '<span class="pill pill-blue">Read-Safe</span>'}
          </div>
          <details class="mcp-schema-details">
            <summary>View JSON Input Schema</summary>
            <pre class="code-block-light mono">${escapeHtml(schemaStr)}</pre>
          </details>
        </article>`;
    })
    .join("");
}

function renderMcpToolArgsForm(toolName, presetValues = null) {
  state.mcp.selectedTool = toolName;
  const container = $("mcp-args-container");

  if (toolName === "search_evidence") {
    const q = (presetValues && presetValues.query) || "A.5.15 privileged access hardware FIDO2 MFA";
    const topK = (presetValues && presetValues.top_k) || 5;
    const mode = (presetValues && presetValues.mode) || "hybrid_rerank";
    container.innerHTML = `
      <div class="field-group">
        <label class="field-label" for="mcp-arg-query">query</label>
        <input type="text" id="mcp-arg-query" class="input-text" value="${escapeHtml(q)}">
      </div>
      <div class="field-group">
        <label class="field-label" for="mcp-arg-topk">top_k</label>
        <input type="number" id="mcp-arg-topk" class="input-text mono" value="${escapeHtml(topK)}" min="1" max="15">
      </div>
      <div class="field-group">
        <label class="field-label" for="mcp-arg-mode">mode</label>
        <select id="mcp-arg-mode" class="select-input mono">
          <option value="hybrid_rerank"${mode === "hybrid_rerank" ? " selected" : ""}>hybrid_rerank</option>
          <option value="hybrid_rrf"${mode === "hybrid_rrf" ? " selected" : ""}>hybrid_rrf</option>
          <option value="bm25"${mode === "bm25" ? " selected" : ""}>bm25</option>
          <option value="dense"${mode === "dense" ? " selected" : ""}>dense</option>
        </select>
      </div>`;
    return;
  }

  if (toolName === "get_control_policy") {
    const code = (presetValues && presetValues.control_code) || "A.5.15";
    container.innerHTML = `
      <div class="field-group">
        <label class="field-label" for="mcp-arg-control">control_code</label>
        <input type="text" id="mcp-arg-control" class="input-text mono" value="${escapeHtml(code)}" placeholder="A.5.15, A.8.13, NZ-TAX-01">
      </div>`;
    return;
  }

  // record_audit_decision
  const threadId = (presetValues && presetValues.thread_id) || state.agent.threadId || "thr-mcp-demo";
  const controlCode = (presetValues && presetValues.control_code) || "A.5.15";
  const posture = (presetValues && presetValues.posture) || "amber";
  const reviewer = (presetValues && presetValues.reviewer) || "alice.auditor@alphashield.nz";
  const note = (presetValues && presetValues.note) || "Manual MCP Playground governance verification.";
  container.innerHTML = `
    <div class="field-group">
      <label class="field-label" for="mcp-arg-thread">thread_id</label>
      <input type="text" id="mcp-arg-thread" class="input-text mono" value="${escapeHtml(threadId)}">
    </div>
    <div class="field-group">
      <label class="field-label" for="mcp-arg-control">control_code</label>
      <input type="text" id="mcp-arg-control" class="input-text mono" value="${escapeHtml(controlCode)}">
    </div>
    <div class="field-group">
      <label class="field-label" for="mcp-arg-posture">posture</label>
      <select id="mcp-arg-posture" class="select-input mono">
        <option value="green"${posture === "green" ? " selected" : ""}>green</option>
        <option value="amber"${posture === "amber" ? " selected" : ""}>amber</option>
        <option value="red"${posture === "red" ? " selected" : ""}>red</option>
        <option value="grey"${posture === "grey" ? " selected" : ""}>grey</option>
      </select>
    </div>
    <div class="field-group">
      <label class="field-label" for="mcp-arg-reviewer">reviewer</label>
      <input type="text" id="mcp-arg-reviewer" class="input-text" value="${escapeHtml(reviewer)}">
    </div>
    <div class="field-group">
      <label class="field-label" for="mcp-arg-note">note</label>
      <input type="text" id="mcp-arg-note" class="input-text" value="${escapeHtml(note)}">
    </div>`;
}

async function handleMcpCallSubmit(event) {
  if (event) event.preventDefault();
  const toolName = $("mcp-tool-select").value;
  const role = $("mcp-role-select").value;
  const approved = $("mcp-approved-toggle").checked;

  let args = {};
  if (toolName === "search_evidence") {
    args = {
      query: ($("mcp-arg-query") && $("mcp-arg-query").value.trim()) || "A.5.15 MFA",
      top_k: Number(($("mcp-arg-topk") && $("mcp-arg-topk").value) || 5),
      mode: ($("mcp-arg-mode") && $("mcp-arg-mode").value) || "hybrid_rerank",
    };
  } else if (toolName === "get_control_policy") {
    args = {
      control_code: ($("mcp-arg-control") && $("mcp-arg-control").value.trim()) || "A.5.15",
    };
  } else {
    args = {
      thread_id: ($("mcp-arg-thread") && $("mcp-arg-thread").value.trim()) || state.agent.threadId,
      control_code: ($("mcp-arg-control") && $("mcp-arg-control").value.trim()) || "A.5.15",
      posture: ($("mcp-arg-posture") && $("mcp-arg-posture").value) || "amber",
      approved,
      human_approved: approved,
      reviewer: ($("mcp-arg-reviewer") && $("mcp-arg-reviewer").value.trim()) || "alice.auditor@alphashield.nz",
      note: ($("mcp-arg-note") && $("mcp-arg-note").value.trim()) || "",
      citations: [],
    };
  }

  const rpcPayload = {
    jsonrpc: "2.0",
    id: state.mcp.reqCounter++,
    method: "tools/call",
    params: {
      name: toolName,
      arguments: args,
      meta: {
        role,
        human_approved: approved,
      },
    },
  };

  await sendMcpRpc(rpcPayload);
}

function applyMcpPreset(presetKey) {
  if (presetKey === "search") {
    $("mcp-tool-select").value = "search_evidence";
    $("mcp-role-select").value = "read_only";
    $("mcp-approved-toggle").checked = false;
    renderMcpToolArgsForm("search_evidence", {
      query: "NZ IRD 7-year tax retention vs 30-day logs",
      top_k: 4,
      mode: "hybrid_rerank",
    });
  } else if (presetKey === "policy") {
    $("mcp-tool-select").value = "get_control_policy";
    $("mcp-role-select").value = "read_only";
    $("mcp-approved-toggle").checked = false;
    renderMcpToolArgsForm("get_control_policy", { control_code: "A.5.15" });
  } else if (presetKey === "rbac_deny") {
    $("mcp-tool-select").value = "record_audit_decision";
    $("mcp-role-select").value = "read_only";
    $("mcp-approved-toggle").checked = true;
    renderMcpToolArgsForm("record_audit_decision", { control_code: "A.5.15", posture: "green" });
  } else if (presetKey === "hitl_block") {
    $("mcp-tool-select").value = "record_audit_decision";
    $("mcp-role-select").value = "auditor";
    $("mcp-approved-toggle").checked = false;
    renderMcpToolArgsForm("record_audit_decision", { control_code: "A.5.15", posture: "amber" });
  } else if (presetKey === "approved_write") {
    $("mcp-tool-select").value = "record_audit_decision";
    $("mcp-role-select").value = "auditor";
    $("mcp-approved-toggle").checked = true;
    renderMcpToolArgsForm("record_audit_decision", {
      control_code: "A.5.15",
      posture: "amber",
      note: "Verified FIDO2 MFA evidence via MCP playground.",
    });
  }
  handleMcpCallSubmit();
}

/* ==========================================================================
   Event Wiring & Initialization (Strict CSP — Zero inline handlers)
   ========================================================================== */

function bindEvents() {
  // Sidebar navigation
  document.querySelectorAll(".nav-item[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // RBAC role switcher
  document.querySelectorAll(".role-btn[data-role]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setRole(btn.dataset.role);
      showToast(`Active RBAC role set to ${state.role}`, "info");
    });
  });

  $("btn-refresh-health").addEventListener("click", refreshHealth);

  // Tab 1: Agent Studio
  document.querySelectorAll(".chip-btn[data-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.scenario);
      const scenario = DEMO_SCENARIOS[idx];
      if (!scenario) return;
      document.querySelectorAll(".chip-btn[data-scenario]").forEach((b) => b.classList.remove("is-selected"));
      btn.classList.add("is-selected");
      $("agent-query").value = scenario.query;
      $("agent-require-approval").checked = scenario.requireApproval;
      $("agent-query").focus();
    });
  });

  $("agent-form").addEventListener("submit", runAgentStream);
  $("agent-query").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runAgentStream();
    }
  });
  $("btn-new-thread").addEventListener("click", startNewThread);
  $("btn-stop-stream").addEventListener("click", () => {
    if (state.agent.abortController) state.agent.abortController.abort();
  });

  $("btn-hitl-approve").addEventListener("click", () => resumeInterrupt(true));
  $("btn-hitl-reject").addEventListener("click", () => resumeInterrupt(false));
  const hitlOverrideSel = $("hitl-posture-override");
  if (hitlOverrideSel) {
    hitlOverrideSel.addEventListener("change", (e) => {
      const val = e.target.value || (state.agent.pendingInterrupt && state.agent.pendingInterrupt.posture) || "";
      const actSel = $("hitl-action-required");
      if (actSel && val) actSel.value = defaultActionForPosture(val);
    });
  }
  const btnClearPending = $("btn-clear-pending-threads");
  if (btnClearPending) btnClearPending.addEventListener("click", clearPendingThreads);
  $("btn-refresh-threads").addEventListener("click", () => refreshThreads({ autoOpenPaused: false }));

  $("agent-threads-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".thread-item[data-thread-idx]");
    if (!btn) return;
    const thread = state.agent.threads[Number(btn.dataset.threadIdx)];
    openPersistedThread(thread);
  });

  // Tab 2: RAG & Rerank Lab
  document.querySelectorAll(".chip-btn[data-rag-example]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("rag-query").value = btn.dataset.ragExample || "";
      runRagSearch();
    });
  });

  $("rag-search-form").addEventListener("submit", runRagSearch);
  $("btn-refresh-docs").addEventListener("click", loadDocuments);
  const btnReindex = $("btn-rag-reindex");
  if (btnReindex) btnReindex.addEventListener("click", reindexVaultEmbeddings);

  $("vault-doc-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".doc-item[data-doc-id]");
    if (!btn) return;
    loadDocumentChunks(btn.dataset.docId);
  });

  document.querySelectorAll(".seg-tab[data-upload-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setUploadMode(btn.dataset.uploadMode));
  });

  const fileInput = $("upload-file");
  const dropzone = $("upload-dropzone");
  fileInput.addEventListener("change", () => {
    const f = fileInput.files && fileInput.files[0];
    state.rag.selectedFile = f || null;
    $("upload-file-label").textContent = f
      ? `Selected: ${f.name} (${Math.max(1, Math.round(f.size / 1024))} KB)`
      : "or click to browse local evidence files";
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("is-dragover");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) {
      state.rag.selectedFile = f;
      $("upload-file-label").textContent = `Dropped: ${f.name} (${Math.max(1, Math.round(f.size / 1024))} KB)`;
    }
  });

  $("upload-form").addEventListener("submit", submitDocumentUpload);

  // Tab 3: Golden Eval & Bad Cases
  $("btn-run-eval").addEventListener("click", runGoldenEval);
  $("btn-refresh-eval").addEventListener("click", loadLatestEval);
  $("eval-filter-category").addEventListener("change", (e) => {
    state.evalData.filters.category = e.target.value;
    renderEvalCasesTable();
  });
  $("eval-filter-status").addEventListener("change", (e) => {
    state.evalData.filters.status = e.target.value;
    renderEvalCasesTable();
  });
  $("eval-filter-search").addEventListener("input", (e) => {
    state.evalData.filters.search = e.target.value;
    renderEvalCasesTable();
  });

  // Tab 4: Traces & MCP Lab
  $("btn-refresh-traces").addEventListener("click", loadTraces);
  const btnDec = $("btn-refresh-decisions");
  if (btnDec) btnDec.addEventListener("click", loadAuditDecisions);
  $("traces-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".trace-item[data-trace-id]");
    if (!btn) return;
    state.traces.selectedTraceId = btn.dataset.traceId;
    state.traces.selectedSpanIdx = 0;
    renderTracesList();
    renderSelectedTrace();
  });
  $("trace-detail").addEventListener("click", (e) => {
    const row = e.target.closest(".wf-row[data-span-idx]");
    if (!row) return;
    state.traces.selectedSpanIdx = Number(row.dataset.spanIdx);
    renderSelectedTrace();
  });

  $("btn-mcp-list").addEventListener("click", () => mcpListTools());
  $("mcp-tool-select").addEventListener("change", (e) => renderMcpToolArgsForm(e.target.value));
  $("mcp-call-form").addEventListener("submit", handleMcpCallSubmit);
  document.querySelectorAll(".chip-btn[data-mcp-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyMcpPreset(btn.dataset.mcpPreset));
  });
}

function init() {
  bindEvents();
  setRole("auditor");
  updateHeaderThreadPill();
  renderMcpToolArgsForm("search_evidence");
  refreshHealth();
  refreshThreads({ autoOpenPaused: true });
  loadDocumentFacets();
}

document.addEventListener("DOMContentLoaded", init);
