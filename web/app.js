/* ==========================================================================
   AlphaShield GRC · AI Agent MVP Studio — Frontend Controller (ES2022)
   Zero-Build · Strict CSP (No inline styles or event attrs) · XSS-Safe (escapeHtml)
   ========================================================================== */

const VIEW_MODE_STORAGE_KEY = "alphashield_view_mode";

const WORKSPACE_META = {
  screening: {
    title: "Evidence Screening",
    subtitle:
      "Preliminary Red / Amber / Green compliance triage against Organization ISMS Scope (ISO Clause 4–5), Standards & Objective Facts.",
  },
  agent: {
    title: "Agent Studio",
    subtitle:
      "LangGraph stateful reasoning, live SSE streaming, MCP tool governance & SQLite Human-in-the-Loop checkpoints.",
  },
  rag: {
    title: "RAG & Rerank Lab",
    subtitle:
      "Multi-format evidence ingestion (PDF, Office, Screenshots via local VLM), SQLite FTS5 BM25 + Dense RRF + Explainable Reranking.",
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

const AUDITOR_WORKSPACE_META = {
  screening: {
    title: "Evidence Screening",
    subtitle:
      "Preliminary Red / Amber / Green compliance triage against Organization ISMS Scope, Standards & Objective Facts.",
  },
  agent: {
    title: "Audit Q&A",
    subtitle:
      "Deep-verify evidence against ISO 27001 and regulatory controls with grounded citations and Human Approval Sign-Off.",
  },
  rag: {
    title: "Evidence Vault",
    subtitle:
      "Upload multi-format compliance artifacts, manage control tags, inspect parsed text, and view original source files.",
  },
  traces: {
    title: "Audit Ledger",
    subtitle:
      "Filter, review, and export immutable human-approved compliance decisions and follow-up evidence actions.",
  },
};

const NAV_LABELS_BY_MODE = {
  auditor: {
    screening: { label: "Evidence Screening", hint: "Red · Amber · Green Triage" },
    agent: { label: "Audit Q&A", hint: "Deep Verify · Sign-Off" },
    rag: { label: "Evidence Vault", hint: "Upload · Tag · Inspect" },
    eval: { label: "Golden Eval & Bad Cases", hint: "25-Case Benchmark" },
    traces: { label: "Audit Ledger", hint: "Filter · Export Checklist" },
  },
  engineering: {
    screening: { label: "Evidence Screening", hint: "AI Triage · ISO Clause 4–5" },
    agent: { label: "Agent Studio", hint: "LangGraph · SSE · HITL" },
    rag: { label: "RAG & Rerank Lab", hint: "Hybrid RRF · Vault" },
    eval: { label: "Golden Eval & Bad Cases", hint: "25-Case Benchmark" },
    traces: { label: "Traces & MCP Lab", hint: "Waterfall · JSON-RPC" },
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

const FRAMEWORK_CONTROL_CHIPS = ["NIST-AI-RMF", "NIST-CSF", "NZ-NCSC", "ISO-27001"];

const FALLBACK_CONTROL_CODES = [
  "A.5.15",
  "A.8.13",
  "A.5.23",
  "A.8.15",
  "A.5.30",
  "A.8.5",
  "NZ-TAX-01",
  "NZ-GST-02",
];

const IMAGE_FILE_EXTS = new Set([".png", ".jpg", ".jpeg", ".webp"]);

const GPU_POLL_INTERVAL_MS = 2500;
const SCREENING_POLL_INTERVAL_MS = 2500;

const state = {
  activeTab: "screening",
  viewMode: "auditor",
  role: "auditor",
  health: { status: "loading", model: "connecting…", docs: null, chunks: null, traces: null },
  gpu: {
    status: null,
    pollTimer: null,
    wasBusy: false,
    vaultSyncActive: false,
  },
  screening: {
    items: [],
    summary: {
      total: 0,
      red: 0,
      amber: 0,
      green: 0,
      pending: 0,
      stale_standard: 0,
      signed_off: 0,
      readiness_pct: 0,
    },
    standardsVersion: 1,
    worker: { running: false, done: 0, total: 0, current_doc_id: null, current_title: null },
    filters: {
      traffic_light: "",
      organization: "",
      control_tag: "",
      auditor_status: "",
      search: "",
    },
    orgProfiles: [],
    selectedOrgName: "",
    openDrawers: new Set(),
    pollTimer: null,
    searchDebounce: null,
    loaded: false,
    orgProfilesLoaded: false,
  },
  ledger: {
    filters: {
      control_code: "",
      posture: "",
      action_required: "",
      approved: "",
      search: "",
    },
    searchDebounce: null,
    knownControls: new Set(),
  },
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
    activePriorDecisions: [],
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
    selectedFiles: [],
    controls: [],
    controlsLoaded: false,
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

function formatDateTime(iso, { withSeconds = false } = {}) {
  if (!iso) return "";
  try {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return String(iso);
    const pad = (n) => String(n).padStart(2, "0");
    const datePart = `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())}`;
    const timePart = withSeconds
      ? `${pad(dt.getHours())}:${pad(dt.getMinutes())}:${pad(dt.getSeconds())}`
      : `${pad(dt.getHours())}:${pad(dt.getMinutes())}`;
    return `${datePart} ${timePart}`;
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
   Navigation, View Mode Switcher, RBAC Role Switcher & Live Telemetry
   ========================================================================== */

function updateWorkspaceHeader() {
  const modeMeta =
    state.viewMode === "auditor" && AUDITOR_WORKSPACE_META[state.activeTab]
      ? AUDITOR_WORKSPACE_META[state.activeTab]
      : WORKSPACE_META[state.activeTab];
  if (!modeMeta) return;
  const titleEl = $("workspace-title");
  const subEl = $("workspace-subtitle");
  if (titleEl) titleEl.textContent = modeMeta.title;
  if (subEl) subEl.textContent = modeMeta.subtitle;
}

function setViewMode(mode, { persist = true, skipTabGuard = false } = {}) {
  const normalized = mode === "engineering" ? "engineering" : "auditor";
  state.viewMode = normalized;
  document.body.classList.toggle("mode-auditor", normalized === "auditor");

  if (persist) {
    try {
      window.localStorage.setItem(VIEW_MODE_STORAGE_KEY, normalized);
    } catch {
      // Ignore storage failures in restricted contexts.
    }
  }

  document.querySelectorAll(".view-mode-btn[data-view-mode]").forEach((btn) => {
    const active = btn.dataset.viewMode === normalized;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  });

  const labelMap = NAV_LABELS_BY_MODE[normalized] || NAV_LABELS_BY_MODE.auditor;
  document.querySelectorAll(".nav-item[data-tab]").forEach((btn) => {
    const tabKey = btn.dataset.tab;
    const copy = labelMap[tabKey];
    if (!copy) return;
    const labelEl = btn.querySelector(".nav-label");
    const hintEl = btn.querySelector(".nav-hint");
    if (labelEl) labelEl.textContent = copy.label;
    if (hintEl) hintEl.textContent = copy.hint;
  });

  if (!skipTabGuard && normalized === "auditor" && state.activeTab === "eval") {
    switchTab("screening");
    return;
  }

  updateWorkspaceHeader();
}

function switchTab(tabKey) {
  if (!WORKSPACE_META[tabKey]) return;
  if (state.viewMode === "auditor" && tabKey === "eval") {
    tabKey = "screening";
  }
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

  updateWorkspaceHeader();

  if (tabKey === "screening") {
    loadScreening({ silent: false });
    loadOrgProfiles();
    loadDocumentFacets();
    triggerScreeningAutoSync();
  } else if (tabKey === "agent") {
    triggerGpuPrewarm();
    triggerScreeningAutoSync();
  } else if (tabKey === "rag") {
    loadDocuments();
    loadGpuStatus();
    if (!state.rag.controlsLoaded) {
      loadControlCatalog();
    }
  } else if (tabKey === "eval") {
    loadOllamaModels();
    if (!state.evalData.loaded) {
      loadLatestEval();
    }
  } else if (tabKey === "traces") {
    loadTraces();
    loadAuditDecisions();
    loadDocumentFacets();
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

  document.querySelectorAll(".scr-rbac-warning").forEach((el) => {
    el.hidden = !isReadOnly;
  });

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
    const stackLbl = $("health-stack-label");
    if (stackLbl) {
      stackLbl.textContent =
        data.db_backend === "postgresql"
          ? "PostgreSQL + pgvector + MCP"
          : "SQLite + LangGraph + MCP";
    }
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

function stopGpuPoll() {
  if (state.gpu.pollTimer !== null) {
    window.clearTimeout(state.gpu.pollTimer);
    state.gpu.pollTimer = null;
  }
}

function scheduleGpuPoll(delayMs = GPU_POLL_INTERVAL_MS) {
  stopGpuPoll();
  state.gpu.pollTimer = window.setTimeout(() => {
    state.gpu.pollTimer = null;
    loadGpuStatus({ syncVault: state.gpu.vaultSyncActive || state.activeTab === "rag" });
  }, delayMs);
}

function applyGpuStatus(data) {
  if (!data || typeof data !== "object") return false;
  state.gpu.status = data;

  const pill = $("header-gpu-pill");
  const visionEl = $("health-vision");
  const gpuState = String(data.state || "idle").toLowerCase();
  const provider = String(data.provider || "fake").toLowerCase();
  const queued = Number(data.queued_count || 0);
  const done = Number(data.progress_done || 0);
  const total = Number(data.progress_total || 0);

  if (visionEl) {
    visionEl.textContent = data.vision_model || "—";
  }

  if (pill) {
    if (gpuState === "vision") {
      pill.className = "pill pill-blue mono is-pulsing";
      pill.textContent = total > 0 ? `GPU: Vision Parsing ${done}/${total}` : "GPU: Vision Parsing…";
    } else if (gpuState === "switching") {
      pill.className = "pill pill-amber mono is-pulsing";
      pill.textContent = "GPU: Switching Model…";
    } else if (queued > 0) {
      pill.className = "pill pill-blue mono";
      pill.textContent = `GPU: Vision Queued (${queued})`;
    } else if (provider === "ollama") {
      const readyModel = data.loaded_model || data.chat_model || "Ollama";
      pill.className = "pill pill-green mono";
      pill.textContent = `GPU: ${readyModel} Ready`;
    } else {
      pill.className = "pill pill-grey mono";
      pill.textContent = "GPU: Offline / Vision Ready";
    }

    const tooltipParts = [
      `Provider: ${provider}`,
      `State: ${gpuState}`,
      data.loaded_model ? `Loaded: ${data.loaded_model}` : null,
      data.chat_model ? `Chat: ${data.chat_model}` : null,
      data.vision_model ? `Vision: ${data.vision_model}` : null,
      data.active_doc_title ? `Active doc: ${data.active_doc_title}` : null,
      data.last_switch_ms ? `Last switch: ${formatMs(data.last_switch_ms)}` : null,
    ].filter(Boolean);
    pill.title = tooltipParts.join(" · ");
  }

  return queued > 0 || gpuState === "vision" || gpuState === "switching";
}

async function loadGpuStatus({ syncVault = false } = {}) {
  try {
    const data = await apiFetch("/api/gpu/status");
    const gpuBusy = applyGpuStatus(data);

    if (syncVault) {
      await loadDocuments({ silent: true, refreshSelectedIfChanged: true, skipGpuTrigger: true });
    }

    const hasPendingDocs = state.rag.documents.some(
      (d) => d.ingest_status === "queued" || d.ingest_status === "parsing_vlm"
    );

    const wasBusy = state.gpu.wasBusy;
    if (gpuBusy || (state.gpu.vaultSyncActive && hasPendingDocs)) {
      state.gpu.wasBusy = true;
      scheduleGpuPoll(GPU_POLL_INTERVAL_MS);
    } else {
      stopGpuPoll();
      if (wasBusy || state.gpu.vaultSyncActive) {
        state.gpu.wasBusy = false;
        state.gpu.vaultSyncActive = false;
        if (!syncVault) {
          await loadDocuments({ silent: true, refreshSelectedIfChanged: true, skipGpuTrigger: true });
        }
        refreshHealth();
        if (wasBusy && (state.activeTab === "screening" || state.activeTab === "agent")) {
          triggerScreeningAutoSync();
        }
      }
    }
  } catch {
    stopGpuPoll();
    const pill = $("header-gpu-pill");
    if (pill && !state.gpu.status) {
      pill.className = "pill pill-grey mono";
      pill.textContent = "GPU: Offline / Vision Ready";
    }
  }
}

function triggerGpuPrewarm() {
  fetch("/api/gpu/prewarm", { method: "POST" })
    .then((resp) => (resp.ok ? resp.json() : null))
    .then((data) => {
      if (data && data.status) {
        const busy = applyGpuStatus(data.status);
        if (busy) {
          state.gpu.wasBusy = true;
          scheduleGpuPoll(GPU_POLL_INTERVAL_MS);
        }
      }
    })
    .catch(() => {
      // Silent fire-and-forget pre-warm on Tab 1 focus.
    });
}

/* ==========================================================================
   TAB 0: EVIDENCE SCREENING & ORGANIZATION CONTEXT (ISO CLAUSE 4-5)
   ========================================================================== */

function stopScreeningPoll() {
  if (state.screening.pollTimer !== null) {
    window.clearTimeout(state.screening.pollTimer);
    state.screening.pollTimer = null;
  }
}

function scheduleScreeningPoll(delayMs = SCREENING_POLL_INTERVAL_MS) {
  stopScreeningPoll();
  state.screening.pollTimer = window.setTimeout(() => {
    state.screening.pollTimer = null;
    loadScreening({ silent: true });
  }, delayMs);
}

function defaultActionForTrafficLight(light) {
  const l = String(light || "").toLowerCase().trim();
  if (l === "green") return "none_compliant";
  if (l === "amber") return "supplement_evidence";
  if (l === "red") return "remediate_conflict";
  return "further_review";
}

function buildScreeningQueryParams() {
  const f = state.screening.filters;
  const params = new URLSearchParams();
  if (f.traffic_light) params.set("traffic_light", f.traffic_light);
  if (f.organization) params.set("organization", f.organization);
  if (f.control_tag) params.set("control_tag", f.control_tag);
  if (f.auditor_status) params.set("auditor_status", f.auditor_status);
  if (f.search && f.search.trim()) params.set("search", f.search.trim());
  return params;
}

function updateScreeningExportLink() {
  const link = $("btn-export-screening-csv");
  if (!link) return;
  const qs = buildScreeningQueryParams().toString();
  link.href = qs ? `/api/screening/export.csv?${qs}` : "/api/screening/export.csv";
}

function updateScreeningWorkerPill(worker) {
  const pill = $("screening-worker-pill");
  if (!pill) return;
  const w = worker || state.screening.worker || {};
  state.screening.worker = {
    running: Boolean(w.running),
    done: Number(w.done || 0),
    total: Number(w.total || 0),
    current_doc_id: w.current_doc_id || null,
    current_title: w.current_title || null,
  };

  if (state.screening.worker.running) {
    pill.className = "pill pill-blue mono is-pulsing";
    pill.textContent =
      state.screening.worker.total > 0
        ? `Screening ${state.screening.worker.done}/${state.screening.worker.total}…`
        : "Screening…";
    pill.title = state.screening.worker.current_title
      ? `Currently screening: ${state.screening.worker.current_title}`
      : "Background preliminary evidence screening in progress";
  } else {
    pill.className = "pill pill-grey mono";
    pill.textContent = "Idle";
    pill.title = "Preliminary evidence screening worker is idle";
  }
}

function syncScreeningKpiHighlights() {
  const grid = $("screening-kpi-grid");
  if (!grid) return;
  const activeLight = state.screening.filters.traffic_light || "";
  const activeAuditor = state.screening.filters.auditor_status || "";

  grid.querySelectorAll(".scr-kpi-card").forEach((card) => {
    const kpiLight = card.dataset.kpiFilterLight || "";
    const kpiAuditor = card.dataset.kpiFilterAuditor || "";
    const isReset = card.dataset.kpiFilterReset === "true";
    let isActive = false;
    if (isReset) {
      isActive = !activeLight && !activeAuditor;
    } else if (kpiLight) {
      isActive = activeLight === kpiLight;
    } else if (kpiAuditor) {
      isActive = activeAuditor === kpiAuditor && !activeLight;
    }
    card.classList.toggle("is-filter-active", isActive);
  });
}

function renderScreeningSummary() {
  const s = state.screening.summary || {};
  const total = Number(s.total || 0);
  const red = Number(s.red || 0);
  const amber = Number(s.amber || 0);
  const green = Number(s.green || 0);
  const pending = Number(s.pending || 0);
  const stale = Number(s.stale_standard || 0);
  const signed = Number(s.signed_off || 0);
  const readiness = Math.max(0, Math.min(100, Math.round(Number(s.readiness_pct || 0))));

  const stdEl = $("screening-std-ver");
  if (stdEl) stdEl.textContent = `Standards Rev #${state.screening.standardsVersion || 1}`;

  const readinessEl = $("scr-kpi-readiness");
  if (readinessEl) readinessEl.textContent = `${readiness}%`;
  const progEl = $("scr-readiness-progress");
  if (progEl) progEl.value = readiness;
  const totalSub = $("scr-kpi-total-sub");
  if (totalSub) totalSub.textContent = `${total} document${total === 1 ? "" : "s"}`;

  const redEl = $("scr-kpi-red");
  if (redEl) redEl.textContent = formatNum(red);
  const amberEl = $("scr-kpi-amber");
  if (amberEl) amberEl.textContent = formatNum(amber);
  const greenEl = $("scr-kpi-green");
  if (greenEl) greenEl.textContent = formatNum(green);
  const pendingEl = $("scr-kpi-pending");
  if (pendingEl) pendingEl.textContent = formatNum(pending + stale);
  const staleSub = $("scr-kpi-stale-sub");
  if (staleSub) {
    staleSub.textContent = stale > 0 ? `${pending} pending · ${stale} stale std` : "Awaiting triage";
  }
  const signedEl = $("scr-kpi-signed");
  if (signedEl) signedEl.textContent = formatNum(signed);

  const navBadge = $("nav-screening-badge");
  if (navBadge) {
    const alertCount = red + pending;
    navBadge.textContent = String(alertCount);
    navBadge.hidden = alertCount <= 0;
  }

  syncScreeningKpiHighlights();
}

function populateScreeningFilterFacets(items = []) {
  const orgSet = new Set();
  const ctrlSet = new Set();

  for (const p of state.screening.orgProfiles || []) {
    if (p && p.org_name) orgSet.add(p.org_name);
  }
  for (const item of items || []) {
    if (item.organization) orgSet.add(item.organization);
    for (const c of [...(item.control_tags || []), ...(item.mapped_controls || [])]) {
      if (c) ctrlSet.add(c);
    }
  }

  const mergeSelect = (id, incomingValues, emptyLabel) => {
    const sel = $(id);
    if (!sel) return;
    const prev = sel.value;
    const existing = new Set(
      [...sel.options].map((o) => o.value).filter((v) => Boolean(v))
    );
    for (const v of incomingValues) existing.add(v);
    const sorted = [...existing].sort((a, b) => a.localeCompare(b));
    sel.innerHTML =
      `<option value="">${escapeHtml(emptyLabel)}</option>` +
      sorted.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
    if (sorted.includes(prev)) sel.value = prev;
  };

  if (orgSet.size) mergeSelect("scr-filter-org", orgSet, "All Organizations");
  if (ctrlSet.size) mergeSelect("scr-filter-control", ctrlSet, "All Controls");
}

function renderTrafficLightPill(item) {
  const light = String(item.effective_traffic_light || item.traffic_light || "pending")
    .toLowerCase()
    .trim();
  const status = String(item.screening_status || "pending").toLowerCase().trim();
  const audStatus = String(item.auditor_status || "pending").toLowerCase().trim();
  const isReviewed = audStatus === "approved" || audStatus === "rejected";
  if (status === "running") {
    return '<span class="pill pill-blue is-pulsing">SCREENING…</span>';
  }
  if (status === "failed") {
    return '<span class="pill pill-red">FAILED · Retry Needed</span>';
  }
  if (isReviewed) {
    if (light === "green") {
      return '<span class="pill pill-green">CERTIFIED GREEN · Auditor Verified</span>';
    }
    if (light === "red") {
      return `<span class="pill pill-red">AUDITOR RED · ${audStatus === "rejected" ? "Rejected" : "Non-Conformity"}</span>`;
    }
    return '<span class="pill pill-amber">AUDITOR AMBER · Review / Supplement</span>';
  }
  if (light === "red") {
    return '<span class="pill pill-red">RED · Action Required</span>';
  }
  if (light === "amber") {
    return '<span class="pill pill-amber">AMBER · Needs Supplement</span>';
  }
  if (light === "green") {
    return '<span class="pill pill-green">GREEN · Ready for Sign-Off</span>';
  }
  return '<span class="pill pill-grey">PENDING</span>';
}

function renderAuditorReviewPill(auditorStatus) {
  const st = String(auditorStatus || "pending").toLowerCase().trim();
  if (st === "approved") {
    return '<span class="pill pill-green">Auditor Approved</span>';
  }
  if (st === "rejected") {
    return '<span class="pill pill-red">Auditor Rejected</span>';
  }
  return '<span class="pill pill-subtle">Awaiting Sign-Off</span>';
}

function renderScreeningList() {
  const listEl = $("screening-list");
  const countEl = $("scr-filter-count");
  if (!listEl) return;

  const items = state.screening.items || [];
  if (countEl) {
    countEl.textContent = `${items.length} item${items.length === 1 ? "" : "s"}`;
  }

  if (!items.length) {
    const f = state.screening.filters;
    const hasFilter = Boolean(f.traffic_light || f.organization || f.control_tag || f.auditor_status || f.search);
    listEl.innerHTML = hasFilter
      ? `<div class="empty-state">
          <div class="empty-title">No Evidence Matches Current Filters</div>
          <p class="empty-copy">Adjust or reset your Traffic Light, Organization, Control Tag, or Search filters to view all uploaded evidence.</p>
        </div>`
      : `<div class="empty-state">
          <div class="empty-title">No Evidence Uploaded Yet</div>
          <p class="empty-copy">Upload compliance evidence in the Evidence Vault tab to run automatic Red / Amber / Green preliminary screening.</p>
        </div>`;
    return;
  }

  const isReadOnly = state.role === "read_only";

  listEl.innerHTML = items
    .map((item) => {
      const docId = item.doc_id || "";
      const lightRaw = String(item.effective_traffic_light || item.traffic_light || "pending")
        .toLowerCase()
        .trim();
      const light = ["red", "amber", "green", "pending"].includes(lightRaw) ? lightRaw : "pending";
      const aiLight = String(item.ai_traffic_light || item.traffic_light || "pending")
        .toLowerCase()
        .trim();
      const overridePillHtml = item.auditor_overrode_light
        ? `<span class="pill pill-violet scr-override-pill mono">AI: ${escapeHtml(aiLight.toUpperCase())} → Auditor: ${escapeHtml(light.toUpperCase())}</span>`
        : "";
      const screenStatus = String(item.screening_status || "pending").toLowerCase().trim();
      const isStale = screenStatus === "stale_standard";
      const audStatus = String(item.auditor_status || "pending").toLowerCase().trim();
      const isReviewed = audStatus === "approved" || audStatus === "rejected";
      const drawerOpen = state.screening.openDrawers.has(docId);

      const title = item.title || item.filename || docId;
      const filename = item.filename || "";
      const extBadge = renderExtractionBadge(item.extraction_method, item.ingest_status || "indexed", {
        compact: true,
      });
      const orgPill = item.organization
        ? `<span class="pill pill-blue pill-xs">${escapeHtml(item.organization)}</span>`
        : "";

      const tagSet = [];
      const seenTags = new Set();
      for (const t of [...(item.mapped_controls || []), ...(item.control_tags || [])]) {
        const clean = String(t || "").trim();
        if (!clean) continue;
        const key = clean.toUpperCase();
        if (!seenTags.has(key)) {
          seenTags.add(key);
          tagSet.push(clean);
        }
      }
      const tagPills = tagSet
        .slice(0, 6)
        .map((t) => `<span class="pill pill-violet pill-xs mono">${escapeHtml(t)}</span>`)
        .join("");
      const moreTags =
        tagSet.length > 6
          ? `<span class="pill pill-grey pill-xs mono">+${escapeHtml(tagSet.length - 6)}</span>`
          : "";

      const uploadedLabel = item.uploaded_at ? `Uploaded ${formatDateTime(item.uploaded_at)}` : "";
      const screenedLabel = item.screened_at ? `Screened ${formatDateTime(item.screened_at)}` : "Not screened yet";
      const modelLabel = item.model_used
        ? `<span class="eng-only mono">· ${escapeHtml(item.model_used)}</span>`
        : "";

      const reasonText =
        item.summary_reason ||
        (screenStatus === "running"
          ? "Screening in progress — evaluating uploaded artifact against Organization ISMS Scope and active compliance standards…"
          : "Queued for preliminary compliance triage. Click Screen Pending or Re-Screen to evaluate immediately.");

      const findings = Array.isArray(item.objective_findings)
        ? item.objective_findings.filter((x) => String(x || "").trim())
        : [];
      const findingsHtml = findings.length
        ? `<div class="scr-section">
            <span class="scr-section-label">Objective Facts Observed</span>
            <ul class="scr-findings-list">
              ${findings.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}
            </ul>
          </div>`
        : "";

      const suggestedAct = item.suggested_action || defaultActionForTrafficLight(light);
      const actBadgeCls =
        suggestedAct === "none_compliant"
          ? "pill-green"
          : suggestedAct === "remediate_conflict"
          ? "pill-red"
          : "pill-amber";
      const standards = Array.isArray(item.referenced_standards)
        ? item.referenced_standards.filter((s) => String(s || "").trim())
        : [];
      const standardsHtml = standards.length
        ? `<div class="scr-standards-row">
            <span class="muted-sm">Standards:</span>
            ${standards
              .map((st) => `<span class="pill pill-subtle pill-xs mono">${escapeHtml(st)}</span>`)
              .join("")}
          </div>`
        : "";

      const adviceText =
        item.remediation_advice ||
        (light === "green"
          ? "Evidence satisfies control expectations. Review objective facts and record auditor sign-off."
          : "Awaiting detailed remediation guidance once screening completes.");

      const reviewedBannerHtml = isReviewed
        ? `<div class="scr-reviewed-banner ${audStatus === "approved" ? "is-approved" : "is-rejected"}">
            <div>
              <strong>${audStatus === "approved" ? "Approved" : "Rejected"}</strong> by
              <span class="mono">${escapeHtml(item.auditor_reviewer || "auditor")}</span>
              ${item.reviewed_at ? `on <span class="mono">${escapeHtml(formatDateTime(item.reviewed_at))}</span>` : ""}
              ${item.decision_id ? `· Decision ID <span class="mono">${escapeHtml(item.decision_id)}</span>` : ""}
            </div>
            <div>
              Final Posture: <span class="mono">${escapeHtml(item.auditor_posture || light)}</span>
              · Action: <strong>${escapeHtml(formatActionLabel(item.auditor_action || suggestedAct))}</strong>
              ${item.auditor_note ? `· Note: ${escapeHtml(item.auditor_note)}` : ""}
            </div>
          </div>`
        : "";

      const selectedPosture = item.auditor_posture || "";
      const selectedAction = item.auditor_action || suggestedAct;
      const defaultReviewer = item.auditor_reviewer || "alice.auditor@alphashield.nz";
      const defaultNote = item.auditor_note || "";

      const postureOptions = [
        ["", "Accept AI Suggestion (default)"],
        ["green", "GREEN — Compliant (Auditor Certified)"],
        ["insufficient_evidence", "AMBER — Needs Supplement / Missing Proof"],
        ["design_adequate", "AMBER — Design Adequate (Pending Proof)"],
        ["evidence_stale", "RED — Stale / Expired Evidence"],
        ["ineffective", "RED — Non-Compliant / Policy Conflict"],
        ["review_required", "RED / AMBER — Escalate / Quarantine"],
      ]
        .map(
          ([val, lbl]) =>
            `<option value="${escapeHtml(val)}"${selectedPosture === val ? " selected" : ""}>${escapeHtml(lbl)}</option>`
        )
        .join("");

      const actionOptions = [
        ["none_compliant", "None — Compliant (Evidence Verified)"],
        ["supplement_evidence", "Supplement Evidence (Additional Proof Required)"],
        ["replace_stale_evidence", "Replace Stale Evidence (Refresh Expired Artifact)"],
        ["remediate_conflict", "Remediate Policy Conflict (Open CAPA)"],
        ["further_review", "Further Review (Escalate / Re-verify)"],
      ]
        .map(
          ([val, lbl]) =>
            `<option value="${escapeHtml(val)}"${selectedAction === val ? " selected" : ""}>${escapeHtml(lbl)}</option>`
        )
        .join("");

      const decisionBtnLabel = drawerOpen
        ? "Close Decision"
        : isReviewed
        ? "View Decision (Locked)"
        : "Auditor Decision";

      return `
        <article class="screening-card is-light-${escapeHtml(light)}" data-screening-doc-id="${escapeHtml(docId)}">
          <div class="scr-card-head">
            <div class="scr-card-title-block">
              <div class="scr-card-title-row">
                ${renderTrafficLightPill(item)}
                ${overridePillHtml}
                <h3 class="scr-card-title">${escapeHtml(title)}</h3>
              </div>
              <div class="scr-card-badges">
                ${filename ? `<span class="pill pill-grey pill-xs mono">${escapeHtml(filename)}</span>` : ""}
                ${extBadge}
                ${orgPill}
                ${tagPills}
                ${moreTags}
              </div>
            </div>

            <div class="scr-card-head-right">
              <div class="scr-card-status-row">
                ${isStale ? '<span class="pill pill-amber">Stale · New Standard</span>' : ""}
                ${renderAuditorReviewPill(audStatus)}
              </div>
              <div class="scr-card-timestamps mono">
                ${uploadedLabel ? `<span>${escapeHtml(uploadedLabel)}</span>` : ""}
                <span>· ${escapeHtml(screenedLabel)}</span>
                ${modelLabel}
              </div>
            </div>
          </div>

          <div class="scr-card-body">
            <div class="scr-section">
              <span class="scr-section-label">Assessment &amp; Reason</span>
              <p class="scr-reason-text">${escapeHtml(reasonText)}</p>
            </div>

            ${findingsHtml}

            <div class="scr-guidance-box is-tone-${escapeHtml(light)}">
              <div class="scr-guidance-head">
                <span class="scr-section-label">Recommended Next Step (Evidence Guidance)</span>
                <span class="pill ${actBadgeCls} pill-xs">${escapeHtml(formatActionLabel(suggestedAct))}</span>
              </div>
              <p class="scr-guidance-text">${escapeHtml(adviceText)}</p>
              ${standardsHtml}
            </div>
          </div>

          <div class="scr-card-actions">
            <div class="scr-actions-left">
              <button type="button" class="btn btn-secondary btn-xs" data-scr-view-raw="${escapeHtml(docId)}">View Original</button>
              <button type="button" class="btn btn-secondary btn-xs" data-scr-deep-verify="${escapeHtml(docId)}">Deep-Verify in Audit Q&amp;A</button>
              <button type="button" class="btn btn-ghost btn-xs" data-scr-rescreen="${escapeHtml(docId)}">Re-Screen</button>
            </div>
            <div class="scr-actions-right">
              <button type="button" class="btn ${drawerOpen ? "btn-secondary" : "btn-primary"} btn-xs" data-scr-toggle-signoff="${escapeHtml(docId)}" aria-expanded="${drawerOpen ? "true" : "false"}">${escapeHtml(decisionBtnLabel)}</button>
            </div>
          </div>

          <div class="scr-signoff-drawer" data-scr-drawer="${escapeHtml(docId)}"${drawerOpen ? "" : " hidden"}>
            ${reviewedBannerHtml}
            ${
              isReviewed
                ? `<div class="scr-locked-footer">
                    <span class="muted-sm">Finalized on Immutable Audit Ledger — locked against duplicate sign-off. Run <strong>Re-Screen</strong> to open a new audit cycle.</span>
                    <button type="button" class="btn btn-secondary btn-xs" data-scr-rescreen="${escapeHtml(docId)}">Re-Screen to Re-Audit</button>
                  </div>`
                : `<div class="alert-inline alert-warn scr-rbac-warning"${isReadOnly ? "" : " hidden"}>
                    Active role is <strong>read_only</strong>. Recording an auditor sign-off will be blocked by live RBAC enforcement (HTTP 403). Switch to <strong>auditor</strong> in the sidebar to approve or reject.
                  </div>
                  <div class="scr-signoff-form" data-scr-form="${escapeHtml(docId)}">
                    <div class="scr-signoff-grid">
                      <div class="field-group">
                        <label class="field-label">Final Posture (Override)</label>
                        <select class="select-input mono" data-scr-field="posture">
                          ${postureOptions}
                        </select>
                      </div>
                      <div class="field-group">
                        <label class="field-label">Evidence Action</label>
                        <select class="select-input" data-scr-field="action">
                          ${actionOptions}
                        </select>
                      </div>
                      <div class="field-group">
                        <label class="field-label">Reviewer Identity</label>
                        <input type="text" class="input-text" data-scr-field="reviewer" value="${escapeHtml(defaultReviewer)}" placeholder="auditor@company.com">
                      </div>
                      <div class="field-group">
                        <label class="field-label">Auditor Justification / Note</label>
                        <input type="text" class="input-text" data-scr-field="note" value="${escapeHtml(defaultNote)}" placeholder="Record objective audit justification or follow-up instructions…">
                      </div>
                    </div>
                    <div class="scr-signoff-error" data-scr-error="${escapeHtml(docId)}" hidden></div>
                    <div class="scr-signoff-actions">
                      <button type="button" class="btn btn-success btn-xs" data-scr-decision="approve" data-doc-id="${escapeHtml(docId)}">Approve &amp; Record</button>
                      <button type="button" class="btn btn-danger btn-xs" data-scr-decision="reject" data-doc-id="${escapeHtml(docId)}">Reject &amp; Flag</button>
                    </div>
                  </div>`
            }
          </div>
        </article>`;
    })
    .join("");
}

async function loadScreening({ silent = false } = {}) {
  updateScreeningExportLink();
  const qs = buildScreeningQueryParams().toString();
  const url = qs ? `/api/screening?${qs}` : "/api/screening";

  try {
    const data = await apiFetch(url);
    const items = Array.isArray(data.items) ? data.items : [];
    state.screening.items = items;
    state.screening.summary = data.summary || state.screening.summary;
    state.screening.standardsVersion = data.standards_version ?? state.screening.standardsVersion;
    state.screening.loaded = true;

    updateScreeningWorkerPill(data.worker);
    renderScreeningSummary();
    populateScreeningFilterFacets(items);

    const listEl = $("screening-list");
    const typingInsideList = Boolean(
      silent &&
        listEl &&
        document.activeElement &&
        listEl.contains(document.activeElement) &&
        ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)
    );

    if (!typingInsideList) {
      renderScreeningList();
    } else {
      const countEl = $("scr-filter-count");
      if (countEl) countEl.textContent = `${items.length} item${items.length === 1 ? "" : "s"}`;
    }

    if (data.worker && data.worker.running) {
      scheduleScreeningPoll(SCREENING_POLL_INTERVAL_MS);
    } else {
      stopScreeningPoll();
    }
  } catch (err) {
    stopScreeningPoll();
    if (!silent) {
      const listEl = $("screening-list");
      if (listEl) {
        listEl.innerHTML = `<div class="empty-compact">Failed to load preliminary evidence screening: ${escapeHtml(err.message)}</div>`;
      }
    }
  }
}

function triggerScreeningAutoSync() {
  fetch("/api/screening/auto-sync", { method: "POST" })
    .then((resp) => (resp.ok ? resp.json() : null))
    .then((data) => {
      if (!data) return;
      if (data.standards_version !== undefined) {
        state.screening.standardsVersion = data.standards_version;
        const stdEl = $("screening-std-ver");
        if (stdEl) stdEl.textContent = `Standards Rev #${data.standards_version}`;
      }
      if (data.prewarm && data.prewarm.status) {
        const busy = applyGpuStatus(data.prewarm.status);
        if (busy) {
          state.gpu.wasBusy = true;
          scheduleGpuPoll(GPU_POLL_INTERVAL_MS);
        }
      }
      if (data.worker) {
        updateScreeningWorkerPill(data.worker);
      }
      const queued = Number(data.queued_docs || 0);
      const stale = Number(data.stale_docs || 0);
      if ((data.worker && data.worker.running) || queued > 0 || stale > 0) {
        if (state.activeTab === "screening") {
          loadScreening({ silent: true });
        } else {
          scheduleScreeningPoll(1200);
        }
      }
    })
    .catch(() => {
      // Silent fire-and-forget auto-sync on tab switch.
    });
}

async function runScreeningBatch({ docId = null, force = false, triggerBtn = null } = {}) {
  const prevLabel = triggerBtn ? triggerBtn.textContent : "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Queuing…";
  }

  try {
    const body = { force: Boolean(force) };
    if (docId) body.doc_id = docId;
    const res = await apiFetch("/api/screening/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res && res.worker) {
      updateScreeningWorkerPill(res.worker);
    }
    const queued = Number((res && res.queued_docs) || 0);
    if (queued > 0) {
      showToast(
        docId
          ? "Queued document for fresh preliminary screening."
          : `Queued ${queued} document${queued === 1 ? "" : "s"} for preliminary screening.`,
        "info"
      );
      await loadScreening({ silent: true });
      scheduleScreeningPoll(1200);
    } else {
      showToast("All matching documents are already screened and up to date.", "info");
      await loadScreening({ silent: true });
    }
  } catch (err) {
    showToast(`Screening request failed: ${err.message}`, "error");
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = prevLabel;
    }
  }
}

async function submitScreeningDecision(docId, approved, formEl, triggerBtn = null) {
  if (!docId || !formEl) return;
  const postureSel = formEl.querySelector('[data-scr-field="posture"]');
  const actionSel = formEl.querySelector('[data-scr-field="action"]');
  const reviewerInput = formEl.querySelector('[data-scr-field="reviewer"]');
  const noteInput = formEl.querySelector('[data-scr-field="note"]');
  const errorEl = formEl.querySelector(".scr-signoff-error");

  const final_posture_override = postureSel && postureSel.value ? postureSel.value : null;
  const action_required = (actionSel && actionSel.value) || null;
  const reviewer = (reviewerInput && reviewerInput.value.trim()) || "alice.auditor@alphashield.nz";
  const note =
    (noteInput && noteInput.value.trim()) ||
    (approved ? "Approved after preliminary evidence review." : "Rejected pending remediation or replacement evidence.");

  const actionBtns = [...formEl.querySelectorAll("[data-scr-decision]")];
  actionBtns.forEach((b) => {
    b.disabled = true;
  });
  if (errorEl) {
    errorEl.hidden = true;
    errorEl.textContent = "";
  }

  try {
    const res = await apiFetch(`/api/screening/${encodeURIComponent(docId)}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        approved: Boolean(approved),
        reviewer,
        note,
        role: state.role,
        final_posture_override,
        action_required,
      }),
    });
    const decId = res && res.decision && res.decision.id ? ` (${res.decision.id})` : "";
    showToast(
      approved ? `Auditor approval recorded${decId}.` : `Evidence rejected & flagged${decId}.`,
      approved ? "success" : "warn"
    );
    await loadScreening({ silent: false });
    loadAuditDecisions();
    refreshHealth();
  } catch (err) {
    const isForbidden = err.status === 403 || String(err.message || "").toUpperCase().includes("PERMISSION");
    const msg = isForbidden
      ? `RBAC Blocked (HTTP 403): ${err.message}. Switch active role to "auditor" in the sidebar to submit sign-off.`
      : `Failed to record decision: ${err.message}`;
    if (errorEl) {
      errorEl.textContent = msg;
      errorEl.hidden = false;
    }
    showToast(msg, isForbidden ? "warn" : "error");
    actionBtns.forEach((b) => {
      b.disabled = false;
    });
    if (triggerBtn) triggerBtn.focus();
  }
}

function selectOrInsertOption(selectEl, value) {
  if (!selectEl || !value) return;
  const hasOpt = [...selectEl.options].some((o) => o.value === value);
  if (!hasOpt) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = value;
    selectEl.appendChild(opt);
  }
  selectEl.value = value;
}

function deepVerifyFromScreening(docId) {
  const item = state.screening.items.find((x) => x.doc_id === docId);
  if (!item) return;

  const title = item.title || item.filename || docId;
  const filename = item.filename || "";
  const controls = [...new Set([...(item.mapped_controls || []), ...(item.control_tags || [])])].filter(Boolean);
  const controlText = controls.length ? ` against control ${controls.slice(0, 3).join(", ")}` : "";
  const query = `Deep-verify evidence "${title}"${filename && filename !== title ? ` (${filename})` : ""}${controlText}: confirm objective facts, check alignment with standards and organization scope, and advise final compliance posture.`;

  switchTab("agent");

  const queryEl = $("agent-query");
  if (queryEl) {
    queryEl.value = query;
  }

  const orgSel = $("agent-org-filter");
  if (orgSel) {
    if (item.organization) {
      selectOrInsertOption(orgSel, item.organization);
    } else {
      orgSel.value = "";
    }
  }

  const tagSel = $("agent-tag-filter");
  if (tagSel) {
    if (controls.length) {
      selectOrInsertOption(tagSel, controls[0]);
    } else {
      tagSel.value = "";
    }
  }

  if (queryEl) {
    queryEl.focus();
    queryEl.scrollIntoView({ behavior: "smooth", block: "center" });
  }
  showToast(`Loaded "${title}" into Audit Q&A for deep verification.`, "info");
}

function fillOrgProfileForm(profile) {
  const nameEl = $("org-profile-name");
  const visionEl = $("org-profile-vision");
  const scopeEl = $("org-profile-scope");
  const indEl = $("org-profile-industry");
  const jurEl = $("org-profile-jurisdiction");
  const riskEl = $("org-profile-risk");
  const assetsEl = $("org-profile-assets");
  const updatedEl = $("org-profile-updated");
  const pillEl = $("org-context-active-pill");

  if (!profile) {
    if (nameEl) nameEl.value = "";
    if (visionEl) visionEl.value = "";
    if (scopeEl) scopeEl.value = "";
    if (indEl) indEl.value = "";
    if (jurEl) jurEl.value = "";
    if (riskEl) riskEl.value = "";
    if (assetsEl) assetsEl.value = "";
    if (updatedEl) updatedEl.textContent = "New profile";
    if (pillEl) pillEl.textContent = "New Organization";
    return;
  }

  if (nameEl) nameEl.value = profile.org_name || "";
  if (visionEl) visionEl.value = profile.vision || "";
  if (scopeEl) scopeEl.value = profile.isms_scope || "";
  if (indEl) indEl.value = profile.industry || "";
  if (jurEl) jurEl.value = profile.jurisdiction || "";
  if (riskEl) riskEl.value = profile.risk_appetite || "";
  if (assetsEl) assetsEl.value = profile.key_assets || "";
  if (updatedEl) {
    updatedEl.textContent = profile.updated_at ? `Updated ${formatDateTime(profile.updated_at)}` : "";
  }
  if (pillEl) pillEl.textContent = profile.org_name || "Organization";
}

async function loadOrgProfiles() {
  const sel = $("org-profile-select");
  try {
    const data = await apiFetch("/api/org-profiles");
    const items = Array.isArray(data.items) ? data.items : [];
    state.screening.orgProfiles = items;
    state.screening.orgProfilesLoaded = true;

    if (sel) {
      const optionsHtml = items
        .map((p) => `<option value="${escapeHtml(p.org_name)}">${escapeHtml(p.org_name)}</option>`)
        .join("");
      sel.innerHTML = `${optionsHtml}<option value="__new__">+ New Organization</option>`;
    }

    let selected = items.find((p) => p.org_name === state.screening.selectedOrgName) || items[0] || null;
    if (selected) {
      state.screening.selectedOrgName = selected.org_name;
      if (sel) sel.value = selected.org_name;
      fillOrgProfileForm(selected);
    } else {
      if (sel) sel.value = "__new__";
      fillOrgProfileForm(null);
    }

    populateScreeningFilterFacets(state.screening.items);
  } catch {
    const pillEl = $("org-context-active-pill");
    if (pillEl && !state.screening.orgProfilesLoaded) {
      pillEl.textContent = "Context Unavailable";
    }
  }
}

async function handleOrgProfileSubmit(event) {
  event.preventDefault();
  const orgName = ($("org-profile-name") && $("org-profile-name").value.trim()) || "";
  if (!orgName) {
    showToast("Please enter an Organization Name.", "warn");
    return;
  }

  const btn = $("btn-save-org-profile");
  const payload = {
    vision: ($("org-profile-vision") && $("org-profile-vision").value.trim()) || "",
    isms_scope: ($("org-profile-scope") && $("org-profile-scope").value.trim()) || "",
    industry: ($("org-profile-industry") && $("org-profile-industry").value.trim()) || "",
    jurisdiction: ($("org-profile-jurisdiction") && $("org-profile-jurisdiction").value.trim()) || "",
    risk_appetite: ($("org-profile-risk") && $("org-profile-risk").value.trim()) || "",
    key_assets: ($("org-profile-assets") && $("org-profile-assets").value.trim()) || "",
    rescreen: Boolean($("org-profile-rescreen") && $("org-profile-rescreen").checked),
  };

  if (btn) {
    btn.disabled = true;
    btn.textContent = "Saving…";
  }

  try {
    const res = await apiFetch(`/api/org-profiles/${encodeURIComponent(orgName)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.screening.selectedOrgName = orgName;
    await loadOrgProfiles();
    const rescreenMsg = res && res.rescreen_triggered ? " Re-screening queued." : "";
    showToast(`Saved ISO Clause 4–5 context for ${orgName}.${rescreenMsg}`, "success");
    if (res && res.rescreen_triggered) {
      await loadScreening({ silent: true });
      scheduleScreeningPoll(1200);
    }
  } catch (err) {
    showToast(`Failed to save organization context: ${err.message}`, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Save Context";
    }
  }
}

function applyScreeningFiltersFromInputs({ immediate = true } = {}) {
  state.screening.filters.traffic_light = ($("scr-filter-light") && $("scr-filter-light").value) || "";
  state.screening.filters.organization = ($("scr-filter-org") && $("scr-filter-org").value) || "";
  state.screening.filters.control_tag = ($("scr-filter-control") && $("scr-filter-control").value) || "";
  state.screening.filters.auditor_status = ($("scr-filter-auditor") && $("scr-filter-auditor").value) || "";
  state.screening.filters.search = ($("scr-filter-search") && $("scr-filter-search").value) || "";
  syncScreeningKpiHighlights();
  updateScreeningExportLink();
  if (immediate) {
    loadScreening({ silent: false });
  }
}

function resetScreeningFilters() {
  state.screening.filters = {
    traffic_light: "",
    organization: "",
    control_tag: "",
    auditor_status: "",
    search: "",
  };
  if ($("scr-filter-light")) $("scr-filter-light").value = "";
  if ($("scr-filter-org")) $("scr-filter-org").value = "";
  if ($("scr-filter-control")) $("scr-filter-control").value = "";
  if ($("scr-filter-auditor")) $("scr-filter-auditor").value = "";
  if ($("scr-filter-search")) $("scr-filter-search").value = "";
  syncScreeningKpiHighlights();
  updateScreeningExportLink();
  loadScreening({ silent: false });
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
    loadScreening({ silent: true });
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
  state.agent.activePriorDecisions = [];
  state.agent.activeToolCalls = [];
  state.agent.activeContext = null;
  state.agent.activeInjection = false;
  state.agent.activeInjectionMatches = [];
  state.agent.activeMeta = {};

  resetDag("Starting LangGraph Stream…", "pill-blue");
  renderInterruptCard(null);
  renderInjectionBanner();
  renderPriorAuditorDecisionsBanner();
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

function renderPriorAuditorDecisionsBanner() {
  const el = $("agent-auditor-decisions-banner");
  if (!el) return;
  const list = state.agent.activePriorDecisions || [];
  if (!list.length) {
    el.hidden = true;
    el.className = "auditor-decisions-banner";
    el.innerHTML = "";
    return;
  }
  const hasRed = list.some((d) => String(d.effective_traffic_light || "").toLowerCase() === "red");
  el.className = `auditor-decisions-banner${hasRed ? " has-red" : ""}`;
  el.hidden = false;
  const rowsHtml = list
    .map((d) => {
      const light = String(d.effective_traffic_light || "amber").toLowerCase();
      const pillCls = light === "green" ? "pill-green" : light === "red" ? "pill-red" : "pill-amber";
      const label =
        light === "green"
          ? "CERTIFIED GREEN"
          : light === "red"
          ? "AUDITOR RED"
          : "AUDITOR AMBER";
      return `
        <div class="auditor-decision-row">
          <span class="pill ${pillCls}">${escapeHtml(label)}</span>
          <strong>${escapeHtml(d.title || d.doc_id)}</strong>
          <span class="mono muted-sm">(${escapeHtml(d.auditor_posture || light)})</span>
          <span>by <span class="mono">${escapeHtml(d.auditor_reviewer || "auditor")}</span></span>
          ${d.decision_id ? `<span class="pill pill-grey pill-xs mono">${escapeHtml(d.decision_id)}</span>` : ""}
          ${d.auditor_note ? `<span>· ${escapeHtml(d.auditor_note)}</span>` : ""}
        </div>`;
    })
    .join("");
  el.innerHTML = `
    <div class="auditor-decisions-head">
      <span>Verified Human Auditor Decisions on Referenced Evidence</span>
      <span class="pill pill-grey pill-xs mono">${escapeHtml(list.length)} synced</span>
    </div>
    ${rowsHtml}`;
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
      if (Array.isArray(payload.prior_auditor_decisions)) {
        state.agent.activePriorDecisions = payload.prior_auditor_decisions;
        renderPriorAuditorDecisionsBanner();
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
      if (Array.isArray(payload.prior_auditor_decisions)) {
        state.agent.activePriorDecisions = payload.prior_auditor_decisions;
        renderPriorAuditorDecisionsBanner();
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
              const miniExtBadge =
                h.extraction_method === "vlm_ocr"
                  ? '<span class="pill pill-blue pill-xs">VLM OCR</span>'
                  : h.extraction_method === "hybrid_pdf"
                  ? '<span class="pill pill-blue pill-xs">Hybrid PDF</span>'
                  : "";
              return `
                <div class="compare-mini-hit">
                  <div class="compare-mini-top">
                    <span class="mono">#${idx + 1} · ${escapeHtml(formatScore(score, m.key === "hybrid_rrf" ? 4 : 3))}</span>
                    ${m.key === "hybrid_rerank" ? renderRankDeltaBadge(h.rank_delta) : ""}
                  </div>
                  <div class="compare-mini-title">${escapeHtml(h.doc_title || h.doc_id)} ${miniExtBadge}</div>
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
      const extractionBadge =
        h.extraction_method === "vlm_ocr"
          ? '<span class="pill pill-blue">VLM OCR</span>'
          : h.extraction_method === "hybrid_pdf"
          ? '<span class="pill pill-blue">Hybrid PDF</span>'
          : "";
      return `
        <article class="rag-hit-card">
          <div class="rag-hit-top">
            <div class="rag-hit-left">
              <span class="rank-num">#${escapeHtml(rankNum)}</span>
              ${renderRankDeltaBadge(h.rank_delta)}
              <span class="rag-hit-title">${escapeHtml(h.doc_title || h.doc_id || "Document")}</span>
              ${h.doc_type ? `<span class="pill pill-grey">${escapeHtml(h.doc_type)}</span>` : ""}
              ${extractionBadge}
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

    const allOrgs = [
      ...new Set([
        ...orgs,
        ...(state.screening.orgProfiles || []).map((p) => p.org_name).filter(Boolean),
      ]),
    ].sort((a, b) => a.localeCompare(b));
    populate("scr-filter-org", allOrgs, "All Organizations");
    populate("scr-filter-control", tags, "All Controls");

    for (const t of tags) state.ledger.knownControls.add(t);
    const ledgerCtrls = [...state.ledger.knownControls].sort((a, b) => a.localeCompare(b));
    populate("ledger-filter-control", ledgerCtrls, "Control: All");
  } catch {
    // Ignore facet load error if offline.
  }
}

function parseTagList(raw) {
  const seen = new Set();
  const tags = [];
  for (const part of String(raw || "").split(",")) {
    const clean = part.trim();
    if (!clean) continue;
    const key = clean.toUpperCase();
    if (!seen.has(key)) {
      seen.add(key);
      tags.push(clean);
    }
  }
  return tags;
}

function formatFileSize(bytes) {
  const n = Number(bytes || 0);
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.max(1, Math.round(n / 1024))} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function getFileRouteMeta(filename) {
  const lower = String(filename || "").toLowerCase();
  const dotIdx = lower.lastIndexOf(".");
  const ext = dotIdx >= 0 ? lower.slice(dotIdx) : "";
  if (IMAGE_FILE_EXTS.has(ext)) {
    return { label: "Local VLM", cls: "pill-blue" };
  }
  if (ext === ".pdf") {
    return { label: "Auto PDF", cls: "pill-violet" };
  }
  return { label: "Native Fast", cls: "pill-green" };
}

function renderExtractionBadge(method, ingestStatus = "indexed", { compact = true, alwaysShowPending = false } = {}) {
  const sizeCls = compact ? " pill-xs" : "";
  const m = String(method || "native_text").toLowerCase();
  if (m === "vlm_ocr") {
    return `<span class="pill pill-blue${sizeCls}">VLM OCR</span>`;
  }
  if (m === "hybrid_pdf") {
    return `<span class="pill pill-blue${sizeCls}">Hybrid PDF</span>`;
  }
  if (m === "pending_vlm") {
    if (!alwaysShowPending && String(ingestStatus || "indexed").toLowerCase() !== "indexed") {
      return "";
    }
    return `<span class="pill pill-amber${sizeCls}">Pending VLM</span>`;
  }
  return `<span class="pill pill-subtle${sizeCls}">Native</span>`;
}

function renderTagSourceBadge(tagSource, controlTags, { compact = true } = {}) {
  if (!Array.isArray(controlTags) || controlTags.length === 0) return "";
  const sizeCls = compact ? " pill-xs" : "";
  const src = String(tagSource || "").toLowerCase();
  if (src === "manual") {
    return `<span class="pill pill-green${sizeCls}">Manual</span>`;
  }
  if (src === "auto") {
    return `<span class="pill pill-amber${sizeCls}">Auto</span>`;
  }
  if (src === "manual+auto") {
    return `<span class="pill pill-blue${sizeCls}">Manual+Auto</span>`;
  }
  return "";
}

function renderIngestStatusBadge(status, { includeIndexed = false, compact = true } = {}) {
  const sizeCls = compact ? " pill-xs" : "";
  const st = String(status || "indexed").toLowerCase();
  if (st === "indexed") {
    return includeIndexed ? `<span class="pill pill-green${sizeCls}">Indexed</span>` : "";
  }
  if (st === "queued") {
    return `<span class="pill pill-amber${sizeCls}">Queued</span>`;
  }
  if (st === "parsing_vlm") {
    return `<span class="pill pill-blue${sizeCls} is-pulsing">Parsing VLM…</span>`;
  }
  if (st === "pending_vlm") {
    return `<span class="pill pill-red${sizeCls}">Pending VLM</span>`;
  }
  if (st === "failed") {
    return `<span class="pill pill-red${sizeCls}">Failed</span>`;
  }
  return `<span class="pill pill-grey${sizeCls}">${escapeHtml(st)}</span>`;
}

async function loadDocuments({ silent = false, refreshSelectedIfChanged = false, skipGpuTrigger = false } = {}) {
  try {
    const prevSelected = state.rag.selectedDocId
      ? state.rag.documents.find((d) => (d.id || d.doc_id) === state.rag.selectedDocId)
      : null;

    const data = await apiFetch("/api/documents");
    const docs = Array.isArray(data) ? data : data.documents || data.items || [];
    state.rag.documents = docs;
    $("vault-doc-count").textContent = `${docs.length} doc${docs.length === 1 ? "" : "s"}`;
    renderDocumentList();
    loadDocumentFacets();

    const hasActiveVisionDocs = docs.some(
      (d) => d.ingest_status === "queued" || d.ingest_status === "parsing_vlm"
    );
    if (!skipGpuTrigger && hasActiveVisionDocs && state.gpu.pollTimer === null) {
      state.gpu.vaultSyncActive = true;
      state.gpu.wasBusy = true;
      loadGpuStatus({ syncVault: false });
    }

    if (state.rag.selectedDocId) {
      const nextSelected = docs.find((d) => (d.id || d.doc_id) === state.rag.selectedDocId);
      const metaBar = $("vault-doc-meta-bar");
      const editingMeta = Boolean(metaBar && document.activeElement && metaBar.contains(document.activeElement));

      if (nextSelected && !editingMeta) {
        renderVaultDocMetaBar(nextSelected);
      }

      const statusChanged =
        prevSelected &&
        nextSelected &&
        (prevSelected.ingest_status !== nextSelected.ingest_status ||
          Number(prevSelected.chunk_count ?? 0) !== Number(nextSelected.chunk_count ?? 0));
      if (refreshSelectedIfChanged && statusChanged) {
        loadDocumentChunks(state.rag.selectedDocId);
      }
    }
  } catch (err) {
    if (!silent) {
      $("vault-doc-list").innerHTML = `<div class="empty-compact">Failed to load documents: ${escapeHtml(err.message)}</div>`;
    }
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
      const ingestStatus = doc.ingest_status || "indexed";
      const statusPill = renderIngestStatusBadge(ingestStatus);
      const extractionPill = renderExtractionBadge(doc.extraction_method, ingestStatus);
      const orgPill = doc.organization
        ? `<span class="pill pill-blue pill-xs">${escapeHtml(doc.organization)}</span>`
        : "";
      const tags = Array.isArray(doc.control_tags) ? doc.control_tags : [];
      const tagSourcePill = renderTagSourceBadge(doc.tag_source, tags);
      const tagPills = tags
        .slice(0, 4)
        .map((t) => `<span class="pill pill-violet pill-xs mono">${escapeHtml(t)}</span>`)
        .join("");
      const moreTagsPill =
        tags.length > 4 ? `<span class="pill pill-grey pill-xs mono">+${escapeHtml(tags.length - 4)}</span>` : "";
      const uploadedAt = doc.created_at ? formatDateTime(doc.created_at) : "";

      return `
        <button type="button" class="doc-item${isActive ? " is-active" : ""}" data-doc-id="${escapeHtml(docId)}">
          <div class="doc-item-top">
            <div class="doc-item-title">${escapeHtml(doc.title || doc.filename || docId)}</div>
            <span class="doc-item-chunks mono">${escapeHtml(doc.chunk_count ?? 0)} chunks</span>
          </div>
          ${uploadedAt ? `<div class="doc-item-time mono">Uploaded ${escapeHtml(uploadedAt)}</div>` : ""}
          <div class="doc-item-meta">
            ${statusPill}
            ${extractionPill}
            <span class="pill pill-grey pill-xs">${escapeHtml(doc.doc_type || "doc")}</span>
            ${orgPill}
          </div>
          ${
            tags.length
              ? `<div class="doc-item-tags">${tagSourcePill}${tagPills}${moreTagsPill}</div>`
              : ""
          }
        </button>`;
    })
    .join("");
}

function renderVaultDocMetaBar(doc) {
  const bar = $("vault-doc-meta-bar");
  if (!bar) return;
  if (!doc) {
    bar.hidden = true;
    bar.innerHTML = "";
    return;
  }

  const docId = doc.id || doc.doc_id;
  const ingestStatus = String(doc.ingest_status || "indexed").toLowerCase();
  const needsRetry = ingestStatus === "pending_vlm" || ingestStatus === "failed";
  const tags = Array.isArray(doc.control_tags) ? doc.control_tags : [];
  const extractionPill = renderExtractionBadge(doc.extraction_method, ingestStatus, {
    compact: false,
    alwaysShowPending: true,
  });
  const tagSourcePill =
    renderTagSourceBadge(doc.tag_source, tags, { compact: false }) ||
    '<span class="pill pill-subtle">Tag Source: None</span>';
  const statusPill = renderIngestStatusBadge(ingestStatus, { includeIndexed: true, compact: false });
  const extPill = doc.source_ext ? `<span class="pill pill-grey mono">${escapeHtml(doc.source_ext)}</span>` : "";
  const uploadedPill = doc.created_at
    ? `<span class="pill pill-subtle mono" title="${escapeHtml(doc.created_at)}">Uploaded ${escapeHtml(formatDateTime(doc.created_at))}</span>`
    : "";

  const retryBtnHtml = needsRetry
    ? `<button type="button" class="btn btn-secondary btn-xs" id="btn-retry-vision" data-retry-vision-doc="${escapeHtml(docId)}">Retry Vision</button>`
    : "";
  const isSeededDoc = String(docId).startsWith("FIN-");
  const deleteBtnHtml = isSeededDoc
    ? ""
    : `<button type="button" class="btn btn-danger-outline btn-xs" id="btn-delete-doc" data-delete-doc="${escapeHtml(docId)}">Delete Doc</button>`;
  const errorBoxHtml =
    needsRetry && doc.ingest_error
      ? `<div class="vault-meta-error"><strong>Vision / Ingest Notice:</strong> ${escapeHtml(doc.ingest_error)}</div>`
      : "";

  bar.hidden = false;
  bar.innerHTML = `
    <div class="vault-meta-status-row">
      <div class="vault-meta-badges">
        ${statusPill}
        ${extractionPill}
        ${tagSourcePill}
        ${extPill}
        ${uploadedPill}
      </div>
      <div class="vault-meta-actions">
        <button type="button" class="btn btn-secondary btn-xs" id="btn-view-raw-doc" data-view-raw-doc="${escapeHtml(docId)}">View Original</button>
        ${retryBtnHtml}
        ${deleteBtnHtml}
      </div>
    </div>
    ${errorBoxHtml}
    <form class="vault-meta-form" id="vault-meta-form" data-doc-id="${escapeHtml(docId)}">
      <div class="vault-meta-field">
        <label for="vault-meta-org">Organization</label>
        <input type="text" id="vault-meta-org" class="input-text" value="${escapeHtml(doc.organization || "")}" placeholder="e.g. KiwiPay">
      </div>
      <div class="vault-meta-field">
        <label for="vault-meta-tags">Control Tags (comma-separated)</label>
        <input type="text" id="vault-meta-tags" class="input-text mono" value="${escapeHtml(tags.join(", "))}" placeholder="e.g. A.5.15, A.8.13">
      </div>
      <button type="submit" class="btn btn-primary btn-xs" id="btn-save-doc-meta">Save Tags</button>
    </form>`;
}

async function deleteVaultDocument(docId, triggerBtn = null) {
  if (!docId) return;
  const doc = state.rag.documents.find((d) => (d.id || d.doc_id) === docId);
  const label = (doc && (doc.title || doc.filename)) || docId;
  const confirmed = window.confirm(
    `Delete "${label}" (${docId}) and all its indexed chunks from the Knowledge Vault? Immutable Audit Ledger records will remain untouched.`
  );
  if (!confirmed) return;

  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Deleting…";
  }
  try {
    const res = await apiFetch(`/api/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
    });
    if (state.rag.selectedDocId === docId) {
      state.rag.selectedDocId = null;
      $("vault-chunks-title").textContent = "Chunk Inspector";
      $("vault-chunks-count").textContent = "Select a doc";
      renderVaultDocMetaBar(null);
      $("vault-chunk-list").innerHTML =
        '<div class="empty-compact">Document deleted. Select another document on the left to inspect its chunks.</div>';
    }
    await loadDocuments({ silent: true });
    refreshHealth();
    const removedNote = res && res.file_removed ? " and removed original file" : "";
    showToast(`Deleted ${label} (${res.chunks_deleted ?? 0} chunks${removedNote}).`, "success");
  } catch (err) {
    showToast(`Delete failed: ${err.message}`, "error");
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = "Delete Doc";
    }
  }
}

function closeRawDocumentViewer() {
  const modal = $("raw-viewer-modal");
  if (!modal) return;
  modal.hidden = true;
  const body = $("raw-viewer-body");
  if (body) body.innerHTML = "";
}

async function openRawDocumentViewer(docId) {
  if (!docId) return;
  const modal = $("raw-viewer-modal");
  const titleEl = $("raw-viewer-title");
  const pillsEl = $("raw-viewer-pills");
  const bodyEl = $("raw-viewer-body");
  const openTabEl = $("raw-viewer-open-tab");
  const downloadEl = $("raw-viewer-download");
  if (!modal || !bodyEl) return;

  let doc = state.rag.documents.find((d) => (d.id || d.doc_id) === docId);
  if (!doc) {
    const scr = state.screening.items.find((s) => s.doc_id === docId);
    if (scr) {
      doc = {
        id: scr.doc_id,
        doc_id: scr.doc_id,
        title: scr.title,
        filename: scr.filename,
        has_raw_file: scr.has_raw_file,
        created_at: scr.uploaded_at,
      };
    } else {
      doc = {};
    }
  }
  const rawUrl = `/api/documents/${encodeURIComponent(docId)}/raw`;
  const downloadUrl = `${rawUrl}?download=1`;
  const filename = doc.filename || doc.title || docId;
  const ext = String(doc.source_ext || (filename.includes(".") ? `.${filename.split(".").pop()}` : "")).toLowerCase();
  const sha = doc.sha256 ? String(doc.sha256).slice(0, 14) : "";
  const uploadedAt = doc.created_at ? formatDateTime(doc.created_at) : "";
  const hasRawFile = doc.has_raw_file === true;
  const isImage = [".png", ".jpg", ".jpeg", ".webp"].includes(ext);
  const isOffice = [".docx", ".xlsx", ".pptx"].includes(ext);
  const isPdf = ext === ".pdf";

  titleEl.textContent = `${doc.title || filename}`;
  pillsEl.innerHTML = `
    <span class="pill pill-grey mono">${escapeHtml(filename)}</span>
    ${ext ? `<span class="pill pill-blue mono">${escapeHtml(ext)}</span>` : ""}
    ${
      hasRawFile
        ? '<span class="pill pill-green">Original Archived</span>'
        : '<span class="pill pill-amber">Reconstructed Text Only</span>'
    }
    ${uploadedAt ? `<span class="pill pill-subtle mono">${escapeHtml(uploadedAt)}</span>` : ""}
    ${sha ? `<span class="pill pill-subtle mono">SHA-256: ${escapeHtml(sha)}…</span>` : ""}
  `;
  if (openTabEl) {
    openTabEl.href = rawUrl;
    openTabEl.hidden = !hasRawFile || isOffice;
  }
  if (downloadEl) {
    downloadEl.href = downloadUrl;
    downloadEl.textContent = hasRawFile ? "Download Original" : "Download Text";
    downloadEl.setAttribute("download", hasRawFile ? filename : `${filename}.txt`);
  }

  bodyEl.innerHTML = '<div class="empty-compact">Loading original source…</div>';
  modal.hidden = false;

  const renderChunkFallback = async (warnMsg) => {
    try {
      const data = await apiFetch(`/api/documents/${encodeURIComponent(docId)}/chunks`);
      const chunks = Array.isArray(data) ? data : data.chunks || data.items || [];
      const combined = chunks.length
        ? chunks.map((c) => `### [${c.locator || `chunk-${c.chunk_index}`}]\n${c.content || ""}`).join("\n\n")
        : "(No indexed chunks available for this document yet.)";
      bodyEl.innerHTML = `
        <div class="raw-viewer-warn">${warnMsg}</div>
        <pre class="raw-viewer-pre mono">${escapeHtml(combined)}</pre>`;
    } catch (err) {
      bodyEl.innerHTML = `<div class="raw-viewer-warn">${warnMsg}</div><div class="empty-compact">Preview unavailable: ${escapeHtml(err.message)}</div>`;
    }
  };

  // Exception path: original file was not archived (pre-v1.3.1 upload, seeded FIN-* doc, or removed on disk).
  if (!hasRawFile) {
    const reason = String(docId).startsWith("FIN-")
      ? "Built-in seeded demo document — displaying full reconstructed text from indexed chunks."
      : "Original binary was not archived for this earlier upload (or is no longer on disk). Displaying reconstructed text from indexed chunks below. Re-upload this file if you need its original binary archived.";
    await renderChunkFallback(reason);
    return;
  }

  // Image files with archived binary: display original image inline with CSP-safe error fallback.
  if (isImage) {
    bodyEl.innerHTML = `
      <div class="raw-viewer-note">
        Viewing exact original uploaded image archived on disk. Compare directly against VLM OCR chunks to verify accuracy.
      </div>
      <div class="raw-viewer-img-wrap">
        <img class="raw-viewer-img" id="raw-viewer-img-el" src="${escapeHtml(rawUrl)}" alt="${escapeHtml(filename)}">
      </div>`;
    const imgEl = $("raw-viewer-img-el");
    if (imgEl) {
      imgEl.addEventListener("error", () => {
        renderChunkFallback(
          "Original image could not be loaded (file missing or server restart required). Showing reconstructed chunks below."
        );
      });
    }
    return;
  }

  // PDF & Office binaries with archived original file: direct open/download + full extracted text preview.
  if (isPdf || isOffice) {
    const noteText = isPdf
      ? "Original PDF archived on disk. Click <strong>Open in New Tab</strong> to inspect native PDF pages, or review extracted text below."
      : "Original Office document archived on disk. Click <strong>Download Original</strong> to open in Excel / Word / PowerPoint, or review converted Markdown below.";
    try {
      const data = await apiFetch(`/api/documents/${encodeURIComponent(docId)}/chunks`);
      const chunks = Array.isArray(data) ? data : data.chunks || data.items || [];
      const combined = chunks.length
        ? chunks.map((c) => `### [${c.locator || `chunk-${c.chunk_index}`}]\n${c.content || ""}`).join("\n\n")
        : "(Document has no indexed text chunks yet — still queued or pending Vision OCR.)";
      bodyEl.innerHTML = `
        <div class="raw-viewer-note">${noteText}</div>
        <pre class="raw-viewer-pre mono">${escapeHtml(combined)}</pre>`;
    } catch (err) {
      bodyEl.innerHTML = `<div class="raw-viewer-note">${noteText}</div><div class="empty-compact">Preview unavailable: ${escapeHtml(err.message)}</div>`;
    }
    return;
  }

  // Text / Markdown / CSV / JSON / Log with archived original file: fetch exact raw bytes.
  try {
    const resp = await fetch(rawUrl);
    if (!resp.ok) {
      await renderChunkFallback(
        `Original source endpoint returned HTTP ${resp.status} (if you just updated code, restart the server). Showing reconstructed chunks below.`
      );
      return;
    }
    const sourceMode = resp.headers.get("X-Source-Mode") || "original";
    const rawText = await resp.text();
    const noteHtml =
      sourceMode === "reconstructed"
        ? '<div class="raw-viewer-warn">Original file not archived on disk — displaying reconstructed text from ordered chunks.</div>'
        : '<div class="raw-viewer-note">Viewing exact raw source file archived on disk (unmodified original).</div>';
    bodyEl.innerHTML = `${noteHtml}<pre class="raw-viewer-pre mono">${escapeHtml(rawText)}</pre>`;
  } catch (err) {
    await renderChunkFallback(`Could not fetch original source (${escapeHtml(err.message)}). Showing reconstructed chunks below.`);
  }
}

async function retryDocumentVision(docId, triggerBtn = null) {
  if (!docId) return;
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Queuing…";
  }
  try {
    const res = await apiFetch(`/api/documents/${encodeURIComponent(docId)}/retry-vision`, {
      method: "POST",
    });
    if (res && res.document) {
      const idx = state.rag.documents.findIndex((d) => (d.id || d.doc_id) === docId);
      if (idx >= 0) {
        state.rag.documents[idx] = res.document;
        renderDocumentList();
        if (state.rag.selectedDocId === docId) {
          renderVaultDocMetaBar(res.document);
        }
      }
    }
    showToast("Re-queued document for local Vision model parsing.", "info");
    state.gpu.vaultSyncActive = true;
    state.gpu.wasBusy = true;
    await loadDocuments({ silent: true, skipGpuTrigger: true });
    loadGpuStatus({ syncVault: false });
  } catch (err) {
    showToast(`Retry Vision failed: ${err.message}`, "error");
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = "Retry Vision";
    }
  }
}

async function saveDocumentMetadata(docId) {
  if (!docId) return;
  const orgInput = $("vault-meta-org");
  const tagsInput = $("vault-meta-tags");
  const saveBtn = $("btn-save-doc-meta");
  const organization = (orgInput && orgInput.value.trim()) || "";
  const control_tags = parseTagList(tagsInput ? tagsInput.value : "");

  if (saveBtn) {
    saveBtn.disabled = true;
    saveBtn.textContent = "Saving…";
  }
  try {
    const res = await apiFetch(`/api/documents/${encodeURIComponent(docId)}/metadata`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ organization, control_tags }),
    });
    const updatedDoc = (res && res.document) || null;
    if (updatedDoc) {
      const idx = state.rag.documents.findIndex((d) => (d.id || d.doc_id) === docId);
      if (idx >= 0) state.rag.documents[idx] = updatedDoc;
      renderDocumentList();
      renderVaultDocMetaBar(updatedDoc);
    } else {
      await loadDocuments({ silent: true, skipGpuTrigger: true });
    }
    loadDocumentFacets();
    showToast("Saved document metadata & control tags.", "success");
  } catch (err) {
    showToast(`Failed to save metadata: ${err.message}`, "error");
  } finally {
    const btnNow = $("btn-save-doc-meta");
    if (btnNow) {
      btnNow.disabled = false;
      btnNow.textContent = "Save Tags";
    }
  }
}

async function loadDocumentChunks(docId) {
  if (!docId) return;
  state.rag.selectedDocId = docId;
  renderDocumentList();

  const doc = state.rag.documents.find((d) => (d.id || d.doc_id) === docId);
  $("vault-chunks-title").textContent = doc ? doc.title || docId : docId;
  $("vault-chunks-count").textContent = "Loading…";
  renderVaultDocMetaBar(doc || null);
  $("vault-chunk-list").innerHTML = '<div class="empty-compact">Loading chunks…</div>';

  try {
    const data = await apiFetch(`/api/documents/${encodeURIComponent(docId)}/chunks`);
    const chunks = Array.isArray(data) ? data : data.chunks || data.items || [];
    $("vault-chunks-count").textContent = `${chunks.length} chunk${chunks.length === 1 ? "" : "s"}`;

    if (!chunks.length) {
      const st = String((doc && doc.ingest_status) || "indexed").toLowerCase();
      if (st === "queued" || st === "parsing_vlm") {
        $("vault-chunk-list").innerHTML =
          '<div class="empty-compact">Queued for local Vision model OCR… Chunks will appear automatically when parsing finishes.</div>';
      } else if (st === "pending_vlm" || st === "failed") {
        $("vault-chunk-list").innerHTML =
          '<div class="empty-compact">No chunks indexed yet because Vision parsing did not complete. Click <strong>Retry Vision</strong> above to re-run.</div>';
      } else {
        $("vault-chunk-list").innerHTML = '<div class="empty-compact">This document has no chunks.</div>';
      }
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

function setSelectedUploadFiles(fileList) {
  const files = Array.from(fileList || []);
  state.rag.selectedFiles = files;
  renderSelectedFiles();
}

function renderSelectedFiles() {
  const listEl = $("upload-selected-files");
  const labelEl = $("upload-file-label");
  const files = state.rag.selectedFiles || [];

  if (!files.length) {
    if (listEl) {
      listEl.hidden = true;
      listEl.innerHTML = "";
    }
    if (labelEl) {
      labelEl.textContent = "or click to browse one or multiple local evidence files";
    }
    return;
  }

  const totalBytes = files.reduce((acc, f) => acc + Number(f.size || 0), 0);
  if (labelEl) {
    labelEl.textContent = `${files.length} file${files.length === 1 ? "" : "s"} selected (${formatFileSize(totalBytes)} total) — click or drop to replace`;
  }

  if (listEl) {
    listEl.hidden = false;
    listEl.innerHTML = files
      .map((f, idx) => {
        const route = getFileRouteMeta(f.name);
        return `
          <div class="selected-file-row">
            <div class="selected-file-info">
              <span class="selected-file-name" title="${escapeHtml(f.name)}">${escapeHtml(f.name)}</span>
              <span class="selected-file-size mono">${escapeHtml(formatFileSize(f.size))}</span>
            </div>
            <div class="selected-file-actions">
              <span class="pill ${route.cls} pill-xs">${escapeHtml(route.label)}</span>
              <button type="button" class="selected-file-remove" data-remove-file-idx="${idx}" title="Remove file" aria-label="Remove ${escapeHtml(f.name)}">×</button>
            </div>
          </div>`;
      })
      .join("");
  }
}

async function loadControlCatalog() {
  const chips = [];
  const seen = new Set();

  const pushChip = (code, tooltip, isFramework = false) => {
    const clean = String(code || "").trim();
    if (!clean) return;
    const key = clean.toUpperCase();
    if (seen.has(key)) return;
    seen.add(key);
    chips.push({ code: clean, tooltip: tooltip || clean, isFramework });
  };

  try {
    const data = await apiFetch("/api/controls");
    const items = (data && Array.isArray(data.items) && data.items) || (Array.isArray(data) ? data : []);
    for (const item of items) {
      const code = item.control_code || item.code || item.id;
      const tip = [item.domain, item.title].filter(Boolean).join(" — ");
      pushChip(code, tip, false);
    }
    state.rag.controlsLoaded = true;
  } catch {
    // Fallback to standard built-in control codes if offline.
  }

  if (chips.length === 0) {
    for (const code of FALLBACK_CONTROL_CODES) {
      pushChip(code, `Control ${code}`, false);
    }
  }

  for (const fw of FRAMEWORK_CONTROL_CHIPS) {
    pushChip(fw, `Framework tag: ${fw}`, true);
  }

  state.rag.controls = chips;
  renderUploadControlChips();
}

function renderUploadControlChips() {
  const container = $("upload-control-chips");
  if (!container) return;
  const controls = state.rag.controls || [];
  if (!controls.length) {
    container.innerHTML = "";
    return;
  }

  container.innerHTML = controls
    .map(
      (c) =>
        `<button type="button" class="tag-chip${c.isFramework ? " is-framework" : ""}" data-tag-chip="${escapeHtml(c.code)}" aria-pressed="false" title="${escapeHtml(c.tooltip)}">${escapeHtml(c.code)}</button>`
    )
    .join("");
  syncUploadControlChips();
}

function syncUploadControlChips() {
  const input = $("upload-control-tags");
  const container = $("upload-control-chips");
  const modeSel = $("upload-tag-mode");
  const hintEl = $("upload-tag-mode-hint");

  const activeSet = new Set(parseTagList(input ? input.value : "").map((t) => t.toUpperCase()));
  if (container) {
    container.querySelectorAll(".tag-chip[data-tag-chip]").forEach((btn) => {
      const active = activeSet.has(String(btn.dataset.tagChip || "").toUpperCase());
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    const modeVal = (modeSel && modeSel.value) || "auto_if_blank";
    container.classList.toggle("is-muted", modeVal === "auto");
  }

  if (hintEl && modeSel) {
    const hints = {
      auto_if_blank: "Click chips below or type tags; blank auto-detects",
      manual: "Only the tags above will be applied",
      auto: "Manual tags ignored; controls will be auto-detected",
      merge: "Selected tags will merge with auto-detected controls",
    };
    hintEl.textContent = hints[modeSel.value] || hints.auto_if_blank;
  }
}

function toggleUploadControlTag(code) {
  const input = $("upload-control-tags");
  if (!input || !code) return;
  const current = parseTagList(input.value);
  const targetKey = code.toUpperCase();
  const existsIdx = current.findIndex((t) => t.toUpperCase() === targetKey);
  if (existsIdx >= 0) {
    current.splice(existsIdx, 1);
  } else {
    current.push(code);
  }
  input.value = current.join(", ");
  syncUploadControlChips();
}

async function handleUploadSubmit(event) {
  event.preventDefault();
  const resultWrap = $("upload-result");
  const statusEl = $("upload-status");
  const btn = $("btn-upload-doc");
  const title = $("upload-title").value.trim();
  const docType = $("upload-doc-type").value;
  const organization = ($("upload-org") && $("upload-org").value.trim()) || "";
  const controlTags = ($("upload-control-tags") && $("upload-control-tags").value.trim()) || "";
  const tagMode = ($("upload-tag-mode") && $("upload-tag-mode").value) || "auto_if_blank";
  const chunkSize = Number($("upload-chunk-size").value) || 450;
  const chunkOverlap = Number($("upload-chunk-overlap").value) || 80;
  const chunkStrategy = ($("upload-chunk-strategy") && $("upload-chunk-strategy").value) || "auto";

  const formData = new FormData();

  if (state.rag.uploadMode === "file") {
    const fileInput = $("upload-file");
    const files =
      state.rag.selectedFiles.length > 0
        ? state.rag.selectedFiles
        : Array.from((fileInput && fileInput.files) || []);
    if (!files.length) {
      showToast("Please choose one or more evidence files to upload.", "warn");
      return;
    }
    for (const file of files) {
      formData.append("files", file, file.name);
    }
    if (title) formData.append("title", title);
  } else {
    const pasted = $("upload-paste-text").value.trim();
    if (!pasted) {
      showToast("Please paste Markdown or policy text to ingest.", "warn");
      return;
    }
    formData.append("title", title || "Pasted Markdown Evidence");
    formData.append("content", pasted);
  }

  formData.append("doc_type", docType);
  if (organization) formData.append("organization", organization);
  if (controlTags) formData.append("control_tags", controlTags);
  formData.append("tag_mode", tagMode);
  formData.append("chunk_size", String(chunkSize));
  formData.append("chunk_overlap", String(chunkOverlap));
  formData.append("chunk_strategy", chunkStrategy);

  btn.disabled = true;
  btn.textContent = "Ingesting & Indexing…";
  if (resultWrap) resultWrap.hidden = true;

  try {
    const res = await apiFetch("/api/documents/upload", {
      method: "POST",
      body: formData,
    });

    const results =
      Array.isArray(res.results) && res.results.length
        ? res.results
        : [
            {
              document: res.document || res,
              chunks_created: res.chunks_created ?? (res.document && res.document.chunk_count) ?? res.chunk_count ?? 0,
              duplicate: Boolean(res.duplicate || (res.document && res.document.duplicate)),
              queued_for_vision: Boolean(res.queued_for_vision),
              message: res.message || "",
            },
          ];

    const queuedItems = results.filter((r) => Boolean(r.queued_for_vision));
    const dupItems = results.filter((r) => Boolean(r.duplicate));
    const indexedItems = results.filter((r) => !r.duplicate && !r.queued_for_vision);

    const summaryParts = [];
    if (indexedItems.length > 0) {
      summaryParts.push(`${indexedItems.length} indexed immediately`);
    }
    if (queuedItems.length > 0) {
      summaryParts.push(`${queuedItems.length} queued for local VLM micro-batch`);
    }
    if (dupItems.length > 0) {
      summaryParts.push(`${dupItems.length} duplicate${dupItems.length === 1 ? "" : "s"} skipped`);
    }
    const summaryText = summaryParts.join(" · ") || "Upload processed";

    const itemsHtml = results
      .map((r) => {
        const doc = r.document || {};
        const docId = doc.id || doc.doc_id || "";
        const docTitle = doc.title || doc.filename || docId || "Evidence";
        const tags = Array.isArray(doc.control_tags) ? doc.control_tags : [];
        const tagSrcPill = renderTagSourceBadge(doc.tag_source, tags);
        const tagPillsHtml = tags.length
          ? tags.map((t) => `<span class="pill pill-violet pill-xs mono">${escapeHtml(t)}</span>`).join("")
          : '<span class="muted-sm">No control tags</span>';

        let itemBadge = `<span class="pill pill-green pill-xs">Indexed · ${escapeHtml(r.chunks_created ?? doc.chunk_count ?? 0)} chunks</span>`;
        if (r.duplicate) {
          itemBadge = '<span class="pill pill-amber pill-xs">Duplicate Skipped</span>';
        } else if (r.queued_for_vision) {
          itemBadge = '<span class="pill pill-blue pill-xs">Queued for Local VLM</span>';
        }

        return `
          <div class="upload-result-item">
            <div class="upload-result-head">
              <span class="upload-result-title">${escapeHtml(docTitle)}</span>
              ${itemBadge}
            </div>
            <div class="upload-result-tags">
              ${tagSrcPill}
              ${tagPillsHtml}
            </div>
            ${r.message ? `<div class="muted-sm">${escapeHtml(r.message)}</div>` : ""}
          </div>`;
      })
      .join("");

    let alertCls = "alert-success";
    if (dupItems.length === results.length) {
      alertCls = "alert-warn";
    } else if (queuedItems.length > 0 && indexedItems.length === 0) {
      alertCls = "alert-info";
    }

    if (resultWrap) {
      resultWrap.className = `upload-status ${alertCls}`;
      resultWrap.hidden = false;
    }
    if (statusEl) {
      statusEl.innerHTML = `
        <div class="upload-result-summary">${escapeHtml(summaryText)}</div>
        <div class="upload-result-list">${itemsHtml}</div>`;
    }

    if (queuedItems.length > 0) {
      showToast(summaryText, "info");
    } else if (dupItems.length === results.length) {
      showToast(summaryText, "warn");
    } else {
      showToast(summaryText, "success");
    }

    state.rag.selectedFiles = [];
    $("upload-file").value = "";
    renderSelectedFiles();
    $("upload-paste-text").value = "";

    const firstDoc = (results[0] && results[0].document) || res.document || null;
    const firstDocId = firstDoc && (firstDoc.id || firstDoc.doc_id);

    await loadDocuments({ skipGpuTrigger: true });
    if (firstDocId) {
      loadDocumentChunks(firstDocId);
    }
    refreshHealth();

    if (queuedItems.length > 0) {
      state.gpu.vaultSyncActive = true;
      state.gpu.wasBusy = true;
      loadGpuStatus({ syncVault: false });
    }
  } catch (err) {
    if (resultWrap) {
      resultWrap.className = "upload-status alert-error";
      resultWrap.hidden = false;
    }
    if (statusEl) {
      statusEl.textContent = `Upload failed: ${err.message}`;
    }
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

function buildLedgerQueryParams() {
  const f = state.ledger.filters;
  const params = new URLSearchParams();
  if (f.control_code) params.set("control_code", f.control_code);
  if (f.posture) params.set("posture", f.posture);
  if (f.action_required) params.set("action_required", f.action_required);
  if (f.approved) params.set("approved", f.approved);
  if (f.search && f.search.trim()) params.set("search", f.search.trim());
  return params;
}

function updateLedgerExportLink() {
  const link = $("btn-export-decisions-csv");
  if (!link) return;
  const qs = buildLedgerQueryParams().toString();
  link.href = qs ? `/api/audit/decisions/export.csv?${qs}` : "/api/audit/decisions/export.csv";
}

function syncLedgerFiltersFromInputs() {
  state.ledger.filters.control_code = ($("ledger-filter-control") && $("ledger-filter-control").value) || "";
  state.ledger.filters.posture = ($("ledger-filter-posture") && $("ledger-filter-posture").value) || "";
  state.ledger.filters.action_required = ($("ledger-filter-action") && $("ledger-filter-action").value) || "";
  state.ledger.filters.approved = ($("ledger-filter-approved") && $("ledger-filter-approved").value) || "";
  state.ledger.filters.search = ($("ledger-filter-search") && $("ledger-filter-search").value) || "";
  updateLedgerExportLink();
}

function resetLedgerFilters() {
  state.ledger.filters = {
    control_code: "",
    posture: "",
    action_required: "",
    approved: "",
    search: "",
  };
  if ($("ledger-filter-control")) $("ledger-filter-control").value = "";
  if ($("ledger-filter-posture")) $("ledger-filter-posture").value = "";
  if ($("ledger-filter-action")) $("ledger-filter-action").value = "";
  if ($("ledger-filter-approved")) $("ledger-filter-approved").value = "";
  if ($("ledger-filter-search")) $("ledger-filter-search").value = "";
  updateLedgerExportLink();
  loadAuditDecisions();
}

async function loadAuditDecisions() {
  const tbody = $("audit-decisions-tbody");
  const countPill = $("ledger-count-pill");
  updateLedgerExportLink();
  if (!tbody) return;
  const qs = buildLedgerQueryParams().toString();
  const url = qs ? `/api/audit/decisions?${qs}` : "/api/audit/decisions";
  try {
    const data = await apiFetch(url);
    const items = Array.isArray(data) ? data : data.items || [];
    if (countPill) {
      countPill.textContent = `${items.length} decision${items.length === 1 ? "" : "s"}`;
    }

    let addedControl = false;
    for (const d of items) {
      if (d && d.control_code && !state.ledger.knownControls.has(d.control_code)) {
        state.ledger.knownControls.add(d.control_code);
        addedControl = true;
      }
    }
    if (addedControl) {
      const ctrlSel = $("ledger-filter-control");
      if (ctrlSel) {
        const prev = ctrlSel.value;
        const sorted = [...state.ledger.knownControls].sort((a, b) => a.localeCompare(b));
        ctrlSel.innerHTML =
          '<option value="">Control: All</option>' +
          sorted.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
        if (sorted.includes(prev)) ctrlSel.value = prev;
      }
    }

    if (!items.length) {
      const hasFilter = Boolean(qs);
      tbody.innerHTML = hasFilter
        ? '<tr><td colspan="8" class="table-empty">No audit decisions match the active filters.</td></tr>'
        : '<tr><td colspan="8" class="table-empty">No human-approved audit decisions recorded yet.</td></tr>';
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
            <td class="mono">
              <div>${escapeHtml(d.id || "")}</div>
              ${d.created_at ? `<div class="trace-item-time">${escapeHtml(formatDateTime(d.created_at))}</div>` : ""}
            </td>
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
      const traceTs = tr.created_at ? formatDateTime(tr.created_at, { withSeconds: true }) : "";
      return `
        <button type="button" class="trace-item${active ? " is-active" : ""}" data-trace-id="${escapeHtml(tr.trace_id)}">
          <div class="trace-item-top">
            <span class="mono muted-sm">${escapeHtml(tr.trace_id)}</span>
            <span class="pill ${posturePillClass(tr.status)}">${escapeHtml(tr.status || "ok")}</span>
          </div>
          <div class="trace-item-name">${escapeHtml(tr.query || tr.thread_id || "Trace")}</div>
          <div class="trace-item-meta">
            <span>${escapeHtml(formatMs(tr.latency_ms))} · ${escapeHtml(formatNum(tr.total_tokens))} tok</span>
            <span class="trace-item-time mono">${escapeHtml(traceTs || formatCost(tr.estimated_cost_usd))}</span>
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
            ${trace.created_at ? `<span>· ${escapeHtml(formatDateTime(trace.created_at, { withSeconds: true }))}</span>` : ""}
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
  // Workspace view mode switcher (Auditor vs Engineering)
  document.querySelectorAll(".view-mode-btn[data-view-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setViewMode(btn.dataset.viewMode);
      showToast(
        state.viewMode === "auditor"
          ? "Switched to Auditor Mode (clean compliance cockpit)."
          : "Switched to Engineering Mode (full DAG, RAG, Eval & MCP tools).",
        "info"
      );
    });
  });

  // Sidebar navigation
  document.querySelectorAll(".nav-item[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Tab 0: Evidence Screening & Organization Context (ISO Clause 4-5)
  const btnScreenPending = $("btn-screen-pending");
  if (btnScreenPending) {
    btnScreenPending.addEventListener("click", () =>
      runScreeningBatch({ force: false, triggerBtn: btnScreenPending })
    );
  }
  const btnRescreenAll = $("btn-rescreen-all");
  if (btnRescreenAll) {
    btnRescreenAll.addEventListener("click", () =>
      runScreeningBatch({ force: true, triggerBtn: btnRescreenAll })
    );
  }

  const kpiGrid = $("screening-kpi-grid");
  if (kpiGrid) {
    kpiGrid.addEventListener("click", (e) => {
      const card = e.target.closest(".scr-kpi-card");
      if (!card) return;
      if (card.dataset.kpiFilterReset === "true") {
        if ($("scr-filter-light")) $("scr-filter-light").value = "";
        if ($("scr-filter-auditor")) $("scr-filter-auditor").value = "";
        applyScreeningFiltersFromInputs();
        return;
      }
      if (card.dataset.kpiFilterLight) {
        const target = card.dataset.kpiFilterLight;
        const next = state.screening.filters.traffic_light === target ? "" : target;
        if ($("scr-filter-light")) $("scr-filter-light").value = next;
        if ($("scr-filter-auditor")) $("scr-filter-auditor").value = "";
        applyScreeningFiltersFromInputs();
        return;
      }
      if (card.dataset.kpiFilterAuditor) {
        const target = card.dataset.kpiFilterAuditor;
        const next = state.screening.filters.auditor_status === target ? "" : target;
        if ($("scr-filter-auditor")) $("scr-filter-auditor").value = next;
        if ($("scr-filter-light")) $("scr-filter-light").value = "";
        applyScreeningFiltersFromInputs();
      }
    });
  }

  const orgSelect = $("org-profile-select");
  if (orgSelect) {
    orgSelect.addEventListener("change", (e) => {
      const val = e.target.value;
      if (val === "__new__") {
        fillOrgProfileForm(null);
        const nameInput = $("org-profile-name");
        if (nameInput) nameInput.focus();
      } else {
        const found = state.screening.orgProfiles.find((p) => p.org_name === val);
        state.screening.selectedOrgName = val;
        fillOrgProfileForm(found || null);
      }
    });
  }

  const orgForm = $("org-profile-form");
  if (orgForm) {
    orgForm.addEventListener("submit", handleOrgProfileSubmit);
  }

  ["scr-filter-light", "scr-filter-org", "scr-filter-control", "scr-filter-auditor"].forEach((id) => {
    const el = $(id);
    if (el) {
      el.addEventListener("change", () => applyScreeningFiltersFromInputs());
    }
  });

  const scrSearch = $("scr-filter-search");
  if (scrSearch) {
    scrSearch.addEventListener("input", () => {
      applyScreeningFiltersFromInputs({ immediate: false });
      if (state.screening.searchDebounce !== null) {
        window.clearTimeout(state.screening.searchDebounce);
      }
      state.screening.searchDebounce = window.setTimeout(() => {
        state.screening.searchDebounce = null;
        loadScreening({ silent: false });
      }, 250);
    });
  }

  const btnScrReset = $("btn-scr-reset-filters");
  if (btnScrReset) {
    btnScrReset.addEventListener("click", resetScreeningFilters);
  }

  const screeningListEl = $("screening-list");
  if (screeningListEl) {
    screeningListEl.addEventListener("click", (e) => {
      const viewBtn = e.target.closest("[data-scr-view-raw]");
      if (viewBtn) {
        openRawDocumentViewer(viewBtn.dataset.scrViewRaw);
        return;
      }
      const deepBtn = e.target.closest("[data-scr-deep-verify]");
      if (deepBtn) {
        deepVerifyFromScreening(deepBtn.dataset.scrDeepVerify);
        return;
      }
      const rescreenBtn = e.target.closest("[data-scr-rescreen]");
      if (rescreenBtn) {
        runScreeningBatch({ docId: rescreenBtn.dataset.scrRescreen, force: true, triggerBtn: rescreenBtn });
        return;
      }
      const toggleBtn = e.target.closest("[data-scr-toggle-signoff]");
      if (toggleBtn) {
        const docId = toggleBtn.dataset.scrToggleSignoff;
        if (!docId) return;
        if (state.screening.openDrawers.has(docId)) {
          state.screening.openDrawers.delete(docId);
        } else {
          state.screening.openDrawers.add(docId);
        }
        renderScreeningList();
        return;
      }
      const decBtn = e.target.closest("[data-scr-decision]");
      if (decBtn) {
        const docId = decBtn.dataset.docId;
        const approved = decBtn.dataset.scrDecision === "approve";
        const formEl = decBtn.closest(".scr-signoff-form");
        submitScreeningDecision(docId, approved, formEl, decBtn);
      }
    });

    screeningListEl.addEventListener("change", (e) => {
      const postureSel = e.target.closest('select[data-scr-field="posture"]');
      if (!postureSel) return;
      const formEl = postureSel.closest(".scr-signoff-form");
      if (!formEl) return;
      const actionSel = formEl.querySelector('select[data-scr-field="action"]');
      if (actionSel && postureSel.value) {
        actionSel.value = defaultActionForPosture(postureSel.value);
      }
    });
  }

  // RBAC role switcher
  document.querySelectorAll(".role-btn[data-role]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setRole(btn.dataset.role);
      showToast(`Active RBAC role set to ${state.role}`, "info");
    });
  });

  $("btn-refresh-health").addEventListener("click", () => {
    refreshHealth();
    loadGpuStatus();
  });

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
  $("btn-refresh-docs").addEventListener("click", () => loadDocuments());
  const btnReindex = $("btn-rag-reindex");
  if (btnReindex) btnReindex.addEventListener("click", reindexVaultEmbeddings);

  $("vault-doc-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".doc-item[data-doc-id]");
    if (!btn) return;
    loadDocumentChunks(btn.dataset.docId);
  });

  const metaBar = $("vault-doc-meta-bar");
  if (metaBar) {
    metaBar.addEventListener("click", (e) => {
      const viewBtn = e.target.closest("[data-view-raw-doc]");
      if (viewBtn) {
        openRawDocumentViewer(viewBtn.dataset.viewRawDoc);
        return;
      }
      const deleteBtn = e.target.closest("[data-delete-doc]");
      if (deleteBtn) {
        deleteVaultDocument(deleteBtn.dataset.deleteDoc, deleteBtn);
        return;
      }
      const retryBtn = e.target.closest("[data-retry-vision-doc]");
      if (retryBtn) {
        retryDocumentVision(retryBtn.dataset.retryVisionDoc, retryBtn);
      }
    });
    metaBar.addEventListener("submit", (e) => {
      const form = e.target.closest("#vault-meta-form");
      if (!form) return;
      e.preventDefault();
      saveDocumentMetadata(form.dataset.docId);
    });
  }

  const rawModal = $("raw-viewer-modal");
  const closeRawBtn = $("btn-close-raw-viewer");
  if (closeRawBtn) closeRawBtn.addEventListener("click", closeRawDocumentViewer);
  if (rawModal) {
    rawModal.addEventListener("click", (e) => {
      if (e.target === rawModal) closeRawDocumentViewer();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && rawModal && !rawModal.hidden) {
      closeRawDocumentViewer();
    }
  });

  document.querySelectorAll(".seg-tab[data-upload-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setUploadMode(btn.dataset.uploadMode));
  });

  const fileInput = $("upload-file");
  const dropzone = $("upload-dropzone");
  fileInput.addEventListener("change", () => {
    setSelectedUploadFiles(fileInput.files);
  });

  const selectedFilesEl = $("upload-selected-files");
  if (selectedFilesEl) {
    selectedFilesEl.addEventListener("click", (e) => {
      const rmBtn = e.target.closest("[data-remove-file-idx]");
      if (!rmBtn) return;
      const idx = Number(rmBtn.dataset.removeFileIdx);
      if (!Number.isInteger(idx) || idx < 0 || idx >= state.rag.selectedFiles.length) return;
      state.rag.selectedFiles.splice(idx, 1);
      if (!state.rag.selectedFiles.length) {
        fileInput.value = "";
      }
      renderSelectedFiles();
    });
  }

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
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) {
      setSelectedUploadFiles(files);
    }
  });

  const controlChipsEl = $("upload-control-chips");
  if (controlChipsEl) {
    controlChipsEl.addEventListener("click", (e) => {
      const chip = e.target.closest(".tag-chip[data-tag-chip]");
      if (!chip) return;
      toggleUploadControlTag(chip.dataset.tagChip);
    });
  }

  const controlTagsInput = $("upload-control-tags");
  if (controlTagsInput) {
    controlTagsInput.addEventListener("input", syncUploadControlChips);
  }

  const tagModeSel = $("upload-tag-mode");
  if (tagModeSel) {
    tagModeSel.addEventListener("change", syncUploadControlChips);
  }

  $("upload-form").addEventListener("submit", handleUploadSubmit);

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

  // Tab 4: Traces & MCP Lab + Filterable Audit Decisions Ledger
  $("btn-refresh-traces").addEventListener("click", loadTraces);
  const btnDec = $("btn-refresh-decisions");
  if (btnDec) btnDec.addEventListener("click", loadAuditDecisions);

  [
    "ledger-filter-control",
    "ledger-filter-posture",
    "ledger-filter-action",
    "ledger-filter-approved",
  ].forEach((id) => {
    const el = $(id);
    if (el) {
      el.addEventListener("change", () => {
        syncLedgerFiltersFromInputs();
        loadAuditDecisions();
      });
    }
  });

  const ledgerSearch = $("ledger-filter-search");
  if (ledgerSearch) {
    ledgerSearch.addEventListener("input", () => {
      syncLedgerFiltersFromInputs();
      if (state.ledger.searchDebounce !== null) {
        window.clearTimeout(state.ledger.searchDebounce);
      }
      state.ledger.searchDebounce = window.setTimeout(() => {
        state.ledger.searchDebounce = null;
        loadAuditDecisions();
      }, 250);
    });
  }

  const btnLedgerReset = $("btn-ledger-reset-filters");
  if (btnLedgerReset) {
    btnLedgerReset.addEventListener("click", resetLedgerFilters);
  }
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

  let savedMode = "auditor";
  try {
    const stored = window.localStorage.getItem(VIEW_MODE_STORAGE_KEY);
    if (stored === "auditor" || stored === "engineering") {
      savedMode = stored;
    }
  } catch {
    savedMode = "auditor";
  }

  setViewMode(savedMode, { persist: false, skipTabGuard: true });
  setRole("auditor");
  updateHeaderThreadPill();
  renderMcpToolArgsForm("search_evidence");
  refreshHealth();
  loadGpuStatus();
  loadControlCatalog();
  refreshThreads({ autoOpenPaused: true });
  loadDocumentFacets();
  switchTab("screening");
}

document.addEventListener("DOMContentLoaded", init);
