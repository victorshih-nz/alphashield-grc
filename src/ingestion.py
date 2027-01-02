"""Multi-format GRC evidence ingestion: 2-path parser, control tagging, and Vision batch worker.

WHY: Real-world GRC audits span structured office documents (.docx/.xlsx/.pptx/.csv/.json),
native text PDFs, AND scanned PDFs or system screenshots (.png/.jpg/.webp). A two-path
architecture keeps Path A (native text/office/CSV/JSON) instant (<100 ms, zero GPU) while
isolating Path B (Vision OCR / hybrid PDFs) behind a debounced micro-batch worker sharing
the single 8 GB VRAM GPU slot via `GPUModelManager`.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import logging
import re
import threading
import time
import uuid
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from pypdf import PdfReader

from src.config import Settings
from src.db import Database
from src.gpu_manager import GPUModelManager
from src.rag import RAGEngine, parse_control_tags, validate_safe_filename

logger = logging.getLogger(__name__)

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
OFFICE_EXTS: frozenset[str] = frozenset({".docx", ".xlsx", ".pptx"})
TEXT_EXTS: frozenset[str] = frozenset({".md", ".txt", ".csv", ".json", ".log"})
ALLOWED_UPLOAD_EXTS: frozenset[str] = IMAGE_EXTS | OFFICE_EXTS | TEXT_EXTS | frozenset({".pdf"})
VALID_TAG_MODES: frozenset[str] = frozenset({"auto_if_blank", "manual", "auto", "merge"})

MAX_SCANNED_PDF_PAGES = 10
CSV_ROWS_PER_SECTION = 25

VISION_EVIDENCE_SYSTEM_PROMPT = (
    "You are a strict GRC & ISO 27001 audit evidence parser. "
    "Transcribe ALL visible text, headers, subtitles, footers, metadata bars, toggles, and "
    "tables from the image into clean, factual Markdown.\n\n"
    "Rules:\n"
    "1. Transcribe ONLY what is visibly present. NEVER guess, invent, or extrapolate.\n"
    "2. Preserve EVERY header, policy/control ID, subtitle, timestamp, account, and compound "
    "metric verbatim (e.g., preserve BOTH values in 'Target / Actual: 15 min / 11 min'). "
    "Do not reassign a table cell date to a footer or metadata field.\n"
    "3. Organize clearly with Markdown headings:\n"
    "   - ## Artifact Type & Header Metadata (titles, policy/control IDs, timestamps, authors, "
    "footer metadata)\n"
    "   - ## Controls, Settings & Key-Value Fields (explicit ON/OFF, ENABLED/DISABLED, exact "
    "Target/Actual pairs)\n"
    "   - ## Tables & Evidence Records (preserve exact Markdown tables)\n"
    "4. If any visible field value is blurred, redacted, smudged, or unreadable, keep the "
    "field label and write [ILLEGIBLE] for its value (e.g., Change Ticket: [ILLEGIBLE]).\n"
    "5. Return raw Markdown only (no outer ```markdown code fence)."
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_EXPLICIT_TAG_RE = re.compile(
    r"\b(A\.\d+\.\d+|NZ-(?:TAX|GST)-\d+|PR\.[A-Z]{2}-\d+|GV\.[A-Z]{2}-\d+|"
    r"NIST[- ]CSF|NIST[- ]AI[- ]RMF|NZISM|NZ[- ]NCSC|ISO[- ]?27001|ISO[- ]?42001)\b",
    re.I,
)
_PAGE_LOCATOR_RE = re.compile(r"^page:(\d+)$")

# Semantic keyword-to-control rules aligned with DB controls and ISO/NZISM/NIST evidence types.
_SEMANTIC_CONTROL_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(
            r"\b(?:privileged\s+access|okta|mfa|fido2|sso|iam|passkey|admin\s+login|"
            r"access\s+review|rbac|recertification|phishing[- ]resistant)\b",
            re.I,
        ),
        ("A.5.15", "A.8.5"),
    ),
    (
        re.compile(
            r"\b(?:backup|backups|restore|recovery\s+drill|snapshot|snapshots|"
            r"postgresql\s+dump|pg_dump|rpo)\b",
            re.I,
        ),
        ("A.8.13",),
    ),
    (
        re.compile(
            r"\b(?:logging|siem|audit\s+log|audit\s+logs|log\s+purge|syslog|monitoring)\b",
            re.I,
        ),
        ("A.8.15",),
    ),
    (
        re.compile(
            r"\b(?:cloud\s+vendor|supplier|third[- ]party|soc\s*2|saas\s+assessment|"
            r"vendor\s+assessment|cloud\s+service)\b",
            re.I,
        ),
        ("A.5.23",),
    ),
    (
        re.compile(
            r"\b(?:bcp|dr(?!\.)|disaster\s+recovery|failover|switchover|rto|"
            r"outage\s+simulation|business\s+continuity)\b",
            re.I,
        ),
        ("A.5.30",),
    ),
    (
        re.compile(
            r"\b(?:ird|inland\s+revenue|tax\s+administration\s+act|s\s*22|"
            r"7[- ]year\s+retention|seven[- ]year\s+retention)\b",
            re.I,
        ),
        ("NZ-TAX-01",),
    ),
    (
        re.compile(
            r"\b(?:gst|taxable\s+supply|invoice\s+reconciliation|sales\s+ledger|bas|"
            r"goods\s+and\s+services\s+tax)\b",
            re.I,
        ),
        ("NZ-GST-02",),
    ),
    (
        re.compile(
            r"\b(?:ai\s+governance|model\s+risk|red[- ]team|nist\s+ai\s+rmf|"
            r"prompt\s+injection)\b",
            re.I,
        ),
        ("NIST-AI-RMF",),
    ),
    (
        re.compile(
            r"\b(?:nz\s+ncsc|ncsc|minimum\s+cyber\s+security|nzism|psr|"
            r"protective\s+security\s+requirements)\b",
            re.I,
        ),
        ("NZ-NCSC",),
    ),
)

VisionFn = Callable[[bytes, str], str]


def classify_control_tags(
    text: str,
    filename: str,
    controls: list[dict[str, Any]],
    *,
    manual_tags: str | list[str] | None = None,
    tag_mode: str = "auto_if_blank",
) -> tuple[list[str], str]:
    """Resolve control tags and `tag_source` using explicit codes + semantic GRC rules.

    Returns `(tags, tag_source)` where `tag_source` is one of:
    `"manual" | "auto" | "manual+auto" | "none"`.
    """
    mode = (tag_mode or "auto_if_blank").strip().lower()
    if mode not in VALID_TAG_MODES:
        raise ValueError(
            f"Unsupported tag_mode {tag_mode!r}. Allowed: {sorted(VALID_TAG_MODES)}"
        )

    manual = parse_control_tags(manual_tags)
    if mode == "manual":
        return manual, ("manual" if manual else "none")
    if mode == "auto_if_blank" and manual:
        return manual, "manual"

    # Auto-detect from filename (including underscore/hyphen split stem) + first 8000 chars.
    stem_tokens = re.sub(r"[_\-]+", " ", Path(filename).stem)
    sample = f"{filename}\n{stem_tokens}\n{text[:8000]}"

    raw_auto: list[str] = []
    # 1. Explicit standard/clause regex matches (using parse_control_tags + full 8k scan).
    raw_auto.extend(parse_control_tags(None, fallback_text=sample))
    raw_auto.extend(m.group(1) for m in _EXPLICIT_TAG_RE.finditer(sample))

    # 2. Match any control codes present in the DB controls table.
    for ctrl in controls:
        code = str(ctrl.get("control_code") or "").strip().upper()
        if code and re.search(rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])", sample, re.I):
            raw_auto.append(code)

    # 3. Semantic keyword-to-control mapping rules.
    for pattern, mapped_tags in _SEMANTIC_CONTROL_RULES:
        if pattern.search(sample):
            raw_auto.extend(mapped_tags)

    auto = parse_control_tags(raw_auto)

    if mode == "auto":
        return auto, ("auto" if auto else "none")

    if mode == "auto_if_blank":
        # Manual was empty (handled above when non-empty).
        return auto, ("auto" if auto else "none")

    # mode == "merge": deduplicated manual + auto.
    manual_set = set(manual)
    auto_added = [t for t in auto if t not in manual_set]
    merged = (manual + auto_added)[:12]
    if manual and auto_added:
        return merged, "manual+auto"
    if manual:
        return merged, "manual"
    if auto_added:
        return merged, "auto"
    return [], "none"


# ---------------------------------------------------------------------------
# Path A (Native Text / Structured / Office) & PDF Inspection Extractors
# ---------------------------------------------------------------------------


def _split_markdown_sections(decoded: str) -> list[tuple[str, str]]:
    """Split Markdown or plain text by `#` headings into `(locator, text)` sections."""
    stripped = decoded.strip()
    if not stripped:
        return [("section:body", "")]

    sections: list[tuple[str, str]] = []
    current_heading = "body"
    buf: list[str] = []
    for line in stripped.splitlines():
        if line.lstrip().startswith("#"):
            if buf:
                sections.append((f"section:{current_heading}", "\n".join(buf).strip()))
                buf = []
            current_heading = line.lstrip("#").strip() or "untitled"
            buf.append(line)
        else:
            buf.append(line)
    if buf:
        sections.append((f"section:{current_heading}", "\n".join(buf).strip()))
    cleaned = [s for s in sections if s[1]]
    return cleaned or [("section:body", stripped)]


def _extract_json_sections(filename: str, content_bytes: bytes) -> list[tuple[str, str]]:
    """Validate and pretty-format JSON into top-level key sections or fenced Markdown."""
    decoded = content_bytes.decode("utf-8-sig", errors="replace").strip()
    try:
        parsed = json.loads(decoded)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file '{filename}': {exc}") from exc

    if isinstance(parsed, dict) and 2 <= len(parsed) <= 25:
        sections: list[tuple[str, str]] = []
        for key, value in parsed.items():
            pretty = json.dumps(value, indent=2, ensure_ascii=False)
            sections.append((f"section:{key}", f"## {key}\n```json\n{pretty}\n```"))
        return sections

    pretty_all = json.dumps(parsed, indent=2, ensure_ascii=False)
    return [("section:json", f"```json\n{pretty_all}\n```")]


def _escape_md_cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").splitlines()).strip()


def _extract_csv_sections(
    filename: str,
    content_bytes: bytes,
    *,
    rows_per_section: int = CSV_ROWS_PER_SECTION,
) -> list[tuple[str, str]]:
    """Parse CSV into atomic Markdown table sections (~25 rows each) with repeated headers."""
    decoded = content_bytes.decode("utf-8-sig", errors="replace")
    rows = [r for r in csv.reader(io.StringIO(decoded)) if any(cell.strip() for cell in r)]
    if not rows:
        raise ValueError(f"CSV file '{filename}' contains no rows.")

    header_raw = rows[0]
    data_rows = rows[1:]
    col_count = max(len(header_raw), *(len(r) for r in data_rows)) if data_rows else len(header_raw)
    headers = [
        _escape_md_cell(header_raw[i]) if i < len(header_raw) and header_raw[i].strip()
        else f"col_{i + 1}"
        for i in range(col_count)
    ]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in range(col_count)) + " |"

    if not data_rows:
        return [("section:rows-0", f"{header_line}\n{sep_line}")]

    sections: list[tuple[str, str]] = []
    step = max(1, rows_per_section)
    for start_idx in range(0, len(data_rows), step):
        group = data_rows[start_idx : start_idx + step]
        start_num = start_idx + 1
        end_num = start_idx + len(group)
        lines = [header_line, sep_line]
        for row in group:
            cells = [
                _escape_md_cell(row[i]) if i < len(row) else ""
                for i in range(col_count)
            ]
            lines.append("| " + " | ".join(cells) + " |")
        sections.append((f"section:rows-{start_num}-{end_num}", "\n".join(lines)))
    return sections


def _extract_office_sections(
    filename: str, ext: str, content_bytes: bytes
) -> list[tuple[str, str]]:
    """Convert .docx/.xlsx/.pptx streams to heading-split Markdown via MarkItDown."""
    if not zipfile.is_zipfile(io.BytesIO(content_bytes)):
        raise ValueError(
            f"Corrupt or invalid Office archive '{filename}' ({ext}): not a valid OOXML package."
        )
    try:
        from markitdown import MarkItDown

        converter = MarkItDown()
        result = converter.convert_stream(io.BytesIO(content_bytes), file_extension=ext)
        md_text = str(getattr(result, "text_content", "") or "").strip()
    except Exception as exc:
        raise ValueError(f"Failed to extract Office document '{filename}' ({ext}): {exc}") from exc

    if not md_text:
        raise ValueError(f"Office document '{filename}' ({ext}) contained no extractable text.")
    return _split_markdown_sections(md_text)


def extract_native_sections(
    filename: str, ext: str, content_bytes: bytes
) -> list[tuple[str, str]]:
    """Extract Path A sections for text, JSON, CSV, and Office formats."""
    low_ext = ext.lower()
    if low_ext == ".json":
        return _extract_json_sections(filename, content_bytes)
    if low_ext == ".csv":
        return _extract_csv_sections(filename, content_bytes)
    if low_ext in OFFICE_EXTS:
        return _extract_office_sections(filename, low_ext, content_bytes)
    decoded = content_bytes.decode("utf-8-sig", errors="replace")
    return _split_markdown_sections(decoded)


def inspect_pdf_pages(
    filename: str,
    content_bytes: bytes,
    *,
    min_chars_per_page: int = 80,
) -> tuple[list[tuple[str, str]], list[int]]:
    """Inspect every PDF page: return `(native_sections, scanned_0based_page_indices)`."""
    try:
        reader = PdfReader(io.BytesIO(content_bytes))
        total_pages = len(reader.pages)
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF '{filename}': {exc}") from exc

    if total_pages == 0:
        raise ValueError(f"PDF '{filename}' contains no pages.")

    native_sections: list[tuple[str, str]] = []
    scanned_indices: list[int] = []
    threshold = max(0, int(min_chars_per_page))
    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if len(text) >= threshold and (text or threshold == 0):
            native_sections.append((f"page:{idx + 1}", text or "(empty PDF page)"))
        else:
            scanned_indices.append(idx)
    return native_sections, scanned_indices


def render_pdf_pages_to_png(
    pdf_bytes: bytes,
    page_indices: list[int],
    *,
    scale: float = 2.0,
    max_pages: int = MAX_SCANNED_PDF_PAGES,
) -> list[tuple[str, bytes]]:
    """Render selected 0-indexed PDF pages to crisp PNG bytes via `pypdfium2`."""
    import pypdfium2

    selected = page_indices[: max(1, max_pages)]
    rendered: list[tuple[str, bytes]] = []
    pdf = pypdfium2.PdfDocument(pdf_bytes)
    try:
        total = len(pdf)
        for idx in selected:
            if idx < 0 or idx >= total:
                continue
            page = pdf[idx]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil()
            buf = io.BytesIO()
            try:
                pil_img.save(buf, format="PNG")
                rendered.append((f"page:{idx + 1}", buf.getvalue()))
            finally:
                pil_img.close()
                bitmap.close()
                page.close()
    finally:
        pdf.close()
    return rendered


def _page_sort_key(section: tuple[str, str]) -> tuple[int, str]:
    match = _PAGE_LOCATOR_RE.match(section[0])
    if match:
        return (int(match.group(1)), section[0])
    return (10**9, section[0])


# ---------------------------------------------------------------------------
# Path B Micro-Batch Vision Worker & Unified Ingestion Service
# ---------------------------------------------------------------------------


@dataclass
class _VisionJob:
    doc_id: str
    title: str
    filename: str
    source_ext: str
    storage_path: str
    sha256: str
    doc_type: str
    organization: str
    manual_tags: list[str] | None
    tag_mode: str
    chunk_size: int
    chunk_overlap: int
    chunk_strategy: str | None
    native_sections: list[tuple[str, str]] = field(default_factory=list)
    scanned_page_indices: list[int] = field(default_factory=list)


class IngestionService:
    """2-path multi-format evidence ingestion with debounced micro-batch Vision worker."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        rag: RAGEngine,
        gpu_manager: GPUModelManager,
        *,
        vision_fn: VisionFn | None = None,
        start_worker: bool = True,
        on_document_indexed: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.rag = rag
        self.gpu_manager = gpu_manager
        self._vision_fn = vision_fn
        self.on_document_indexed = on_document_indexed

        self._cond = threading.Condition()
        self._queue: deque[_VisionJob] = deque()
        self._in_flight: int = 0
        self._stopped: bool = False
        self._job_meta: dict[str, dict[str, Any]] = {}
        self._worker_thread: threading.Thread | None = None

        if start_worker:
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="evidence-vision-worker",
                daemon=True,
            )
            self._worker_thread.start()

    @property
    def queue_depth(self) -> int:
        with self._cond:
            return len(self._queue)

    def _notify_document_indexed(self, doc: dict[str, Any]) -> None:
        callback = self.on_document_indexed
        if callback is None:
            return
        try:
            callback(doc)
        except Exception as exc:
            logger.warning(
                "on_document_indexed hook failed for %s: %s",
                doc.get("id", "unknown"),
                exc,
            )

    def _resolve_organization(self, doc_id: str, title: str, organization: str) -> str:
        resolved = organization.strip()
        if resolved:
            return resolved
        if doc_id.startswith("FIN-"):
            return "Aotearoa FinPay"
        if any(k in title.lower() for k in ("nist", "ncsc", "psr", "nzism")):
            return "Public Standard"
        return ""

    def _save_upload_file(self, doc_id: str, ext: str, content_bytes: bytes) -> str:
        uploads_dir = Path(self.settings.uploads_dir)
        uploads_dir.mkdir(parents=True, exist_ok=True)
        target = uploads_dir / f"{doc_id}{ext}"
        target.write_bytes(content_bytes)
        return str(target)

    def ingest_upload(
        self,
        *,
        filename: str,
        content_bytes: bytes,
        title: str = "",
        doc_type: str = "evidence",
        organization: str = "",
        control_tags: str | list[str] | None = None,
        tag_mode: str = "auto_if_blank",
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        chunk_strategy: str | None = None,
        doc_id: str | None = None,
        skip_if_duplicate: bool = True,
    ) -> dict[str, Any]:
        """Ingest any supported file via fast Path A or queued micro-batch Vision Path B."""
        safe_name = validate_safe_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTS:
            raise ValueError(
                f"Unsupported file extension {ext!r}. Allowed: {sorted(ALLOWED_UPLOAD_EXTS)}"
            )

        mode = (tag_mode or "auto_if_blank").strip().lower()
        if mode not in VALID_TAG_MODES:
            raise ValueError(
                f"Unsupported tag_mode {tag_mode!r}. Allowed: {sorted(VALID_TAG_MODES)}"
            )
        if not content_bytes:
            raise ValueError(f"Uploaded file '{safe_name}' is empty.")

        resolved_title = (
            title.strip()
            or Path(safe_name).stem.replace("-", " ").replace("_", " ").title()
            or "Uploaded"
        )
        sha256 = hashlib.sha256(content_bytes).hexdigest()

        if skip_if_duplicate:
            existing = self.db.get_document_by_sha256(sha256)
            if existing is not None and (doc_id is None or existing["id"] != doc_id):
                return {
                    **existing,
                    "duplicate": True,
                    "skipped": True,
                    "queued": False,
                    "chunks_created": 0,
                    "embedding_model": self.rag.active_embedding_model,
                    "embedding_dim": self.rag.embedding_dim,
                    "chunk_strategy": chunk_strategy or self.rag.default_chunk_strategy,
                }

        resolved_doc_id = doc_id or f"DOC-{uuid.uuid4().hex[:8].upper()}"
        resolved_org = self._resolve_organization(resolved_doc_id, resolved_title, organization)
        manual_normalized = parse_control_tags(control_tags)
        controls = self.db.list_controls()

        # Route 1: Standalone image -> Path B (`vlm_ocr`)
        if ext in IMAGE_EXTS:
            return self._queue_vision_document(
                doc_id=resolved_doc_id,
                title=resolved_title,
                filename=safe_name,
                ext=ext,
                content_bytes=content_bytes,
                sha256=sha256,
                doc_type=doc_type,
                organization=resolved_org,
                manual_tags=manual_normalized,
                tag_mode=mode,
                controls=controls,
                extraction_method="vlm_ocr",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunk_strategy=chunk_strategy,
                native_sections=[],
                scanned_page_indices=[],
            )

        # Route 2: PDF -> inspect per-page text density (Path A native vs Path B vlm/hybrid)
        if ext == ".pdf":
            native_sections, scanned_indices = inspect_pdf_pages(
                safe_name,
                content_bytes,
                min_chars_per_page=self.settings.pdf_vlm_min_chars_per_page,
            )
            if not scanned_indices:
                storage_path = self._save_upload_file(resolved_doc_id, ext, content_bytes)
                full_text = "\n\n".join(text for _, text in native_sections)
                resolved_tags, tag_src = classify_control_tags(
                    full_text,
                    safe_name,
                    controls,
                    manual_tags=manual_normalized,
                    tag_mode=mode,
                )
                doc = self.rag.ingest_sections(
                    doc_id=resolved_doc_id,
                    title=resolved_title,
                    filename=safe_name,
                    sections=native_sections,
                    sha256=sha256,
                    doc_type=doc_type,
                    organization=resolved_org,
                    control_tags=resolved_tags,
                    tag_source=tag_src,
                    extraction_method="native_text",
                    ingest_status="indexed",
                    source_ext=ext,
                    storage_path=storage_path,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    chunk_strategy=chunk_strategy,
                )
                self._notify_document_indexed(doc)
                return {
                    **doc,
                    "duplicate": False,
                    "queued": False,
                    "chunks_created": doc["chunk_count"],
                }

            method = "hybrid_pdf" if native_sections else "vlm_ocr"
            return self._queue_vision_document(
                doc_id=resolved_doc_id,
                title=resolved_title,
                filename=safe_name,
                ext=ext,
                content_bytes=content_bytes,
                sha256=sha256,
                doc_type=doc_type,
                organization=resolved_org,
                manual_tags=manual_normalized,
                tag_mode=mode,
                controls=controls,
                extraction_method=method,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunk_strategy=chunk_strategy,
                native_sections=native_sections,
                scanned_page_indices=scanned_indices,
            )

        # Route 3: Text, CSV, JSON, Office (.docx/.xlsx/.pptx) -> fast Path A (`native_text`)
        sections = extract_native_sections(safe_name, ext, content_bytes)
        storage_path = self._save_upload_file(resolved_doc_id, ext, content_bytes)
        full_text = "\n\n".join(text for _, text in sections)
        resolved_tags, tag_src = classify_control_tags(
            full_text,
            safe_name,
            controls,
            manual_tags=manual_normalized,
            tag_mode=mode,
        )
        doc = self.rag.ingest_sections(
            doc_id=resolved_doc_id,
            title=resolved_title,
            filename=safe_name,
            sections=sections,
            sha256=sha256,
            doc_type=doc_type,
            organization=resolved_org,
            control_tags=resolved_tags,
            tag_source=tag_src,
            extraction_method="native_text",
            ingest_status="indexed",
            source_ext=ext,
            storage_path=storage_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_strategy=chunk_strategy,
        )
        self._notify_document_indexed(doc)
        return {
            **doc,
            "duplicate": False,
            "queued": False,
            "chunks_created": doc["chunk_count"],
        }

    def _queue_vision_document(
        self,
        *,
        doc_id: str,
        title: str,
        filename: str,
        ext: str,
        content_bytes: bytes,
        sha256: str,
        doc_type: str,
        organization: str,
        manual_tags: list[str],
        tag_mode: str,
        controls: list[dict[str, Any]],
        extraction_method: str,
        chunk_size: int,
        chunk_overlap: int,
        chunk_strategy: str | None,
        native_sections: list[tuple[str, str]],
        scanned_page_indices: list[int],
    ) -> dict[str, Any]:
        storage_path = self._save_upload_file(doc_id, ext, content_bytes)
        preview_text = "\n\n".join(t for _, t in native_sections)
        init_tags, init_tag_src = classify_control_tags(
            preview_text,
            filename,
            controls,
            manual_tags=manual_tags,
            tag_mode=tag_mode,
        )
        doc_record = {
            "id": doc_id,
            "title": title,
            "filename": filename,
            "doc_type": doc_type,
            "organization": organization,
            "control_tags": init_tags,
            "tag_source": init_tag_src,
            "extraction_method": extraction_method,
            "ingest_status": "queued",
            "ingest_error": "",
            "source_ext": ext,
            "storage_path": storage_path,
            "sha256": sha256,
            "char_count": 0,
            "chunk_count": 0,
        }
        self.db.upsert_document(doc_record)
        self._job_meta[doc_id] = {
            "manual_tags": list(manual_tags),
            "tag_mode": tag_mode,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunk_strategy": chunk_strategy,
        }

        job = _VisionJob(
            doc_id=doc_id,
            title=title,
            filename=filename,
            source_ext=ext,
            storage_path=storage_path,
            sha256=sha256,
            doc_type=doc_type,
            organization=organization,
            manual_tags=list(manual_tags) if manual_tags else None,
            tag_mode=tag_mode,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_strategy=chunk_strategy,
            native_sections=list(native_sections),
            scanned_page_indices=list(scanned_page_indices),
        )
        self._enqueue_job(job)
        stored = self.db.get_document(doc_id) or doc_record
        return {
            **stored,
            "duplicate": False,
            "queued": True,
            "chunks_created": 0,
            "embedding_model": self.rag.active_embedding_model,
            "embedding_dim": self.rag.embedding_dim,
            "chunk_strategy": chunk_strategy or self.rag.default_chunk_strategy,
        }

    def retry_vision(self, doc_id: str) -> dict[str, Any]:
        """Re-enqueue a document whose Vision parsing failed (`pending_vlm`) from disk."""
        doc = self.db.get_document(doc_id)
        if doc is None:
            raise KeyError(f"Document '{doc_id}' not found.")

        storage_path = str(doc.get("storage_path") or "").strip()
        if not storage_path:
            raise ValueError(f"Document '{doc_id}' has no stored raw file for Vision retry.")
        disk_path = Path(storage_path)
        if not disk_path.is_file():
            raise FileNotFoundError(
                f"Stored evidence file for document '{doc_id}' not found at '{storage_path}'."
            )

        ext = (str(doc.get("source_ext") or "") or Path(doc["filename"]).suffix).lower()
        if ext not in IMAGE_EXTS and ext != ".pdf":
            raise ValueError(f"Document '{doc_id}' ({ext}) is not a Vision-parsed format.")

        updated = self.db.update_document_ingestion(
            doc_id,
            ingest_status="queued",
            ingest_error="",
        )
        meta = self._job_meta.get(doc_id, {})
        manual_tags = meta.get("manual_tags")
        if manual_tags is None and doc.get("tag_source") == "manual":
            manual_tags = list(doc.get("control_tags") or [])
        tag_mode = str(meta.get("tag_mode") or "auto_if_blank")

        job = _VisionJob(
            doc_id=doc_id,
            title=str(doc["title"]),
            filename=str(doc["filename"]),
            source_ext=ext,
            storage_path=storage_path,
            sha256=str(doc["sha256"]),
            doc_type=str(doc["doc_type"]),
            organization=str(doc.get("organization") or ""),
            manual_tags=list(manual_tags) if manual_tags else None,
            tag_mode=tag_mode,
            chunk_size=int(meta.get("chunk_size") or 450),
            chunk_overlap=int(meta.get("chunk_overlap") or 80),
            chunk_strategy=meta.get("chunk_strategy"),
        )
        self._enqueue_job(job)
        return {
            "document": updated or doc,
            "queued": True,
            "gpu": self.gpu_manager.status(),
        }

    def _enqueue_job(self, job: _VisionJob) -> None:
        with self._cond:
            if self._stopped:
                raise RuntimeError("IngestionService worker has been shut down.")
            self._queue.append(job)
            self.gpu_manager.set_queued_count(len(self._queue))
            self._cond.notify_all()

    def _worker_loop(self) -> None:
        """Debounced micro-batch Vision loop acquiring the GPU slot ONCE per batch."""
        while True:
            batch: list[_VisionJob] = []
            with self._cond:
                while not self._queue and not self._stopped:
                    self._cond.wait(timeout=0.25)
                if self._stopped:
                    return

                # Debounce window collects rapid multi-file drops into a single Vision batch.
                debounce = max(0.0, float(self.settings.ingest_batch_debounce_sec))
                if debounce > 0.0:
                    deadline = time.monotonic() + debounce
                    while not self._stopped:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            break
                        self._cond.wait(timeout=remaining)
                if self._stopped:
                    return

                while self._queue:
                    batch.append(self._queue.popleft())
                self._in_flight = len(batch)
                self.gpu_manager.set_queued_count(len(self._queue))

            if not batch:
                continue

            try:
                self._process_vision_batch(batch)
            finally:
                with self._cond:
                    self._in_flight = 0
                    self._cond.notify_all()

    def _process_vision_batch(self, batch: list[_VisionJob]) -> None:
        total = len(batch)
        with self.gpu_manager.acquire_vision(batch_total=total):
            for idx, job in enumerate(batch):
                self.gpu_manager.update_vision_progress(
                    idx,
                    total,
                    active_doc_id=job.doc_id,
                    active_doc_title=job.title,
                )
                self._process_single_vision_job(job)
                self.gpu_manager.update_vision_progress(
                    idx + 1,
                    total,
                    active_doc_id=job.doc_id,
                    active_doc_title=job.title,
                )

    def _process_single_vision_job(self, job: _VisionJob) -> None:
        self.db.update_document_ingestion(
            job.doc_id,
            ingest_status="parsing_vlm",
            ingest_error="",
        )
        try:
            raw_bytes = Path(job.storage_path).read_bytes()
            if job.source_ext in IMAGE_EXTS:
                extracted_md = self._run_vision(raw_bytes, job.filename, "image:1")
                sections: list[tuple[str, str]] = [("image:1", extracted_md)]
                extraction_method = "vlm_ocr"
            else:
                native_sections = list(job.native_sections)
                scanned_indices = list(job.scanned_page_indices)
                if not scanned_indices:
                    native_sections, scanned_indices = inspect_pdf_pages(
                        job.filename,
                        raw_bytes,
                        min_chars_per_page=self.settings.pdf_vlm_min_chars_per_page,
                    )

                rendered_pages = render_pdf_pages_to_png(
                    raw_bytes,
                    scanned_indices,
                    scale=2.0,
                    max_pages=MAX_SCANNED_PDF_PAGES,
                )
                vision_sections: list[tuple[str, str]] = []
                for locator, png_bytes in rendered_pages:
                    page_md = self._run_vision(png_bytes, job.filename, locator)
                    vision_sections.append((locator, page_md))

                sections = sorted(native_sections + vision_sections, key=_page_sort_key)
                if not sections:
                    raise ValueError(f"Vision extraction produced no sections for '{job.filename}'")
                extraction_method = "hybrid_pdf" if native_sections else "vlm_ocr"

            full_text = "\n\n".join(text for _, text in sections)
            controls = self.db.list_controls()
            resolved_tags, tag_src = classify_control_tags(
                full_text,
                job.filename,
                controls,
                manual_tags=job.manual_tags,
                tag_mode=job.tag_mode,
            )
            doc = self.rag.ingest_sections(
                doc_id=job.doc_id,
                title=job.title,
                filename=job.filename,
                sections=sections,
                sha256=job.sha256,
                doc_type=job.doc_type,
                organization=job.organization,
                control_tags=resolved_tags,
                tag_source=tag_src,
                extraction_method=extraction_method,
                ingest_status="indexed",
                source_ext=job.source_ext,
                storage_path=job.storage_path,
                ingest_error="",
                chunk_size=job.chunk_size,
                chunk_overlap=job.chunk_overlap,
                chunk_strategy=job.chunk_strategy,
            )
            self._notify_document_indexed(doc)
        except Exception as exc:
            logger.warning("Vision ingestion failed for %s (%s): %s", job.doc_id, job.filename, exc)
            self.db.update_document_ingestion(
                job.doc_id,
                ingest_status="pending_vlm",
                ingest_error=f"{type(exc).__name__}: {exc}"[:400],
            )

    def _run_vision(self, image_bytes: bytes, filename: str, locator: str) -> str:
        """Extract structured GRC Markdown from an image via injectable hook or Ollama Vision."""
        if self._vision_fn is not None:
            raw_text = str(self._vision_fn(image_bytes, locator) or "")
        else:
            b64_png = base64.b64encode(image_bytes).decode("ascii")
            url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
            payload: dict[str, Any] = {
                "model": self.settings.ollama_vision_model,
                "stream": False,
                "think": False,
                "keep_alive": self.settings.ollama_vision_keep_alive,
                "options": {"temperature": 0.0, "num_predict": 1024},
                "messages": [
                    {"role": "system", "content": VISION_EVIDENCE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Extract all verifiable GRC audit evidence from "
                            f"{filename} ({locator})."
                        ),
                        "images": [b64_png],
                    },
                ],
            }
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            raw_text = str(data.get("message", {}).get("content", ""))

        cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
        if not cleaned:
            raise ValueError(f"Vision model returned empty output for {filename} ({locator})")
        return cleaned

    def wait_for_idle(self, timeout: float = 10.0) -> bool:
        """Block until all queued and in-flight Vision jobs finish or `timeout` elapses."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._queue or self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def shutdown(self, timeout: float = 5.0) -> None:
        """Signal the background Vision worker to stop and wait up to `timeout` seconds."""
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
