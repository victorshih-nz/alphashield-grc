"""Comprehensive offline tests for v1.3 multi-format ingestion, control tagging, and GPU."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter

from src.api import create_app
from src.config import Settings
from src.gpu_manager import GPUModelManager


def _make_settings(
    tmp_path: Path,
    *,
    llm_provider: str = "fake",
    debounce_sec: float = 0.05,
    pdf_min_chars: int = 80,
) -> Settings:
    return Settings(
        llm_provider=llm_provider,  # type: ignore[arg-type]
        embedding_provider="hash",
        sqlite_path=str(tmp_path / "v13.db"),
        uploads_dir=str(tmp_path / "uploads"),
        ingest_batch_debounce_sec=debounce_sec,
        pdf_vlm_min_chars_per_page=pdf_min_chars,
    )


def _make_png_bytes(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_text_pdf_bytes(text: str) -> bytes:
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    escaped = text.replace("(", "[").replace(")", "]")
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_blank_pdf_bytes(pages: int = 1) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "AccessMatrix"
    ws.append(["Control", "System", "EvidenceSummary", "Owner"])
    ws.append(
        [
            "A.5.15",
            "OktaSSO",
            "Quarterly hardware passkey recertification completed with zero orphaned admins",
            "IAM Lead",
        ]
    )
    ws.append(
        [
            "NZ-GST-02",
            "FinPayLedger",
            "Q4-2026 GST sales tax ledger balanced cleanly before myIR filing",
            "Tax Controller",
        ]
    )
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_docx_bytes(paragraph_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.'
            'wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            'relationships/officeDocument" '
            'Target="word/document.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body><w:p><w:r><w:t>{paragraph_text}</w:t></w:r></w:p></w:body>"
            "</w:document>",
        )
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Path A Native Multi-Format Ingestion
# ---------------------------------------------------------------------------


def test_path_a_multiformat_csv_json_log_office_and_text_pdf(tmp_path: Path) -> None:
    vision_calls: list[str] = []

    def _unexpected_vision(_raw: bytes, locator: str) -> str:
        vision_calls.append(locator)
        return "SHOULD NOT BE CALLED"

    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, auto_seed=True, vision_fn=_unexpected_vision)

    with TestClient(app) as client:
        # 1a. CSV -> Markdown table chunks, native_text, indexed
        csv_payload = (
            b"account,role,mfa_status\n"
            b"alice@finpay.co.nz,SuperAdmin,FIDO2 Enforced\n"
            b"bob@finpay.co.nz,SecOps,FIDO2 Enforced\n"
        )
        r_csv = client.post(
            "/api/documents/upload",
            data={"title": "Admin MFA Register", "doc_type": "evidence"},
            files={"files": ("admin_mfa.csv", csv_payload, "text/csv")},
        )
        assert r_csv.status_code == 201
        csv_body = r_csv.json()
        assert csv_body["queued_for_vision"] is False
        assert csv_body["uploaded_count"] == 1
        csv_doc = csv_body["document"]
        assert csv_doc["extraction_method"] == "native_text"
        assert csv_doc["ingest_status"] == "indexed"
        csv_chunks = client.get(f"/api/documents/{csv_doc['id']}/chunks").json()["items"]
        assert len(csv_chunks) >= 1
        assert "| account | role | mfa_status |" in csv_chunks[0]["content"]
        assert "| alice@finpay.co.nz | SuperAdmin | FIDO2 Enforced |" in csv_chunks[0]["content"]

        # 1b. JSON & LOG -> indexed cleanly via Path A
        json_payload = json.dumps(
            {
                "siem_retention_days": 365,
                "immutable_worm": True,
                "control_ref": "A.8.15",
            }
        ).encode("utf-8")
        r_json = client.post(
            "/api/documents/upload",
            files={"file": ("siem_policy.json", json_payload, "application/json")},
        )
        assert r_json.status_code == 201
        assert r_json.json()["document"]["extraction_method"] == "native_text"
        assert r_json.json()["document"]["ingest_status"] == "indexed"
        assert r_json.json()["chunks_created"] >= 1

        log_payload = (
            b"2026-10-12T03:00:00Z INFO pg_dump backup restore drill completed checksum=ok\n"
            b"2026-10-12T03:05:11Z INFO snapshot verification passed RPO=12m\n"
        )
        r_log = client.post(
            "/api/documents/upload",
            files={"file": ("restore_drill.log", log_payload, "text/plain")},
        )
        assert r_log.status_code == 201
        assert r_log.json()["document"]["extraction_method"] == "native_text"
        assert r_log.json()["document"]["ingest_status"] == "indexed"

        # 1c. Real DOCX & XLSX -> parsed via MarkItDown and searchable via /api/rag/search
        docx_bytes = _make_docx_bytes(
            "Kiwibank Treasury Governance Charter: Zero-trust hardware enclave audited Q4 2026."
        )
        r_docx = client.post(
            "/api/documents/upload",
            files={
                "files": (
                    "treasury_charter.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert r_docx.status_code == 201
        docx_id = r_docx.json()["document"]["id"]
        assert r_docx.json()["document"]["extraction_method"] == "native_text"
        assert r_docx.json()["document"]["ingest_status"] == "indexed"

        xlsx_bytes = _make_xlsx_bytes()
        r_xlsx = client.post(
            "/api/documents/upload",
            files={
                "files": (
                    "control_matrix.xlsx",
                    xlsx_bytes,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert r_xlsx.status_code == 201
        xlsx_id = r_xlsx.json()["document"]["id"]
        assert r_xlsx.json()["document"]["extraction_method"] == "native_text"
        assert r_xlsx.json()["document"]["ingest_status"] == "indexed"

        s_docx = client.post(
            "/api/rag/search",
            json={"query": "Kiwibank Treasury Governance Charter hardware enclave", "top_k": 5},
        )
        assert s_docx.status_code == 200
        assert any(h["doc_id"] == docx_id for h in s_docx.json()["hits"])

        s_xlsx = client.post(
            "/api/rag/search",
            json={"query": "OktaSSO orphaned admins recertification", "top_k": 5},
        )
        assert s_xlsx.status_code == 200
        assert any(h["doc_id"] == xlsx_id for h in s_xlsx.json()["hits"])

        # 1d. Text-rich PDF -> stays strictly on Path A (native_text), never queued for Vision
        rich_pdf = _make_text_pdf_bytes(
            "Aotearoa FinPay Ltd Q4-2026 Statutory Tax Filing Verification: "
            "All NZ IRD Tax Administration Act s 22 ledger exports remain immutable for 7 years."
        )
        r_pdf = client.post(
            "/api/documents/upload",
            files={"files": ("ird_verification.pdf", rich_pdf, "application/pdf")},
        )
        assert r_pdf.status_code == 201
        pdf_body = r_pdf.json()
        assert pdf_body["queued_for_vision"] is False
        assert pdf_body["queued_count"] == 0
        assert pdf_body["document"]["extraction_method"] == "native_text"
        assert pdf_body["document"]["ingest_status"] == "indexed"
        assert vision_calls == []


# ---------------------------------------------------------------------------
# 2. Evidence Control Tagging (Manual vs Auto vs Merge + Override)
# ---------------------------------------------------------------------------


def test_evidence_control_tagging_modes_and_metadata_override(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(settings=cfg, auto_seed=True)

    with TestClient(app) as client:
        # 2a. Blank control_tags + auto_if_blank on Okta FIDO2 MFA evidence -> A.5.15 / A.8.5 (auto)
        okta_md = (
            b"# Okta Privileged Access Review\n"
            b"All super-administrators enforce phishing-resistant FIDO2 hardware MFA in Okta.\n"
        )
        r_auto = client.post(
            "/api/documents/upload",
            data={"tag_mode": "auto_if_blank", "control_tags": ""},
            files={"file": ("okta_fido2_mfa.md", okta_md, "text/markdown")},
        )
        assert r_auto.status_code == 201
        auto_doc = r_auto.json()["document"]
        assert auto_doc["tag_source"] == "auto"
        assert "A.5.15" in auto_doc["control_tags"]
        assert "A.8.5" in auto_doc["control_tags"]

        # 2b. Explicit control_tags="NZ-TAX-01" + tag_mode="manual" -> ["NZ-TAX-01"], manual
        r_manual = client.post(
            "/api/documents/upload",
            data={"tag_mode": "manual", "control_tags": "NZ-TAX-01"},
            files={
                "file": (
                    "manual_okta_note.md",
                    b"Okta FIDO2 MFA enabled, tagged strictly to tax retention review.",
                    "text/markdown",
                )
            },
        )
        assert r_manual.status_code == 201
        manual_doc = r_manual.json()["document"]
        assert manual_doc["control_tags"] == ["NZ-TAX-01"]
        assert manual_doc["tag_source"] == "manual"

        # 2c. tag_mode="merge" -> combines manual + auto with tag_source == "manual+auto"
        r_merge = client.post(
            "/api/documents/upload",
            data={"tag_mode": "merge", "control_tags": "NZ-TAX-01"},
            files={
                "file": (
                    "merge_siem_evidence.md",
                    b"SIEM audit logging pipeline with continuous syslog monitoring verified.",
                    "text/markdown",
                )
            },
        )
        assert r_merge.status_code == 201
        merge_doc = r_merge.json()["document"]
        assert merge_doc["tag_source"] == "manual+auto"
        assert "NZ-TAX-01" in merge_doc["control_tags"]
        assert "A.8.15" in merge_doc["control_tags"]

        # 2d. Paste JSON mode also routes through IngestionService & tag classification
        r_paste = client.post(
            "/api/documents/upload",
            json={
                "title": "Pasted Backup Drill",
                "filename": "pasted-backup.md",
                "tag_mode": "auto_if_blank",
                "content": "PostgreSQL backup restore drill passed with verified RPO snapshot.",
            },
        )
        assert r_paste.status_code == 201
        paste_doc = r_paste.json()["document"]
        assert paste_doc["tag_source"] == "auto"
        assert "A.8.13" in paste_doc["control_tags"]

        # 2e. Invalid tag_mode rejected with 422
        r_bad = client.post(
            "/api/documents/upload",
            data={"tag_mode": "invalid_mode"},
            files={"file": ("bad.md", b"hello", "text/markdown")},
        )
        assert r_bad.status_code == 422

        # 2f. PATCH /api/documents/{doc_id}/metadata updates tags and flips tag_source -> manual
        r_patch = client.patch(
            f"/api/documents/{auto_doc['id']}/metadata",
            json={"organization": "KiwiPay", "control_tags": ["A.5.15", "ISO-27001"]},
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()["document"]
        assert patched["organization"] == "KiwiPay"
        assert patched["control_tags"] == ["A.5.15", "ISO-27001"]
        assert patched["tag_source"] == "manual"


# ---------------------------------------------------------------------------
# 3. Path B Vision Micro-Batching, Scanned PDF, Failure & Retry
# ---------------------------------------------------------------------------


def test_path_b_vision_micro_batch_scanned_pdf_and_retry(tmp_path: Path) -> None:
    lock = threading.Lock()
    state: dict[str, Any] = {"should_fail": False, "calls": []}

    def _mock_vision(image_bytes: bytes, locator: str) -> str:
        assert len(image_bytes) > 16
        with lock:
            state["calls"].append((locator, len(image_bytes)))
            if state["should_fail"]:
                raise RuntimeError("Simulated VLM VRAM timeout")
            call_num = len(state["calls"])
        return (
            "## Artifact Type\n- System Screenshot\n\n"
            "## Observed Dates & Timestamps\n- 2026-10-20T09:15:00Z\n\n"
            "## Visible Controls / Settings / Toggles\n"
            f"- Okta FIDO2 Hardware MFA: ENFORCED (batch item {call_num})\n\n"
            "## Visible Accounts, Systems, Identifiers & Tables\n"
            "- System: AlphaVault Production Console, Control: A.5.15\n"
        )

    cfg = _make_settings(tmp_path, debounce_sec=0.05)
    app = create_app(settings=cfg, auto_seed=True, vision_fn=_mock_vision)

    with TestClient(app) as client:
        # 3a. Multi-file upload of 2 PNG screenshots -> immediately queued for Vision
        png1 = _make_png_bytes((20, 80, 160))
        png2 = _make_png_bytes((180, 60, 40))
        r_multi = client.post(
            "/api/documents/upload",
            data={"title": "Ignored Multi Title", "doc_type": "evidence"},
            files=[
                ("files", ("okta_console_01.png", png1, "image/png")),
                ("files", ("okta_console_02.png", png2, "image/png")),
            ],
        )
        assert r_multi.status_code == 201
        multi_body = r_multi.json()
        assert multi_body["queued_for_vision"] is True
        assert multi_body["queued_count"] == 2
        assert multi_body["uploaded_count"] == 0
        assert len(multi_body["results"]) == 2
        for item in multi_body["results"]:
            assert item["queued_for_vision"] is True
            assert item["document"]["ingest_status"] == "queued"
            # Multi-file upload derives titles from filenames instead of custom title.
            assert item["document"]["title"] != "Ignored Multi Title"

        doc_ids = [item["document"]["id"] for item in multi_body["results"]]

        # Wait for micro-batch worker to finish
        assert app.state.ingestion.wait_for_idle(timeout=5.0) is True

        docs_by_id = {d["id"]: d for d in client.get("/api/documents").json()["items"]}
        for did in doc_ids:
            assert docs_by_id[did]["ingest_status"] == "indexed"
            assert docs_by_id[did]["extraction_method"] == "vlm_ocr"
            assert docs_by_id[did]["chunk_count"] >= 1
            assert "A.5.15" in docs_by_id[did]["control_tags"]

        # Searchable via /api/rag/search with extraction_method == "vlm_ocr"
        s_vlm = client.post(
            "/api/rag/search",
            json={"query": "AlphaVault Production Console Okta FIDO2 Hardware MFA", "top_k": 5},
        )
        assert s_vlm.status_code == 200
        vlm_hits = [h for h in s_vlm.json()["hits"] if h["doc_id"] in doc_ids]
        assert len(vlm_hits) >= 1
        assert all(h["extraction_method"] == "vlm_ocr" for h in vlm_hits)

        # 3b. Scanned blank-text PDF (1 page with no text) -> Path B (vlm_ocr) via pypdfium2
        before_calls = len(state["calls"])
        blank_pdf = _make_blank_pdf_bytes(pages=1)
        r_scan = client.post(
            "/api/documents/upload",
            files={"files": ("scanned_attestation.pdf", blank_pdf, "application/pdf")},
        )
        assert r_scan.status_code == 201
        scan_body = r_scan.json()
        assert scan_body["queued_for_vision"] is True
        scan_doc_id = scan_body["document"]["id"]
        assert scan_body["document"]["extraction_method"] == "vlm_ocr"

        assert app.state.ingestion.wait_for_idle(timeout=5.0) is True
        assert len(state["calls"]) == before_calls + 1
        assert state["calls"][-1][0] == "page:1"
        scan_doc = app.state.db.get_document(scan_doc_id)
        assert scan_doc is not None
        assert scan_doc["ingest_status"] == "indexed"
        assert scan_doc["extraction_method"] == "vlm_ocr"
        assert scan_doc["chunk_count"] >= 1

        # 3c. Vision failure -> pending_vlm with ingest_error & preserved file, then retry succeeds
        with lock:
            state["should_fail"] = True
        png3 = _make_png_bytes((30, 190, 90))
        r_fail = client.post(
            "/api/documents/upload",
            files={"file": ("flaky_screenshot.png", png3, "image/png")},
        )
        assert r_fail.status_code == 201
        fail_doc_id = r_fail.json()["document"]["id"]
        assert app.state.ingestion.wait_for_idle(timeout=5.0) is True

        failed_doc = app.state.db.get_document(fail_doc_id)
        assert failed_doc is not None
        assert failed_doc["ingest_status"] == "pending_vlm"
        assert "Simulated VLM VRAM timeout" in failed_doc["ingest_error"]
        assert failed_doc["storage_path"]
        assert Path(failed_doc["storage_path"]).is_file()

        # Recover vision_fn and call POST /api/documents/{doc_id}/retry-vision
        with lock:
            state["should_fail"] = False
        r_retry = client.post(f"/api/documents/{fail_doc_id}/retry-vision")
        assert r_retry.status_code == 200
        retry_body = r_retry.json()
        assert retry_body["queued"] is True
        assert retry_body["document"]["id"] == fail_doc_id

        assert app.state.ingestion.wait_for_idle(timeout=5.0) is True
        recovered = app.state.db.get_document(fail_doc_id)
        assert recovered is not None
        assert recovered["ingest_status"] == "indexed"
        assert recovered["ingest_error"] == ""
        assert recovered["extraction_method"] == "vlm_ocr"
        assert recovered["chunk_count"] >= 1

        # Error handling on retry-vision: 404 for unknown doc, 400 for native text doc
        assert client.post("/api/documents/DOC-DOES-NOT-EXIST/retry-vision").status_code == 404
        assert client.post("/api/documents/FIN-POL-001/retry-vision").status_code == 400


# ---------------------------------------------------------------------------
# 4. 8 GB VRAM GPUModelManager Orchestration, GPU Endpoints & Controls API
# ---------------------------------------------------------------------------


def test_gpu_model_manager_explicit_eviction_and_prewarm_guard(tmp_path: Path) -> None:
    posted: list[tuple[str, dict[str, Any]]] = []

    def _fake_post(url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        posted.append((url, payload))
        return {"done": True}

    ollama_cfg = Settings(
        llm_provider="ollama",
        ollama_model="qwen3:8b-q4_K_M",
        ollama_vision_model="qwen3.5:4b",
        ollama_chat_keep_alive="10m",
        ollama_vision_keep_alive="90s",
        sqlite_path=str(tmp_path / "gpu.db"),
        uploads_dir=str(tmp_path / "uploads"),
    )
    mgr = GPUModelManager(ollama_cfg, http_post=_fake_post)

    # 4a. Acquire chat -> loads chat model without redundant unload
    with mgr.acquire_chat():
        assert mgr.status()["state"] == "chat"
        assert mgr.status()["loaded_model"] == "qwen3:8b-q4_K_M"
    assert posted == []

    # 4b. Acquire vision -> sends explicit keep_alive: 0 unload for chat_model
    with mgr.acquire_vision(batch_total=2):
        assert mgr.status()["state"] == "vision"
        assert mgr.status()["loaded_model"] == "qwen3.5:4b"
    assert len(posted) == 1
    unload_chat_url, unload_chat_payload = posted[0]
    assert unload_chat_url.endswith("/api/chat")
    assert unload_chat_payload == {
        "model": "qwen3:8b-q4_K_M",
        "messages": [],
        "keep_alive": 0,
    }

    # 4c. Acquire chat -> sends explicit keep_alive: 0 unload for vision_model
    with mgr.acquire_chat():
        assert mgr.status()["state"] == "chat"
        assert mgr.status()["loaded_model"] == "qwen3:8b-q4_K_M"
    assert len(posted) == 2
    unload_vis_url, unload_vis_payload = posted[1]
    assert unload_vis_url.endswith("/api/chat")
    assert unload_vis_payload == {
        "model": "qwen3.5:4b",
        "messages": [],
        "keep_alive": 0,
    }

    # 4d. Prewarm skips when queued_count > 0, and triggers cleanly when idle & vision resident
    with mgr.acquire_vision(batch_total=1):
        pass
    mgr.set_queued_count(2)
    skip_res = mgr.prewarm_chat()
    assert skip_res["triggered"] is False
    assert skip_res["reason"] == "vision_queue_non_empty"

    mgr.set_queued_count(0)
    posted_before_prewarm = len(posted)
    warm_res = mgr.prewarm_chat()
    assert warm_res["triggered"] is True
    assert warm_res["reason"] == "prewarm_started"

    # Wait briefly for background prewarm thread (uses instant fake_post)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if mgr.status()["loaded_model"] == "qwen3:8b-q4_K_M" and mgr.status()["state"] == "idle":
            break
        time.sleep(0.01)

    assert mgr.status()["loaded_model"] == "qwen3:8b-q4_K_M"
    prewarm_calls = posted[posted_before_prewarm:]
    assert any(
        p["model"] == "qwen3.5:4b" and p["keep_alive"] == 0 for _, p in prewarm_calls
    )
    assert any(
        p["model"] == "qwen3:8b-q4_K_M" and p["keep_alive"] == "10m" for _, p in prewarm_calls
    )


def test_gpu_endpoints_health_and_controls_api(tmp_path: Path) -> None:
    # 1. Verify /health, /api/controls, /api/gpu/status, /api/gpu/prewarm on default fake app
    cfg = _make_settings(tmp_path, llm_provider="fake")

    def _dummy_vision(_raw: bytes, _loc: str) -> str:
        return "ok"

    app = create_app(settings=cfg, auto_seed=True, vision_fn=_dummy_vision)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_body = h.json()
        assert h_body["vision_model"] == cfg.ollama_vision_model
        assert isinstance(h_body["gpu"], dict)
        assert h_body["gpu"]["vision_model"] == cfg.ollama_vision_model

        ctrl_resp = client.get("/api/controls")
        assert ctrl_resp.status_code == 200
        ctrl_body = ctrl_resp.json()
        assert ctrl_body["total"] == len(ctrl_body["items"])
        assert ctrl_body["total"] == h_body["controls_count"]
        codes = {c["control_code"] for c in ctrl_body["items"]}
        assert {"A.5.15", "A.8.13", "NZ-TAX-01", "NZ-GST-02"}.issubset(codes)

        gpu_resp = client.get("/api/gpu/status")
        assert gpu_resp.status_code == 200
        gpu_body = gpu_resp.json()
        assert gpu_body["provider"] == "fake"
        assert gpu_body["state"] == "idle"
        assert gpu_body["vision_model"] == cfg.ollama_vision_model

        prewarm_fake = client.post("/api/gpu/prewarm")
        assert prewarm_fake.status_code == 200
        assert prewarm_fake.json()["triggered"] is False
        assert prewarm_fake.json()["reason"] == "provider_not_ollama"

    # 2. Verify POST /api/gpu/prewarm skips in Ollama mode when queued_count > 0 (zero network)
    ollama_cfg = _make_settings(tmp_path / "ollama_case", llm_provider="ollama")
    ollama_app = create_app(settings=ollama_cfg, auto_seed=False)
    with TestClient(ollama_app) as client:
        ollama_app.state.gpu_manager.set_queued_count(3)
        prewarm_busy = client.post("/api/gpu/prewarm")
        assert prewarm_busy.status_code == 200
        body = prewarm_busy.json()
        assert body["triggered"] is False
        assert body["reason"] == "vision_queue_non_empty"
        assert body["status"]["queued_count"] == 3


# ---------------------------------------------------------------------------
# 6. Original Raw Source Viewer & Single-Document Delete / Rollback
# ---------------------------------------------------------------------------


def test_raw_source_viewer_and_single_document_delete(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, debounce_sec=0.05)

    def _mock_vision(_raw: bytes, _loc: str) -> str:
        return "## Artifact Type\n- Okta MFA Screenshot\n- Control A.5.15 verified"

    app = create_app(settings=cfg, auto_seed=True, vision_fn=_mock_vision)

    with TestClient(app) as client:
        # 1. Path A CSV upload preserves raw bytes on disk and serves via /raw
        raw_csv = b"Account,MFA,Status\nalice@kiwipay.nz,FIDO2,OK\n"
        r_csv = client.post(
            "/api/documents/upload",
            data={"organization": "KiwiPay", "doc_type": "evidence"},
            files={"file": ("access_list.csv", raw_csv, "text/csv")},
        )
        assert r_csv.status_code == 201
        csv_doc = r_csv.json()["document"]
        csv_id = csv_doc["id"]
        assert csv_doc["storage_path"]
        assert Path(csv_doc["storage_path"]).is_file()

        r_raw_csv = client.get(f"/api/documents/{csv_id}/raw")
        assert r_raw_csv.status_code == 200
        assert r_raw_csv.headers.get("X-Source-Mode") == "original"
        assert r_raw_csv.content == raw_csv

        # 2. Path B PNG upload serves exact original image bytes
        png_bytes = _make_png_bytes((40, 120, 210))
        r_png = client.post(
            "/api/documents/upload",
            data={"organization": "KiwiPay", "doc_type": "evidence"},
            files={"file": ("mfa_shot.png", png_bytes, "image/png")},
        )
        assert r_png.status_code == 201
        png_id = r_png.json()["document"]["id"]
        assert app.state.ingestion.wait_for_idle(timeout=5.0)

        r_raw_png = client.get(f"/api/documents/{png_id}/raw")
        assert r_raw_png.status_code == 200
        assert r_raw_png.headers["content-type"].startswith("image/png")
        assert r_raw_png.headers.get("X-Source-Mode") == "original"
        assert r_raw_png.content == png_bytes

        # 3. Seeded FIN-* doc reports has_raw_file=False, falls back cleanly & blocks delete
        docs_list = client.get("/api/documents").json()["items"]
        by_id = {d["id"]: d for d in docs_list}
        assert by_id[csv_id]["has_raw_file"] is True
        assert by_id[png_id]["has_raw_file"] is True
        assert by_id["FIN-POL-001"]["has_raw_file"] is False

        r_seed_raw = client.get("/api/documents/FIN-POL-001/raw")
        assert r_seed_raw.status_code == 200
        assert r_seed_raw.headers.get("X-Source-Mode") == "reconstructed"
        assert len(r_seed_raw.text) > 20

        r_seed_del = client.delete("/api/documents/FIN-POL-001")
        assert r_seed_del.status_code == 400

        # 3b. Simulate missing raw binary on disk (legacy upload exception) -> graceful fallback
        saved_png_path = Path(by_id[png_id]["storage_path"])
        saved_png_path.unlink()
        refreshed = client.get(f"/api/documents/{png_id}/chunks").json()["document"]
        assert refreshed["has_raw_file"] is False
        r_missing_raw = client.get(f"/api/documents/{png_id}/raw")
        assert r_missing_raw.status_code == 200
        assert r_missing_raw.headers.get("X-Source-Mode") == "reconstructed"
        assert "Okta MFA Screenshot" in r_missing_raw.text

        # 4. Single-document delete removes DB row, chunks, FTS index, and disk file
        saved_csv_path = Path(csv_doc["storage_path"])
        r_del = client.delete(f"/api/documents/{csv_id}")
        assert r_del.status_code == 200
        del_body = r_del.json()
        assert del_body["deleted"] is True
        assert del_body["doc_id"] == csv_id
        assert del_body["chunks_deleted"] >= 1
        assert del_body["file_removed"] is True
        assert not saved_csv_path.exists()

        # Verify gone from chunks, raw, and FTS search
        assert client.get(f"/api/documents/{csv_id}/chunks").status_code == 404
        assert client.get(f"/api/documents/{csv_id}/raw").status_code == 404
        sr = client.post(
            "/api/rag/search",
            json={"query": "alice@kiwipay.nz FIDO2", "mode": "bm25", "top_k": 5},
        ).json()
        assert all(h["doc_id"] != csv_id for h in sr["hits"])

