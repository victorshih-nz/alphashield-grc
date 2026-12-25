"""Unit & integration tests for PDF/MD parsing, chunking, SQLite FTS5 Hybrid RRF, and Rerank."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from pypdf import PdfWriter

from src.db import Database
from src.rag import RAGEngine, chunk_sections, parse_document_bytes, validate_safe_filename
from src.seed_data import seed_database


def _make_sample_pdf_bytes(lines: list[str]) -> bytes:
    """Create a valid minimal 1-page PDF containing embedded text via pypdf."""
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
    escaped = " ".join(lines).replace("(", "[").replace(")", "]")
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_filename_validation_blocks_path_traversal() -> None:
    assert validate_safe_filename("policy-v1.md") == "policy-v1.md"
    for bad in ("../secret.md", "..\\secret.md", "dir/file.txt", "bad\x00.pdf"):
        with pytest.raises(ValueError):
            validate_safe_filename(bad)


def test_section_chunking_preserves_locators_and_overlap() -> None:
    md = (
        "# Access Control\n"
        + ("FIDO2 hardware MFA is enforced for admins. " * 20)
        + "\n## Review\nQuarterly sign-off."
    )
    sha256, sections = parse_document_bytes("policy.md", md.encode("utf-8"))
    assert len(sha256) == 64
    assert len(sections) == 2
    chunks = chunk_sections("DOC-TEST", sections, chunk_size=220, chunk_overlap=50)
    assert len(chunks) >= 3
    assert "Access Control" in chunks[0]["locator"]
    assert any("Review" in c["locator"] for c in chunks)


def test_pdf_ingestion_and_4_mode_hybrid_rerank_search(tmp_path: Path) -> None:
    db = Database(str(tmp_path / "rag.db"))
    rag = RAGEngine(db)
    seed_database(db, rag)

    pdf_bytes = _make_sample_pdf_bytes(
        ["NZ GST Audit Sample 2026: Quarterly reconciliation verified for FinPay ledger."]
    )
    doc = rag.ingest_document(
        doc_id="DOC-PDF-01",
        title="Uploaded PDF GST Evidence",
        filename="gst-sample.pdf",
        content_bytes=pdf_bytes,
        doc_type="evidence",
    )
    assert doc["chunk_count"] >= 1
    chunks = db.get_chunks_by_doc(doc["id"])
    assert chunks[0]["locator"].startswith("page:1")

    res = rag.search(
        "Compare NZ IRD 7-year tax retention NZ-TAX-01 vs 30-day ops log retention",
        mode="hybrid_rerank",
        top_k=5,
        compare_all=True,
    )
    assert res["mode"] == "hybrid_rerank"
    assert len(res["hits"]) >= 2
    assert set(res["comparison"].keys()) == {"bm25", "dense", "hybrid_rrf", "hybrid_rerank"}
    top_hit = res["hits"][0]
    assert "rank_before_rerank" in top_hit
    assert "rank_after_rerank" in top_hit
    assert "rank_delta" in top_hit
    assert top_hit["rank_after_rerank"] == 1
