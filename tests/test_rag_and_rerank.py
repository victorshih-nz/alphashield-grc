"""Unit & integration tests for PDF/MD parsing, chunking, SQLite FTS5 Hybrid RRF, and Rerank."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from pypdf import PdfWriter

from src.db import Database
from src.rag import (
    RAGEngine,
    chunk_sections,
    parse_document_bytes,
    split_sentences,
    validate_safe_filename,
)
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


def test_nlp_dynamic_chunker_protects_abbreviations_and_markdown_tables() -> None:
    # 1. Clause IDs, abbreviations, and sentence boundaries split accurately.
    text = (
        "Control A.5.15 requires Aotearoa FinPay Ltd. to enforce FIDO2 MFA under s. 22. "
        "MRR@5 reached 97.7% in Q4-2026! "
        "Statutory records must remain immutable for 7 years. "
        "Any 30-day rolling purge violates retention rules!"
    )
    sents = split_sentences(text)
    assert len(sents) == 4
    assert "A.5.15" in sents[0] and "FinPay Ltd." in sents[0] and "s. 22." in sents[0]
    assert "97.7%" in sents[1]
    assert sents[2] == "Statutory records must remain immutable for 7 years."
    assert sents[3] == "Any 30-day rolling purge violates retention rules!"

    # 2. Markdown tables remain atomic (never sliced mid-row) across sentence chunking.
    md = (
        "# Controls Summary\n"
        "First intro sentence about access controls under A.5.15. "
        "Second intro sentence about privileged recertification.\n\n"
        "| Control | Requirement | Window |\n"
        "| --- | --- | --- |\n"
        "| A.5.15 | Quarterly privileged access review | 90 days |\n"
        "| A.8.13 | PostgreSQL backup restore drill | 90 days |\n"
        "| NZ-TAX-01 | IRD immutable ledger retention | 7 years |\n\n"
        "Closing audit note confirming zero exceptions in Q4-2026."
    )
    _, sections = parse_document_bytes("table.md", md.encode("utf-8"))
    chunks = chunk_sections(
        "DOC-TBL", sections, chunk_size=260, chunk_overlap=90, strategy="sentence"
    )
    table_chunks = [c for c in chunks if "| A.5.15 |" in c["content"]]
    assert len(table_chunks) == 1
    assert "| A.8.13 |" in table_chunks[0]["content"]
    assert "| NZ-TAX-01 |" in table_chunks[0]["content"]


def test_semantic_dynamic_chunker_splits_on_topic_shift() -> None:
    md = (
        "# Combined Notes\n"
        "Hardware FIDO2 passkey MFA is mandatory for every privileged administrator console. "
        "Quarterly privileged access recertification verified all 18 admin identities cleanly. "
        "New Zealand IRD Tax Administration Act s 22 mandates immutable 7-year GST retention. "
        "Quarterly GST sales tax reconciliation balanced with zero variance before myIR filing."
    )
    _, sections = parse_document_bytes("mixed.md", md.encode("utf-8"))
    chunks = chunk_sections(
        "DOC-SEM",
        sections,
        chunk_size=600,
        chunk_overlap=0,
        strategy="semantic",
        semantic_threshold=0.5,
    )
    assert len(chunks) >= 2
    assert "FIDO2" in chunks[0]["content"]
    assert any("GST" in c["content"] or "IRD" in c["content"] for c in chunks[1:])


def test_organization_and_control_tag_metadata_filtering(tmp_path: Path) -> None:
    db = Database(str(tmp_path / "meta.db"))
    rag = RAGEngine(db)
    rag.ingest_document(
        doc_id="DOC-STD",
        title="NIST AI RMF 1.0",
        filename="nist_ai.md",
        content_bytes=b"# NIST AI RMF\nGOVERN and MEASURE controls require AI risk inventory.",
        doc_type="policy",
        organization="Public Standard",
        control_tags="NIST-AI-RMF, ISO-42001",
    )
    rag.ingest_document(
        doc_id="DOC-KP",
        title="KiwiPay AI Evidence",
        filename="kiwipay_ai.md",
        content_bytes=b"# KiwiPay AI Policy\nDraft v0.4 missing AI risk inventory sign-off.",
        doc_type="evidence",
        organization="KiwiPay",
        control_tags="NIST-AI-RMF, A.5.1",
    )
    rag.ingest_document(
        doc_id="DOC-FP",
        title="FinPay Access Evidence",
        filename="finpay_ac.md",
        content_bytes=b"# FinPay Access\nPrivileged FIDO2 MFA review complete for A.5.15.",
        doc_type="evidence",
        organization="Aotearoa FinPay",
        control_tags="A.5.15",
    )

    # Filtering by KiwiPay includes KiwiPay + Public Standard, excluding Aotearoa FinPay
    res_kp = rag.search("AI risk inventory FIDO2 MFA", organization="KiwiPay", top_k=5)
    doc_ids = {h["doc_id"] for h in res_kp["hits"]}
    assert "DOC-KP" in doc_ids
    assert "DOC-STD" in doc_ids
    assert "DOC-FP" not in doc_ids

    # Filtering by control_tag restricts strictly to tagged documents
    res_tag = rag.search("AI risk inventory", control_tag="ISO-42001", top_k=5)
    assert [h["doc_id"] for h in res_tag["hits"]] == ["DOC-STD"]
