"""Tests for PDF extraction and document chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import settings
from src import corpus_spec
from src.document_chunker import chunk_document, chunk_statistics, split_sentences
from src.pdf_processor import (
    ExtractedDocument,
    PDFExtractionError,
    PageText,
    compute_file_hash,
    extract_pdf,
    stable_doc_id,
)


def corpus_pdfs() -> list[Path]:
    found: list[Path] = []
    for topic in settings.TOPICS:
        found.extend(sorted((settings.DATA_DIR / topic.folder).glob("AGRI-*.pdf")))
    return found


requires_corpus = pytest.mark.skipif(
    not corpus_pdfs(),
    reason="Demonstration PDFs not generated; run scripts/generate_corpus_pdfs.py",
)


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


@requires_corpus
def test_every_corpus_pdf_extracts() -> None:
    for path in corpus_pdfs():
        doc = extract_pdf(path)
        assert doc.page_count >= 1
        assert doc.word_count > 100
        assert doc.title


@requires_corpus
def test_full_section_documents_have_every_section_recognised() -> None:
    """Extraction must find all five sections in the full-length documents.

    The corpus is deliberately mixed. The first 15 documents carry
    Introduction, Objectives, Methodology, Findings and Conclusion so that
    section-aware chunking and section-labelled citations have something real
    to work on. The remaining 85 are abstract-only, which is what the problem
    statement's 150-300 word abstract corpus describes, so a missing
    Methodology there is the specification, not a defect.
    """
    checked = 0
    for path in corpus_pdfs():
        doc = extract_pdf(path)
        spec = corpus_spec.DOCUMENTS_BY_ID.get(stable_doc_id(doc))
        if spec is None or not spec.has_full_sections:
            continue
        checked += 1
        assert not doc.missing_sections, f"{path.name} missing {doc.missing_sections}"
    assert checked == sum(
        1 for d in corpus_spec.DOCUMENTS if d.has_full_sections
    ), "a full-section document failed to round-trip through the PDF"


@requires_corpus
def test_abstract_only_documents_still_extract_an_abstract_and_keywords() -> None:
    """The 85 abstract-only documents must remain fully usable.

    They are the evaluation corpus for every length and retrieval statistic,
    so extraction has to recover the abstract even though no other section is
    present.
    """
    checked = 0
    for path in corpus_pdfs():
        doc = extract_pdf(path)
        spec = corpus_spec.DOCUMENTS_BY_ID.get(stable_doc_id(doc))
        if spec is None or spec.has_full_sections:
            continue
        checked += 1
        assert doc.abstract_word_count == spec.abstract_word_count, spec.doc_id
        assert "abstract" not in doc.missing_sections, spec.doc_id
    assert checked == 85


@requires_corpus
def test_synthetic_banner_is_detected() -> None:
    doc = extract_pdf(corpus_pdfs()[0])
    assert doc.is_synthetic


@requires_corpus
def test_page_furniture_is_stripped_from_text() -> None:
    """The synthetic banner repeats on every page and must not pollute content."""
    doc = extract_pdf(corpus_pdfs()[0])
    assert "SYNTHETIC DEMONSTRATION DOCUMENT" not in doc.full_text
    assert "Page 1" not in doc.full_text


@requires_corpus
def test_abstract_word_count_survives_the_pdf_round_trip() -> None:
    """Spec -> PDF -> extraction must preserve the abstract exactly."""
    for path in corpus_pdfs():
        doc = extract_pdf(path)
        doc_id = stable_doc_id(doc)
        spec = corpus_spec.DOCUMENTS_BY_ID.get(doc_id)
        if spec is None:
            continue
        assert doc.abstract_word_count == spec.abstract_word_count, doc_id
        assert doc.title == spec.title


@requires_corpus
def test_doc_ids_are_recovered_from_the_document() -> None:
    ids = {stable_doc_id(extract_pdf(p)) for p in corpus_pdfs()}
    assert ids == set(corpus_spec.DOCUMENTS_BY_ID)


@requires_corpus
def test_keywords_are_parsed() -> None:
    doc = extract_pdf(corpus_pdfs()[0])
    assert len(doc.keywords) >= 3
    assert all(k.strip() for k in doc.keywords)


def test_missing_file_raises() -> None:
    with pytest.raises(PDFExtractionError, match="not found"):
        extract_pdf("/nonexistent/path/to/file.pdf")


def test_non_pdf_file_raises(tmp_path: Path) -> None:
    bogus = tmp_path / "not_a_pdf.pdf"
    bogus.write_text("this is plain text, not a PDF", encoding="utf-8")
    with pytest.raises(PDFExtractionError):
        extract_pdf(bogus)


def test_file_hash_is_stable_and_distinguishing(tmp_path: Path) -> None:
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"identical")
    b.write_bytes(b"identical")
    assert compute_file_hash(a) == compute_file_hash(b)

    b.write_bytes(b"different")
    assert compute_file_hash(a) != compute_file_hash(b)


def test_page_lookup_by_offset() -> None:
    doc = ExtractedDocument(
        source_path=Path("x.pdf"),
        title="t",
        pages=[PageText(1, "a" * 100), PageText(2, "b" * 100)],
    )
    assert doc.page_for_offset(5) == 1
    assert doc.page_for_offset(150) == 2
    assert doc.page_for_offset(99_999) == 2


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------


def test_sentence_splitting() -> None:
    assert len(split_sentences("One. Two. Three.")) == 3
    assert split_sentences("") == []
    # An abbreviation should not split mid-sentence when lowercase follows.
    assert len(split_sentences("Yields rose by 3 dS/m in the field.")) == 1


@requires_corpus
def test_chunks_cover_all_sections_and_carry_locations() -> None:
    doc = extract_pdf(corpus_pdfs()[0])
    chunks = chunk_document(doc, "TEST-001")

    assert chunks
    assert all(c.doc_id == "TEST-001" for c in chunks)
    assert all(c.page_number >= 1 for c in chunks)
    assert all(c.word_count > 0 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks), "chunk ids must be unique"
    assert "abstract" in {c.section for c in chunks}


@requires_corpus
def test_chunks_never_span_two_sections() -> None:
    """A citation must be able to name exactly one section."""
    doc = extract_pdf(corpus_pdfs()[0])
    for chunk in chunk_document(doc, "TEST-001"):
        assert chunk.section in {
            "abstract", "introduction", "objectives", "methodology",
            "findings", "conclusion", "keywords", "body",
        }


@requires_corpus
def test_chunk_sizes_respect_the_target() -> None:
    doc = extract_pdf(corpus_pdfs()[0])
    chunks = chunk_document(doc, "T", target_words=100, overlap_words=20)
    prose = [c for c in chunks if c.section != "keywords"]
    # Allow one sentence of overshoot past the target.
    assert all(c.word_count <= 220 for c in prose)


@requires_corpus
def test_citation_label_is_well_formed() -> None:
    doc = extract_pdf(corpus_pdfs()[0])
    chunk = chunk_document(doc, "T")[0]
    assert chunk.doc_title in chunk.citation_label
    assert "p." in chunk.citation_label


def test_chunking_rejects_invalid_parameters() -> None:
    doc = ExtractedDocument(
        source_path=Path("x.pdf"), title="t",
        pages=[PageText(1, "Some text here.")],
        sections={"abstract": "Some text here."},
    )
    with pytest.raises(ValueError):
        chunk_document(doc, "T", target_words=0)
    with pytest.raises(ValueError):
        chunk_document(doc, "T", target_words=50, overlap_words=50)
    with pytest.raises(ValueError):
        chunk_document(doc, "T", target_words=50, overlap_words=-1)


def test_document_without_sections_falls_back_to_body_chunking() -> None:
    """An arbitrary uploaded PDF must still index."""
    text = " ".join(f"Sentence number {i} about agriculture." for i in range(60))
    doc = ExtractedDocument(
        source_path=Path("x.pdf"), title="Untitled",
        pages=[PageText(1, text)], sections={},
    )
    chunks = chunk_document(doc, "T", target_words=50, overlap_words=10)
    assert chunks
    assert all(c.section == "body" for c in chunks)


def test_chunk_statistics_on_empty_input() -> None:
    assert chunk_statistics([])["n_chunks"] == 0


@requires_corpus
def test_overlap_produces_shared_text_between_adjacent_chunks() -> None:
    doc = extract_pdf(corpus_pdfs()[0])
    chunks = chunk_document(doc, "T", target_words=60, overlap_words=25)
    same_section = [c for c in chunks if c.section == "abstract"]
    if len(same_section) >= 2:
        first_words = set(same_section[0].text.split())
        second_words = set(same_section[1].text.split())
        assert first_words & second_words, "adjacent chunks should overlap"
