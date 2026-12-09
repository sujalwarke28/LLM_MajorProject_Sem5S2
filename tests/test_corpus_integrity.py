"""Tests that the 100-document corpus matches its specification.

Experiments run on a corpus that has drifted out of specification are worse
than no experiments, because the numbers look valid. These tests are the
guard against that.
"""

from __future__ import annotations

from collections import Counter

import pytest

from config import settings
from src import corpus_spec


# --------------------------------------------------------------------------
# Composition
# --------------------------------------------------------------------------


def test_corpus_validates_against_its_own_specification() -> None:
    """The single assertion that subsumes the rest; reported in detail."""
    problems = corpus_spec.validate_corpus()
    assert problems == [], "\n".join(problems)


def test_corpus_has_exactly_one_hundred_documents() -> None:
    assert len(corpus_spec.DOCUMENTS) == 100


def test_every_topic_has_exactly_twenty_documents() -> None:
    counts = Counter(d.topic for d in corpus_spec.DOCUMENTS)
    assert set(counts) == set(settings.TOPIC_BY_KEY), "unexpected or missing topic"
    for topic, n in sorted(counts.items()):
        assert n == 20, f"{topic} has {n} documents"


def test_band_distribution_matches_the_required_counts() -> None:
    assert corpus_spec.band_distribution() == {
        "short": 25,
        "medium": 35,
        "long": 25,
        "very_long": 15,
    }


def test_length_bands_are_spread_across_every_topic() -> None:
    """No topic may monopolise a band, or hoard all the short documents."""
    for topic, bands in corpus_spec.band_distribution_by_topic().items():
        for band, n in bands.items():
            assert n > 0, f"{topic} has no {band} documents"
    # 25/35/25/15 over five topics divides exactly as 5/7/5/3 each.
    for topic, bands in corpus_spec.band_distribution_by_topic().items():
        assert bands == {"short": 5, "medium": 7, "long": 5, "very_long": 3}, topic


# --------------------------------------------------------------------------
# Abstract lengths
# --------------------------------------------------------------------------


def test_every_abstract_is_within_the_problem_statement_range() -> None:
    """Problem Statement 127 specifies abstracts of 150-300 words."""
    for doc in corpus_spec.DOCUMENTS:
        words = doc.abstract_word_count
        assert 150 <= words <= 300, f"{doc.doc_id} has {words} words"


def test_every_abstract_sits_inside_its_declared_band() -> None:
    for doc in corpus_spec.DOCUMENTS:
        lo, hi = corpus_spec.LENGTH_BANDS[doc.intended_length_band]
        words = doc.abstract_word_count
        assert lo <= words <= hi, (
            f"{doc.doc_id} declares {doc.intended_length_band} ({lo}-{hi}) "
            f"but has {words} words"
        )


def test_band_boundaries_are_contiguous_and_cover_the_range() -> None:
    bounds = [corpus_spec.LENGTH_BANDS[b] for b in corpus_spec.BAND_ORDER]
    assert bounds[0][0] == 150
    assert bounds[-1][1] == 300
    for (_, upper), (lower, _) in zip(bounds, bounds[1:]):
        assert lower == upper + 1, "bands must be contiguous with no gap or overlap"


def test_band_for_word_count_agrees_with_declared_bands() -> None:
    for doc in corpus_spec.DOCUMENTS:
        assert (
            corpus_spec.band_for_word_count(doc.abstract_word_count)
            == doc.intended_length_band
        ), doc.doc_id


def test_local_short_threshold_is_distinct_from_the_benchmark_threshold() -> None:
    """The two definitions must not be silently merged."""
    from src import benchmark_data as bd

    assert corpus_spec.LOCAL_SHORT_ABSTRACT_MAX_WORDS == 175
    assert bd.SHORT_ABSTRACT_WORD_THRESHOLD == 150
    assert (
        corpus_spec.LOCAL_SHORT_ABSTRACT_MAX_WORDS
        != bd.SHORT_ABSTRACT_WORD_THRESHOLD
    )


def test_no_abstract_falls_under_the_benchmark_short_threshold() -> None:
    """Consequence of the 150-word floor, and the reason a local definition exists."""
    summary = corpus_spec.abstract_length_summary()
    assert summary["n_short_under_150"] == 0
    assert summary["n_local_short"] == 25


# --------------------------------------------------------------------------
# Uniqueness and required fields
# --------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["doc_id", "title", "abstract"])
def test_fields_are_unique_across_the_corpus(field: str) -> None:
    values = [getattr(d, field) for d in corpus_spec.DOCUMENTS]
    duplicates = sorted(v for v, c in Counter(values).items() if c > 1)
    assert not duplicates, f"duplicate {field}: {duplicates[:3]}"


def test_every_document_carries_the_required_metadata() -> None:
    for doc in corpus_spec.DOCUMENTS:
        assert doc.doc_id.startswith("AGRI-"), doc.doc_id
        assert doc.title.strip()
        assert doc.topic in settings.TOPIC_BY_KEY
        assert len(doc.keywords) >= 3, f"{doc.doc_id} has {len(doc.keywords)} keywords"
        assert all(k.strip() for k in doc.keywords)
        assert doc.abstract.strip()


def test_document_ids_run_from_001_to_100_without_gaps() -> None:
    numbers = sorted(int(d.doc_id.split("-")[1]) for d in corpus_spec.DOCUMENTS)
    assert numbers == list(range(1, 101))


def test_pdf_filenames_are_unique() -> None:
    names = [d.pdf_filename for d in corpus_spec.DOCUMENTS]
    assert len(set(names)) == len(names)


# --------------------------------------------------------------------------
# Authenticity
# --------------------------------------------------------------------------


def test_synthetic_banner_is_unambiguous() -> None:
    banner = corpus_spec.SYNTHETIC_BANNER
    assert "SYNTHETIC" in banner
    assert "NOT A PUBLISHED RESEARCH PAPER" in banner


def test_no_abstract_claims_to_be_published_research() -> None:
    """Guards the "never present synthetic research as authentic" constraint."""
    forbidden = ("doi:", "doi.org", "et al.", "journal of", "proceedings of")
    for doc in corpus_spec.DOCUMENTS:
        lowered = doc.abstract.lower()
        for phrase in forbidden:
            assert phrase not in lowered, f"{doc.doc_id} contains {phrase!r}"


def test_abstracts_describe_their_values_as_illustrative() -> None:
    """Every abstract must disclaim its own numbers somewhere in the text."""
    for doc in corpus_spec.DOCUMENTS:
        lowered = doc.abstract.lower()
        assert (
            "illustrative" in lowered
            or "demonstration" in lowered
        ), f"{doc.doc_id} does not mark itself as illustrative or demonstrative"


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def test_fifteen_original_documents_retain_their_full_sections() -> None:
    """The extended documents drive section-level citations; they must survive."""
    full = [d for d in corpus_spec.DOCUMENTS if d.has_full_sections]
    assert len(full) == 15
    assert {d.doc_id for d in full} == {f"AGRI-{i:03d}" for i in range(1, 16)}


def test_abstract_only_documents_still_produce_sections() -> None:
    doc = corpus_spec.DOCUMENTS_BY_ID["AGRI-050"]
    assert not doc.has_full_sections
    headings = [h for h, _ in doc.sections()]
    assert headings == ["Abstract", "Keywords"]
    assert doc.full_text().strip()


def test_full_section_documents_expose_every_section() -> None:
    doc = corpus_spec.DOCUMENTS_BY_ID["AGRI-001"]
    headings = [h for h, _ in doc.sections()]
    assert headings == [
        "Abstract", "Introduction", "Research Objectives",
        "Methodology", "Key Findings", "Conclusion", "Keywords",
    ]


def test_evaluation_corpus_is_the_whole_specified_corpus() -> None:
    assert corpus_spec.EVALUATION_CORPUS_IDS == frozenset(
        d.doc_id for d in corpus_spec.DOCUMENTS
    )
    assert len(corpus_spec.EVALUATION_CORPUS_IDS) == 100
