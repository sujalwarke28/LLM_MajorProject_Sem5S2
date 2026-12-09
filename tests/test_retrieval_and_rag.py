"""Tests for embedding, vector storage, retrieval, citations and the RAG pipeline.

Tests needing the embedding model or a built index are skipped when those are
unavailable, so the suite still runs on a clean checkout.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from src import embedding_engine as ee
from src import llm_provider, rag_pipeline
from src import vector_store as vs
from src.conversation_manager import Conversation
from src.llm_provider import LLMResponse, ProviderStatus
from src.retrieval_engine import SearchHit


def _index_ready() -> bool:
    try:
        return bool(vs.indexed_doc_ids(vs.ABSTRACT_LEVEL))
    except Exception:  # noqa: BLE001
        return False


def _model_ready() -> bool:
    try:
        ee.load_model()
        return True
    except Exception:  # noqa: BLE001
        return False


requires_index = pytest.mark.skipif(
    not _index_ready(), reason="Vector index not built; run scripts/build_index.py"
)
requires_model = pytest.mark.skipif(
    not _model_ready(), reason="Embedding model unavailable (needs one-time download)"
)


def make_hit(rank: int, doc_id: str, text: str = "text", **meta) -> SearchHit:
    return SearchHit(
        rank=rank,
        record_id=f"{doc_id}::c::{rank}",
        doc_id=doc_id,
        title=meta.pop("title", f"Title {doc_id}"),
        text=text,
        similarity=meta.pop("similarity", 0.9),
        metadata={"section": "abstract", "page_number": 1, **meta},
    )


# --------------------------------------------------------------------------
# Collection routing — the B/C sharing invariant
# --------------------------------------------------------------------------


def test_setups_b_and_c_share_document_vectors() -> None:
    """B and C format documents identically, so they must share storage."""
    assert vs.document_format_signature("B") == vs.document_format_signature("C")
    assert vs.collection_name("B", vs.ABSTRACT_LEVEL) == vs.collection_name(
        "C", vs.ABSTRACT_LEVEL
    )
    assert set(vs.setups_sharing_vectors("B")) == {"B", "C"}


def test_setups_a_b_d_have_distinct_document_formats() -> None:
    signatures = {vs.document_format_signature(s) for s in ("A", "B", "D")}
    assert len(signatures) == 3


def test_abstract_and_chunk_levels_use_different_collections() -> None:
    assert vs.collection_name("D", vs.ABSTRACT_LEVEL) != vs.collection_name(
        "D", vs.CHUNK_LEVEL
    )


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------


def test_cosine_similarity_identities() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert ee.cosine_similarity(a, a)[0] == pytest.approx(1.0)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert ee.cosine_similarity(a, b)[0] == pytest.approx(0.0, abs=1e-6)
    assert ee.cosine_similarity(a, -a)[0] == pytest.approx(-1.0)


def test_cosine_similarity_handles_zero_vectors() -> None:
    zero = np.zeros(3, dtype=np.float32)
    one = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert np.isfinite(ee.cosine_similarity(zero, one)[0])


def test_is_normalised() -> None:
    assert ee.is_normalised(np.array([[1.0, 0.0]], dtype=np.float32))
    assert not ee.is_normalised(np.array([[3.0, 4.0]], dtype=np.float32))


def test_embed_documents_rejects_mismatched_titles() -> None:
    with pytest.raises(ValueError, match="same length"):
        ee.embed_documents(["a", "b"], "D", titles=["only one"])


@requires_model
def test_embeddings_are_normalised_and_shaped_correctly() -> None:
    vectors = ee.embed_documents(["First abstract.", "Second abstract."], "B")
    assert vectors.shape[0] == 2
    assert ee.is_normalised(vectors)


@requires_model
def test_prefix_choice_changes_the_query_vector() -> None:
    """If prefixes did not change the vectors, the experiment would be meaningless."""
    query = "salt tolerant rice varieties"
    a = ee.embed_query(query, "A")
    b = ee.embed_query(query, "B")
    c = ee.embed_query(query, "C")

    assert float(np.dot(a, b)) < 0.999, "no prefix vs query: must differ"
    assert float(np.dot(b, c)) < 0.999, "query: vs passage: must differ"


@requires_model
def test_setups_b_and_c_produce_identical_document_vectors() -> None:
    text = ["An abstract about salinity."]
    b = ee.embed_documents(text, "B")
    c = ee.embed_documents(text, "C")
    assert float(np.dot(b[0], c[0])) == pytest.approx(1.0, abs=1e-5)


@requires_model
def test_truncation_report() -> None:
    short = ee.check_truncation("A short abstract.")
    assert not short.truncated
    assert short.lost_tokens == 0

    long_text = "word " * 5000
    report = ee.check_truncation(long_text)
    assert report.truncated
    assert report.lost_tokens > 0


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------


@requires_index
@requires_model
def test_search_returns_scored_ranked_results() -> None:
    from src import retrieval_engine as rengine

    response = rengine.search("salt tolerant rice varieties", "D", top_k=5)
    assert response.hits
    assert [h.rank for h in response.hits] == list(range(1, len(response.hits) + 1))
    assert all(-1.0 <= h.similarity <= 1.0 for h in response.hits)
    sims = [h.similarity for h in response.hits]
    assert sims == sorted(sims, reverse=True), "results must be ranked by similarity"


@requires_index
@requires_model
def test_search_exposes_the_exact_embedded_query_string() -> None:
    from src import retrieval_engine as rengine

    response = rengine.search("salt tolerant rice", "B", top_k=2)
    assert response.formatted_query == "query: salt tolerant rice"

    response_a = rengine.search("salt tolerant rice", "A", top_k=2)
    assert response_a.formatted_query == "salt tolerant rice"


@requires_index
@requires_model
def test_empty_query_is_rejected() -> None:
    from src import retrieval_engine as rengine

    with pytest.raises(rengine.EmptyQueryError):
        rengine.search("   ", "D")


@requires_index
@requires_model
def test_topic_filter_restricts_results() -> None:
    from src import retrieval_engine as rengine

    response = rengine.search("crop yield", "D", top_k=5, topic="irrigation")
    assert all(h.topic == "irrigation" for h in response.hits)


@requires_index
@requires_model
def test_top_k_is_capped() -> None:
    from config import settings
    from src import retrieval_engine as rengine

    response = rengine.search("agriculture", "D", top_k=9999)
    assert len(response.hits) <= settings.MAX_TOP_K


# --------------------------------------------------------------------------
# Diversification
# --------------------------------------------------------------------------


def test_diversify_caps_chunks_per_document() -> None:
    hits = [make_hit(i, "DOC-1") for i in range(1, 6)]
    out = rag_pipeline.diversify_by_document(hits, limit=3, max_per_document=2)
    assert len(out) == 3
    # Cap applies first; the surplus is only added back to fill the quota.
    assert sum(1 for h in out if h.doc_id == "DOC-1") == 3


def test_diversify_prefers_distinct_documents() -> None:
    hits = [
        make_hit(1, "DOC-1"), make_hit(2, "DOC-1"), make_hit(3, "DOC-1"),
        make_hit(4, "DOC-2"), make_hit(5, "DOC-3"),
    ]
    out = rag_pipeline.diversify_by_document(hits, limit=4, max_per_document=2)
    assert {h.doc_id for h in out} == {"DOC-1", "DOC-2", "DOC-3"}
    assert sum(1 for h in out if h.doc_id == "DOC-1") == 2


def test_diversify_renumbers_ranks() -> None:
    hits = [make_hit(i, f"DOC-{i}") for i in range(1, 5)]
    out = rag_pipeline.diversify_by_document(hits, limit=3)
    assert [h.rank for h in out] == [1, 2, 3]


def test_diversify_handles_empty_input() -> None:
    assert rag_pipeline.diversify_by_document([], limit=5) == []


# --------------------------------------------------------------------------
# Citations
# --------------------------------------------------------------------------


def test_build_context_numbers_extracts_from_one() -> None:
    hits = [make_hit(1, "D1", "First."), make_hit(2, "D2", "Second.")]
    context, citations = rag_pipeline.build_context(hits)
    assert "[1]" in context and "[2]" in context
    assert [c.marker for c in citations] == [1, 2]
    assert citations[0].doc_id == "D1"


def test_build_context_respects_the_character_budget() -> None:
    hits = [make_hit(i, f"D{i}", "x" * 4000) for i in range(1, 8)]
    context, citations = rag_pipeline.build_context(hits)
    assert len(context) <= rag_pipeline.MAX_CONTEXT_CHARS + 4000
    assert len(citations) < len(hits)


def test_citation_location_formatting() -> None:
    _, citations = rag_pipeline.build_context([make_hit(1, "D1", page_number=7)])
    assert "p.7" in citations[0].location
    assert citations[0].reference == "[1]"


# --------------------------------------------------------------------------
# RAG response validation
# --------------------------------------------------------------------------


def _response(answer: str, n_citations: int = 2) -> rag_pipeline.RAGResponse:
    hits = [make_hit(i, f"D{i}") for i in range(1, n_citations + 1)]
    _, citations = rag_pipeline.build_context(hits)
    return rag_pipeline.RAGResponse(
        question="q", answer=answer, citations=citations, retrieved=hits,
        setup="D", generated=True,
    )


def test_cited_markers_are_parsed() -> None:
    assert _response("Claim [1] and another [2].").cited_markers == {1, 2}


def test_fabricated_citation_is_detected() -> None:
    """The model must not be able to invent a source without it being flagged."""
    response = _response("Claim [1] and invented [9].", n_citations=2)
    assert response.invalid_markers == {9}


def test_valid_citations_produce_no_warning() -> None:
    assert _response("Claim [1] and [2].", n_citations=2).invalid_markers == set()


def test_uncited_sources_are_reported() -> None:
    response = _response("Only cites [1].", n_citations=3)
    assert {c.marker for c in response.uncited_citations} == {2, 3}


# --------------------------------------------------------------------------
# Evidence-only behaviour — the core honesty guarantee
# --------------------------------------------------------------------------


@requires_index
@requires_model
def test_no_answer_is_fabricated_without_a_provider() -> None:
    unconfigured = ProviderStatus(False, "none", "", "LLM_PROVIDER is not set.")
    with patch.object(llm_provider, "provider_status", return_value=unconfigured):
        response = rag_pipeline.answer_question("What causes soil salinity?", top_k=3)

    assert response.generated is False
    assert response.evidence_only is True
    assert response.retrieved, "retrieval must still run"
    assert "no answer has been generated" in response.answer.lower()


@requires_index
@requires_model
def test_provider_failure_falls_back_to_evidence_with_correct_wording() -> None:
    configured = ProviderStatus(True, "stub", "stub-model", "Configured.")
    failure = LLMResponse(text="", generated=False, provider="stub", error="HTTP 429")

    with patch.object(llm_provider, "provider_status", return_value=configured), \
         patch.object(llm_provider, "generate", return_value=failure):
        response = rag_pipeline.answer_question("What causes soil salinity?", top_k=3)

    assert response.generated is False
    assert "request failed" in response.answer.lower()
    assert "not configured" not in response.answer.lower()


@requires_index
@requires_model
def test_successful_generation_is_marked_generated() -> None:
    configured = ProviderStatus(True, "stub", "stub-model", "Configured.")
    success = LLMResponse(
        text="Salinity reduces panicle number [1].", generated=True,
        provider="stub", model="stub-model",
    )
    with patch.object(llm_provider, "provider_status", return_value=configured), \
         patch.object(llm_provider, "generate", return_value=success):
        response = rag_pipeline.answer_question("What causes soil salinity?", top_k=3)

    assert response.generated is True
    assert response.provider == "stub"
    assert 1 in response.cited_markers


def test_empty_question_is_handled() -> None:
    response = rag_pipeline.answer_question("   ")
    assert response.generated is False
    assert response.error


# --------------------------------------------------------------------------
# Provider configuration
# --------------------------------------------------------------------------


def test_unconfigured_provider_reports_a_reason() -> None:
    status = llm_provider.provider_status()
    assert isinstance(status.configured, bool)
    assert status.reason


def test_generate_never_raises_when_unconfigured() -> None:
    response = llm_provider.generate("system", "user")
    if not llm_provider.is_configured():
        assert response.generated is False
        assert response.error


def test_api_keys_are_redacted_from_errors() -> None:
    from config import settings as cfg_module

    with patch.object(cfg_module, "llm_settings") as fake:
        fake.return_value.api_key = "sk-secret-value"
        redacted = llm_provider._redact("Error with key sk-secret-value in it")
    assert "sk-secret-value" not in redacted
    assert "REDACTED" in redacted


# --------------------------------------------------------------------------
# Conversation
# --------------------------------------------------------------------------


def test_conversation_records_turns() -> None:
    conversation = Conversation()
    conversation.add_user("first question")
    conversation.add_assistant("an answer")
    assert len(conversation.turns) == 2
    assert conversation.last_user_message == "first question"


def test_conversation_clear() -> None:
    conversation = Conversation()
    conversation.add_user("q")
    conversation.clear()
    assert conversation.is_empty


def test_history_is_capped() -> None:
    conversation = Conversation()
    for i in range(40):
        conversation.add_user(f"q{i}")
        conversation.add_assistant(f"a{i}")
    assert len(conversation.turns) <= 24


def test_followup_queries_are_expanded_with_context() -> None:
    conversation = Conversation()
    conversation.add_user("What are the effects of soil salinity on rice?")
    conversation.add_assistant("An answer.")

    expanded, was_expanded = conversation.build_retrieval_query("what about wheat?")
    assert was_expanded
    assert "salinity" in expanded
    assert expanded.startswith("what about wheat?"), "the new question must lead"


def test_standalone_questions_are_not_expanded() -> None:
    conversation = Conversation()
    conversation.add_user("What are the effects of soil salinity on rice productivity?")
    conversation.add_assistant("An answer.")

    query, was_expanded = conversation.build_retrieval_query(
        "Describe modern irrigation scheduling methods for arid regions"
    )
    assert not was_expanded
    assert query == "Describe modern irrigation scheduling methods for arid regions"


def test_first_question_is_never_expanded() -> None:
    _, was_expanded = Conversation().build_retrieval_query("it")
    assert not was_expanded


def test_expanded_query_is_length_capped() -> None:
    conversation = Conversation()
    for i in range(5):
        conversation.add_user(" ".join(f"word{i}x{j}" for j in range(40)))
        conversation.add_assistant("a")
    expanded, _ = conversation.build_retrieval_query("what about it?")
    assert len(expanded.split()) <= 40


def test_history_prompt_strips_citation_markers() -> None:
    conversation = Conversation()
    conversation.add_user("q")
    conversation.add_assistant("An answer [1] with citations [2].")
    prompt = conversation.build_history_prompt()
    assert "[1]" not in prompt
    assert "[2]" not in prompt


# --------------------------------------------------------------------------
# Prepared tasks
# --------------------------------------------------------------------------


def test_all_prepared_tasks_exist() -> None:
    assert set(rag_pipeline.TASK_PROMPTS) == {"summarise", "compare", "discover", "gaps"}


def test_research_gap_prompt_is_scoped_to_the_local_corpus() -> None:
    """Gap claims must not generalise beyond the retrieved extracts."""
    prompt = rag_pipeline.TASK_PROMPTS["gaps"]
    assert "not gaps in agricultural research as a field" in prompt
    assert "under-researched" in prompt


def test_unknown_task_raises() -> None:
    with pytest.raises(KeyError):
        rag_pipeline.run_task("nonexistent", "question")


def test_system_prompt_forbids_fabrication() -> None:
    prompt = rag_pipeline.SYSTEM_PROMPT.lower()
    assert "never invent a citation" in prompt
    assert "only the supplied extracts" in prompt
    assert "synthetic" in prompt
