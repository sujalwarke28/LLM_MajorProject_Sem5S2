"""Section-aware document chunking.

Chunking serves two purposes in this project.

1. **Grounding.** The Research Copilot cites passages, so a chunk must be
   small enough to be a precise citation and must know which section and page
   it came from.

2. **Length-bias mitigation.** Chunking is one of the two techniques proposed
   in Task 127.3(c). Embedding a whole long document produces one vector that
   averages every subtopic it covers, which is what lets a long document look
   mildly similar to many unrelated short queries. Splitting it means each
   vector represents one focused passage, so a long document competes on the
   relevance of its best passage rather than on breadth.

Chunks never span sections, so a citation can always name its section.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from config import settings
from src.pdf_processor import ExtractedDocument

logger = logging.getLogger(__name__)

SECTION_ORDER: tuple[str, ...] = (
    "abstract",
    "introduction",
    "objectives",
    "methodology",
    "findings",
    "conclusion",
    "keywords",
)

SECTION_LABELS: dict[str, str] = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "objectives": "Research Objectives",
    "methodology": "Methodology",
    "findings": "Key Findings",
    "conclusion": "Conclusion",
    "keywords": "Keywords",
}

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    text: str
    section: str
    chunk_index: int
    page_number: int
    word_count: int

    @property
    def section_label(self) -> str:
        return SECTION_LABELS.get(self.section, self.section.title())

    @property
    def citation_label(self) -> str:
        return f"{self.doc_title} - {self.section_label}, p.{self.page_number}"

    def preview(self, chars: int = 220) -> str:
        if len(self.text) <= chars:
            return self.text
        return self.text[:chars].rsplit(" ", 1)[0] + "..."


def split_sentences(text: str) -> list[str]:
    """Split on sentence boundaries, keeping the terminator attached."""
    parts = _SENTENCE_BOUNDARY.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _pack_sentences(
    sentences: list[str], target_words: int, overlap_words: int
) -> list[str]:
    """Group sentences into chunks near ``target_words`` with a word overlap.

    Splitting on sentence boundaries rather than a fixed word stride keeps
    each chunk readable, which matters because chunks are shown to the user as
    citation evidence, not only embedded.
    """
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        words = len(sentence.split())

        # A single sentence longer than the target becomes its own chunk.
        if words >= target_words and not current:
            chunks.append(sentence)
            continue

        if current_words + words > target_words and current:
            chunks.append(" ".join(current))
            if overlap_words > 0:
                carry: list[str] = []
                carried = 0
                for prior in reversed(current):
                    prior_words = len(prior.split())
                    if carried + prior_words > overlap_words:
                        break
                    carry.insert(0, prior)
                    carried += prior_words
                current = carry
                current_words = carried
            else:
                current = []
                current_words = 0

        current.append(sentence)
        current_words += words

    if current:
        tail = " ".join(current)
        # Fold a trailing fragment into the previous chunk rather than
        # emitting a chunk too small to stand as evidence.
        if len(tail.split()) < settings.CHUNK_MIN_WORDS and chunks:
            chunks[-1] = f"{chunks[-1]} {tail}"
        else:
            chunks.append(tail)

    return chunks


def chunk_document(
    extracted: ExtractedDocument,
    doc_id: str,
    *,
    target_words: int | None = None,
    overlap_words: int | None = None,
) -> list[Chunk]:
    """Chunk a document section by section.

    Falls back to chunking the whole text when no sections were recognised,
    so an arbitrary uploaded PDF still indexes.
    """
    target = target_words if target_words is not None else settings.CHUNK_TARGET_WORDS
    overlap = overlap_words if overlap_words is not None else settings.CHUNK_OVERLAP_WORDS

    if target <= 0:
        raise ValueError("target_words must be positive.")
    if overlap < 0 or overlap >= target:
        raise ValueError("overlap_words must be non-negative and smaller than target_words.")

    chunks: list[Chunk] = []
    index = 0

    available = [s for s in SECTION_ORDER if extracted.sections.get(s)]

    if not available:
        logger.info(
            "No sections recognised in %s; chunking full text.", extracted.source_path.name
        )
        pieces = _pack_sentences(split_sentences(extracted.full_text), target, overlap)
        for piece in pieces:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::body::{index}",
                    doc_id=doc_id,
                    doc_title=extracted.title,
                    text=piece,
                    section="body",
                    chunk_index=index,
                    page_number=_locate_page(extracted, piece),
                    word_count=len(piece.split()),
                )
            )
            index += 1
        return chunks

    for section in available:
        body = extracted.sections[section]

        # Keywords are a short list, not prose; keep them whole.
        pieces = (
            [body]
            if section == "keywords"
            else _pack_sentences(split_sentences(body), target, overlap)
        )

        for piece in pieces:
            if len(piece.split()) < 4:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{section}::{index}",
                    doc_id=doc_id,
                    doc_title=extracted.title,
                    text=piece,
                    section=section,
                    chunk_index=index,
                    page_number=_locate_page(extracted, piece),
                    word_count=len(piece.split()),
                )
            )
            index += 1

    return chunks


def _locate_page(extracted: ExtractedDocument, snippet: str) -> int:
    """Find which page a chunk came from, for citation.

    Matches on a distinctive opening fragment; falls back to page 1 when the
    text was reflowed across a page break and no single page contains it.
    """
    probe = " ".join(snippet.split()[:9])
    if probe:
        for page in extracted.pages:
            if probe in " ".join(page.text.split()):
                return page.page_number
    return extracted.pages[0].page_number if extracted.pages else 1


def chunk_statistics(chunks: list[Chunk]) -> dict[str, float | int]:
    if not chunks:
        return {"n_chunks": 0, "mean_words": 0, "min_words": 0, "max_words": 0}
    counts = [c.word_count for c in chunks]
    return {
        "n_chunks": len(chunks),
        "mean_words": round(sum(counts) / len(counts), 1),
        "min_words": min(counts),
        "max_words": max(counts),
        "n_sections": len({c.section for c in chunks}),
    }
