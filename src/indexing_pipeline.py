"""The ingestion pipeline: PDF in, vectors and metadata out.

Pipeline stages, matching the project specification:

    1. accept a PDF
    2. extract text with PyMuPDF
    3. extract or accept document metadata
    4. divide the document into meaningful chunks
    5. apply the appropriate passage instructions
    6. generate embeddings
    7. store vectors and metadata in ChromaDB

Stage 5 is the reason a document is indexed more than once. Document vectors
depend on the document-side input format, and three distinct formats exist
across Setups A-D, so each document is embedded under each format. Setups B
and C share a format and therefore share vectors (see ``vector_store``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from config import settings
from src import embedding_engine as ee
from src import vector_store as vs
from src.document_chunker import Chunk, chunk_document
from src.pdf_processor import (
    ExtractedDocument,
    PDFExtractionError,
    compute_file_hash,
    extract_pdf,
    stable_doc_id,
)

logger = logging.getLogger(__name__)

# One representative setup per distinct document format.
DOCUMENT_FORMAT_REPRESENTATIVES: tuple[str, ...] = ("A", "B", "D")

ProgressCallback = Callable[[str, float], None]


@dataclass
class IndexedDocumentInfo:
    doc_id: str
    title: str
    topic: str
    source_path: str
    page_count: int
    abstract_word_count: int
    total_word_count: int
    chunk_count: int
    keywords: list[str]
    file_hash: str
    is_synthetic: bool
    is_upload: bool = False
    missing_sections: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "topic": self.topic,
            "source_path": self.source_path,
            "page_count": self.page_count,
            "abstract_word_count": self.abstract_word_count,
            "total_word_count": self.total_word_count,
            "chunk_count": self.chunk_count,
            "keywords": self.keywords,
            "file_hash": self.file_hash,
            "is_synthetic": self.is_synthetic,
            "is_upload": self.is_upload,
            "missing_sections": self.missing_sections,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "IndexedDocumentInfo":
        return cls(
            doc_id=data["doc_id"],
            title=data["title"],
            topic=data.get("topic", "uncategorised"),
            source_path=data["source_path"],
            page_count=data.get("page_count", 0),
            abstract_word_count=data.get("abstract_word_count", 0),
            total_word_count=data.get("total_word_count", 0),
            chunk_count=data.get("chunk_count", 0),
            keywords=data.get("keywords", []),
            file_hash=data.get("file_hash", ""),
            is_synthetic=data.get("is_synthetic", False),
            is_upload=data.get("is_upload", False),
            missing_sections=data.get("missing_sections", []),
        )


# --------------------------------------------------------------------------
# Registry — what has been indexed
# --------------------------------------------------------------------------

REGISTRY_PATH = settings.CORPUS_META_DIR / "index_registry.json"


def load_registry() -> dict[str, IndexedDocumentInfo]:
    if not REGISTRY_PATH.exists():
        return {}
    try:
        raw = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Index registry unreadable (%s); treating as empty.", exc)
        return {}
    return {k: IndexedDocumentInfo.from_dict(v) for k, v in raw.get("documents", {}).items()}


def save_registry(registry: dict[str, IndexedDocumentInfo]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(
        json.dumps(
            {
                "embedding_model": settings.EMBEDDING_MODEL,
                "chunk_target_words": settings.CHUNK_TARGET_WORDS,
                "chunk_overlap_words": settings.CHUNK_OVERLAP_WORDS,
                "document_formats": list(DOCUMENT_FORMAT_REPRESENTATIVES),
                "documents": {k: v.to_dict() for k, v in registry.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def find_by_hash(registry: dict[str, IndexedDocumentInfo], file_hash: str) -> str | None:
    for doc_id, info in registry.items():
        if info.file_hash == file_hash:
            return doc_id
    return None


# --------------------------------------------------------------------------
# Topic inference
# --------------------------------------------------------------------------


def infer_topic(path: Path, extracted: ExtractedDocument) -> str:
    """Derive a topic from the containing folder, else from keywords."""
    folder = path.parent.name
    if folder in settings.TOPIC_BY_KEY:
        return folder

    haystack = " ".join(extracted.keywords).lower() + " " + extracted.title.lower()
    scores: dict[str, int] = {}
    hints = {
        "soil_salinity": ("salin", "salt", "sodium", "sodic"),
        "drought_resistance": ("drought", "water stress", "climate resil", "deficit"),
        "irrigation": ("irrigation", "groundwater", "aquifer", "drip", "water conserv"),
        "crop_productivity": ("productivity", "yield", "nutrient", "nitrogen", "climate change"),
        "pest_resistance": ("pest", "insect", "biological control", "resistance durab"),
    }
    for topic, needles in hints.items():
        scores[topic] = sum(1 for n in needles if n in haystack)

    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "uncategorised"


# --------------------------------------------------------------------------
# Indexing a single document
# --------------------------------------------------------------------------


def index_pdf(
    path: str | Path,
    *,
    topic: str | None = None,
    is_upload: bool = False,
    registry: dict[str, IndexedDocumentInfo] | None = None,
    skip_if_unchanged: bool = True,
) -> tuple[IndexedDocumentInfo, bool]:
    """Index one PDF under every document format.

    Returns ``(info, was_indexed)``. ``was_indexed`` is False when the file was
    already present with the same content hash and indexing was skipped.
    """
    path = Path(path)
    registry = load_registry() if registry is None else registry

    extracted = extract_pdf(path)
    doc_id = stable_doc_id(extracted)
    file_hash = compute_file_hash(path)

    existing = registry.get(doc_id)
    if skip_if_unchanged and existing and existing.file_hash == file_hash:
        logger.info("Skipping %s; already indexed and unchanged.", doc_id)
        return existing, False

    duplicate_id = find_by_hash(registry, file_hash)
    if skip_if_unchanged and duplicate_id and duplicate_id != doc_id:
        logger.info(
            "Skipping %s; identical content already indexed as %s.", path.name, duplicate_id
        )
        return registry[duplicate_id], False

    resolved_topic = topic or infer_topic(path, extracted)
    chunks = chunk_document(extracted, doc_id)

    if not chunks:
        raise PDFExtractionError(
            f"{path.name} produced no indexable chunks after extraction."
        )

    # Replace any prior vectors so re-indexing never leaves stale records.
    vs.delete_document(doc_id)

    abstract_text = extracted.abstract or extracted.full_text[:1500]
    base_metadata = {
        "doc_id": doc_id,
        "title": extracted.title,
        "topic": resolved_topic,
        "source_path": str(path),
        "source_filename": path.name,
        "page_count": extracted.page_count,
        "abstract_word_count": extracted.abstract_word_count,
        "total_word_count": extracted.word_count,
        "is_synthetic": extracted.is_synthetic,
        "is_upload": is_upload,
        "keywords": extracted.keywords,
    }

    for setup_name in DOCUMENT_FORMAT_REPRESENTATIVES:
        # --- abstract level: the problem statement's retrieval unit ---
        abstract_vec = ee.embed_documents(
            [abstract_text], setup_name, titles=[extracted.title]
        )
        vs.upsert_records(
            setup_name,
            vs.ABSTRACT_LEVEL,
            ids=[doc_id],
            embeddings=abstract_vec,
            documents=[abstract_text],
            metadatas=[{**base_metadata, "level": vs.ABSTRACT_LEVEL, "section": "abstract"}],
        )

        # --- chunk level: RAG grounding ---
        chunk_vecs = ee.embed_documents(
            [c.text for c in chunks],
            setup_name,
            titles=[extracted.title] * len(chunks),
        )
        vs.upsert_records(
            setup_name,
            vs.CHUNK_LEVEL,
            ids=[c.chunk_id for c in chunks],
            embeddings=chunk_vecs,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    **base_metadata,
                    "level": vs.CHUNK_LEVEL,
                    "chunk_id": c.chunk_id,
                    "section": c.section,
                    "section_label": c.section_label,
                    "chunk_index": c.chunk_index,
                    "page_number": c.page_number,
                    "chunk_word_count": c.word_count,
                }
                for c in chunks
            ],
        )

    info = IndexedDocumentInfo(
        doc_id=doc_id,
        title=extracted.title,
        topic=resolved_topic,
        source_path=str(path),
        page_count=extracted.page_count,
        abstract_word_count=extracted.abstract_word_count,
        total_word_count=extracted.word_count,
        chunk_count=len(chunks),
        keywords=extracted.keywords,
        file_hash=file_hash,
        is_synthetic=extracted.is_synthetic,
        is_upload=is_upload,
        missing_sections=extracted.missing_sections,
    )

    registry[doc_id] = info
    save_registry(registry)
    logger.info("Indexed %s (%d chunks) under %d document formats.",
                doc_id, len(chunks), len(DOCUMENT_FORMAT_REPRESENTATIVES))
    return info, True


# --------------------------------------------------------------------------
# Bulk indexing
# --------------------------------------------------------------------------


def discover_corpus_pdfs() -> list[Path]:
    """Every PDF under data/, demonstration corpus and uploads alike."""
    found: list[Path] = []
    for topic in settings.TOPICS:
        folder = settings.DATA_DIR / topic.folder
        if folder.exists():
            found.extend(sorted(folder.glob("*.pdf")))
    if settings.UPLOAD_DIR.exists():
        found.extend(sorted(settings.UPLOAD_DIR.glob("*.pdf")))
    return found


def index_corpus(
    paths: Iterable[Path] | None = None,
    *,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Index many PDFs, reporting progress and collecting failures."""
    pdfs = list(paths) if paths is not None else discover_corpus_pdfs()
    registry = load_registry()

    indexed: list[str] = []
    skipped: list[str] = []
    failures: list[tuple[str, str]] = []

    total = len(pdfs)
    for position, pdf in enumerate(pdfs, start=1):
        if progress:
            progress(pdf.name, position / total if total else 1.0)
        try:
            info, was_indexed = index_pdf(
                pdf,
                registry=registry,
                is_upload=pdf.parent == settings.UPLOAD_DIR,
                skip_if_unchanged=not force,
            )
            (indexed if was_indexed else skipped).append(info.doc_id)
        except (PDFExtractionError, ee.EmbeddingModelError, vs.VectorStoreError) as exc:
            logger.error("Failed to index %s: %s", pdf.name, exc)
            failures.append((pdf.name, str(exc)))

    return {
        "indexed": indexed,
        "skipped": skipped,
        "failures": failures,
        "total_documents": len(registry),
    }


def remove_document(doc_id: str) -> bool:
    """Delete a document's vectors and registry entry."""
    registry = load_registry()
    if doc_id not in registry:
        return False
    vs.delete_document(doc_id)
    del registry[doc_id]
    save_registry(registry)
    logger.info("Removed %s from the index.", doc_id)
    return True


def index_health() -> dict[str, object]:
    """Consistency between the registry and what is actually stored."""
    registry = load_registry()
    stored = vs.indexed_doc_ids(vs.ABSTRACT_LEVEL)
    registered = set(registry)
    return {
        "registered": len(registered),
        "stored": len(stored),
        "missing_vectors": sorted(registered - stored),
        "orphan_vectors": sorted(stored - registered),
        "healthy": registered == stored and bool(registered),
        "collections": vs.collection_stats(),
    }
