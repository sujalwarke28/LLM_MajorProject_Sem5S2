"""Persistent ChromaDB vector storage.

Collection layout
-----------------
Document vectors depend only on the *document-side* input format, not on the
query prefix. Setups B and C format documents identically (``"passage: "``,
no title) and differ only in how the query is prefixed. They can therefore
share one collection.

That sharing is not merely an optimisation — it is the stored-data proof of
the answer to Task 127.2(b): moving between B and C costs nothing because no
document text changed, whereas moving from A to B, or from B to D, changes
document text and invalidates every stored vector.

Three document formats exist across the four setups:

    format "none"         Setup A      no prefix, no title
    format "passage"      Setups B, C  "passage: " prefix
    format "passage_title" Setup D     "passage: " prefix + title prepended

Two granularities are stored for each format: abstract level (mirrors the
problem statement's retrieval unit) and chunk level (drives RAG grounding).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings

from config import settings
from src.retrieval_config import SetupConfig, get_config

logger = logging.getLogger(__name__)

ABSTRACT_LEVEL = "abstract"
CHUNK_LEVEL = "chunk"


class VectorStoreError(RuntimeError):
    """Raised when the vector store cannot satisfy a request."""


def document_format_signature(setup: str | SetupConfig) -> str:
    """The document-side format key for a setup.

    Setups sharing a signature share stored document vectors.
    """
    cfg = setup if isinstance(setup, SetupConfig) else get_config(setup)
    if not cfg.doc_prefix and not cfg.prepend_title:
        return "none"
    if cfg.prepend_title:
        return "passage_title"
    return "passage"


def setups_sharing_vectors(setup: str | SetupConfig) -> list[str]:
    """Which setups reuse the same stored document vectors as this one."""
    target = document_format_signature(setup)
    return [
        name
        for name in ("A", "B", "C", "D")
        if document_format_signature(name) == target
    ]


def collection_name(setup: str | SetupConfig, level: str) -> str:
    sig = document_format_signature(setup)
    prefix = (
        settings.ABSTRACT_COLLECTION_PREFIX
        if level == ABSTRACT_LEVEL
        else settings.CHUNK_COLLECTION_PREFIX
    )
    return f"{prefix}_{sig}"


@dataclass(frozen=True)
class StoredRecord:
    """One retrieved record with its similarity score."""

    record_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any]
    similarity: float
    distance: float

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", ""))

    @property
    def section(self) -> str:
        return str(self.metadata.get("section", ""))

    @property
    def page_number(self) -> int:
        return int(self.metadata.get("page_number", 1))

    @property
    def abstract_word_count(self) -> int:
        return int(self.metadata.get("abstract_word_count", 0))

    @property
    def topic(self) -> str:
        return str(self.metadata.get("topic", ""))


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------

_client: chromadb.ClientAPI | None = None


def get_client() -> chromadb.ClientAPI:
    """Persistent Chroma client, created once per process."""
    global _client
    if _client is None:
        settings.VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("Opening ChromaDB at %s", settings.VECTOR_DB_DIR)
        _client = chromadb.PersistentClient(
            path=str(settings.VECTOR_DB_DIR),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
    return _client


def reset_client() -> None:
    """Drop the cached client so a new process state is picked up."""
    global _client
    _client = None


def get_collection(setup: str | SetupConfig, level: str):
    """Fetch or create the collection for a setup and granularity.

    Cosine space is requested explicitly because E5 is trained for cosine
    similarity; this is checklist item 4 in Task 127.4 made concrete.
    """
    name = collection_name(setup, level)
    return get_client().get_or_create_collection(
        name=name,
        metadata={
            "hnsw:space": "cosine",
            "document_format": document_format_signature(setup),
            "level": level,
            "embedding_model": settings.EMBEDDING_MODEL,
        },
    )


def list_collections() -> list[dict[str, Any]]:
    out = []
    for coll in get_client().list_collections():
        try:
            handle = get_client().get_collection(coll.name)
            out.append({"name": coll.name, "count": handle.count()})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not inspect collection %s: %s", coll.name, exc)
    return out


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def upsert_records(
    setup: str | SetupConfig,
    level: str,
    *,
    ids: Sequence[str],
    embeddings: np.ndarray,
    documents: Sequence[str],
    metadatas: Sequence[dict[str, Any]],
) -> int:
    """Insert or replace records. Upsert makes re-indexing idempotent."""
    if not ids:
        return 0
    if not (len(ids) == len(documents) == len(metadatas) == len(embeddings)):
        raise VectorStoreError(
            "ids, embeddings, documents and metadatas must all be the same length."
        )

    collection = get_collection(setup, level)
    collection.upsert(
        ids=list(ids),
        embeddings=[e.tolist() for e in np.asarray(embeddings, dtype=np.float32)],
        documents=list(documents),
        metadatas=[_sanitise(m) for m in metadatas],
    )
    return len(ids)


def _sanitise(metadata: dict[str, Any]) -> dict[str, Any]:
    """Chroma accepts only scalar metadata values."""
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif isinstance(value, (list, tuple)):
            clean[key] = ", ".join(str(v) for v in value)
        else:
            clean[key] = str(value)
    return clean


# --------------------------------------------------------------------------
# Querying
# --------------------------------------------------------------------------


def query(
    setup: str | SetupConfig,
    level: str,
    query_embedding: np.ndarray,
    *,
    top_k: int = 5,
    where: dict[str, Any] | None = None,
) -> list[StoredRecord]:
    """Nearest-neighbour search.

    Chroma returns cosine *distance*; similarity is ``1 - distance``. The
    conversion happens here so no caller has to remember which it received.
    """
    collection = get_collection(setup, level)
    available = collection.count()
    if available == 0:
        return []

    try:
        raw = collection.query(
            query_embeddings=[np.asarray(query_embedding, dtype=np.float32).tolist()],
            n_results=min(top_k, available),
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(f"Vector query failed: {exc}") from exc

    records: list[StoredRecord] = []
    ids = raw.get("ids", [[]])[0]
    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    dists = raw.get("distances", [[]])[0]

    for record_id, text, meta, dist in zip(ids, docs, metas, dists):
        meta = dict(meta or {})
        records.append(
            StoredRecord(
                record_id=record_id,
                doc_id=str(meta.get("doc_id", record_id.split("::")[0])),
                text=text or "",
                metadata=meta,
                similarity=1.0 - float(dist),
                distance=float(dist),
            )
        )
    return records


def fetch_all(setup: str | SetupConfig, level: str) -> list[StoredRecord]:
    """Every stored record, without ranking. Used by analysis pages."""
    collection = get_collection(setup, level)
    if collection.count() == 0:
        return []
    raw = collection.get(include=["documents", "metadatas"])
    return [
        StoredRecord(
            record_id=rid,
            doc_id=str((meta or {}).get("doc_id", rid.split("::")[0])),
            text=text or "",
            metadata=dict(meta or {}),
            similarity=0.0,
            distance=0.0,
        )
        for rid, text, meta in zip(
            raw.get("ids", []), raw.get("documents", []), raw.get("metadatas", [])
        )
    ]


# --------------------------------------------------------------------------
# Deletion
# --------------------------------------------------------------------------


def delete_document(doc_id: str) -> int:
    """Remove every vector belonging to a document, across all collections.

    Deletion must span collections: a document indexed under three document
    formats and two granularities has records in six places, and leaving any
    behind would let a deleted document keep appearing in search results.
    """
    removed = 0
    for level in (ABSTRACT_LEVEL, CHUNK_LEVEL):
        for setup_name in ("A", "B", "D"):  # one per distinct document format
            collection = get_collection(setup_name, level)
            try:
                existing = collection.get(where={"doc_id": doc_id}, include=[])
                ids = existing.get("ids", [])
                if ids:
                    collection.delete(ids=ids)
                    removed += len(ids)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Delete failed for %s in %s: %s", doc_id, collection.name, exc
                )
    return removed


def indexed_doc_ids(level: str = ABSTRACT_LEVEL) -> set[str]:
    """Document ids present in the canonical collection for a granularity."""
    records = fetch_all("D", level)
    return {r.doc_id for r in records}


def is_indexed(doc_id: str, level: str = ABSTRACT_LEVEL) -> bool:
    return doc_id in indexed_doc_ids(level)


def collection_stats() -> dict[str, Any]:
    """Counts per collection, for the Knowledge Base page."""
    stats: dict[str, Any] = {"collections": [], "total_records": 0}
    for info in list_collections():
        stats["collections"].append(info)
        stats["total_records"] += info["count"]
    return stats


def clear_all() -> None:
    """Delete every collection. Used by the Knowledge Base rebuild control."""
    client = get_client()
    for coll in client.list_collections():
        try:
            client.delete_collection(coll.name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not delete collection %s: %s", coll.name, exc)
