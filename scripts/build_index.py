"""Build the vector index for the demonstration corpus.

Usage:
    python scripts/build_index.py            # index anything new or changed
    python scripts/build_index.py --force    # re-index everything
    python scripts/build_index.py --reset    # wipe collections first
    python scripts/build_index.py --health   # report index consistency only
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src import indexing_pipeline as pipeline
from src import vector_store as vs

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
logger = logging.getLogger("build_index")


def report_health() -> int:
    health = pipeline.index_health()
    print()
    print(f"  registered documents : {health['registered']}")
    print(f"  documents with vectors: {health['stored']}")
    print(f"  healthy               : {health['healthy']}")
    if health["missing_vectors"]:
        print(f"  MISSING VECTORS       : {', '.join(health['missing_vectors'])}")
    if health["orphan_vectors"]:
        print(f"  ORPHAN VECTORS        : {', '.join(health['orphan_vectors'])}")
    print()
    print("  collections:")
    for coll in health["collections"]["collections"]:
        print(f"    {coll['name']:34} {coll['count']:5} records")
    print(f"  total records: {health['collections']['total_records']}")
    print()
    return 0 if health["healthy"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the AgriSearch vector index.")
    parser.add_argument("--force", action="store_true", help="Re-index unchanged documents.")
    parser.add_argument("--reset", action="store_true", help="Delete all collections first.")
    parser.add_argument("--health", action="store_true", help="Report index health and exit.")
    args = parser.parse_args()

    if args.health:
        return report_health()

    if args.reset:
        logger.info("Clearing all collections.")
        vs.clear_all()
        if pipeline.REGISTRY_PATH.exists():
            pipeline.REGISTRY_PATH.unlink()

    pdfs = pipeline.discover_corpus_pdfs()
    if not pdfs:
        logger.error(
            "No PDFs found under %s. Run scripts/generate_corpus_pdfs.py first.",
            settings.DATA_DIR,
        )
        return 1

    logger.info("Found %d PDFs.", len(pdfs))
    logger.info("Embedding model: %s", settings.EMBEDDING_MODEL)
    logger.info(
        "Each document is embedded under %d document formats (A, B/C, D).",
        len(pipeline.DOCUMENT_FORMAT_REPRESENTATIVES),
    )

    started = time.time()

    def show(name: str, fraction: float) -> None:
        logger.info("[%3.0f%%] %s", fraction * 100, name)

    result = pipeline.index_corpus(pdfs, force=args.force, progress=show)
    elapsed = time.time() - started

    print()
    print(f"  indexed : {len(result['indexed'])}")
    print(f"  skipped : {len(result['skipped'])} (already current)")
    print(f"  failed  : {len(result['failures'])}")
    for name, error in result["failures"]:
        print(f"      {name}: {error}")
    print(f"  elapsed : {elapsed:.1f}s")

    return report_health()


if __name__ == "__main__":
    raise SystemExit(main())
