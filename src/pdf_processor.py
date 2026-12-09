"""PDF text extraction and structural parsing via PyMuPDF.

Extraction keeps page boundaries, because citations in the Research Copilot
must be able to name the page a passage came from. Section parsing is
heuristic and deliberately conservative: when a document does not follow the
expected structure, the parser reports what it could not find rather than
guessing, and the title falls back through several strategies.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

# Headings recognised in the demonstration corpus and in typical research PDFs.
SECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "abstract": re.compile(r"^\s*abstract\s*:?\s*$", re.IGNORECASE),
    "introduction": re.compile(r"^\s*(?:\d+\.?\s*)?introduction\s*:?\s*$", re.IGNORECASE),
    "objectives": re.compile(
        r"^\s*(?:\d+\.?\s*)?(?:research\s+)?objectives?\s*:?\s*$", re.IGNORECASE
    ),
    "methodology": re.compile(
        r"^\s*(?:\d+\.?\s*)?(?:methodology|methods|materials\s+and\s+methods)\s*:?\s*$",
        re.IGNORECASE,
    ),
    "findings": re.compile(
        r"^\s*(?:\d+\.?\s*)?(?:key\s+findings|findings|results)\s*:?\s*$", re.IGNORECASE
    ),
    "conclusion": re.compile(
        r"^\s*(?:\d+\.?\s*)?conclusions?\s*:?\s*$", re.IGNORECASE
    ),
    "keywords": re.compile(r"^\s*keywords?\s*:?\s*$", re.IGNORECASE),
}

# Lines belonging to page furniture rather than document content.
_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"SYNTHETIC DEMONSTRATION DOCUMENT", re.IGNORECASE),
    re.compile(r"^\s*Page\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"demonstration corpus\s*-\s*synthetic", re.IGNORECASE),
    re.compile(r"^\s*AgriSearch Intelligence\s*-", re.IGNORECASE),
)

_DOC_ID_PATTERN = re.compile(r"Document ID\s+([A-Z]+-\d+)", re.IGNORECASE)
_META_LINE_PATTERN = re.compile(
    r"Document ID\s+\S+.*?(?:Topic:|Abstract length:)", re.IGNORECASE
)


class PDFExtractionError(RuntimeError):
    """Raised when a PDF cannot be opened or yields no usable text."""


@dataclass
class PageText:
    page_number: int  # 1-indexed, as a reader would cite it
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


@dataclass
class ExtractedDocument:
    """A PDF reduced to text, pages and recognised sections."""

    source_path: Path
    title: str
    pages: list[PageText]
    sections: dict[str, str] = field(default_factory=dict)
    doc_id: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    missing_sections: list[str] = field(default_factory=list)
    is_synthetic: bool = False

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def word_count(self) -> int:
        return len(self.full_text.split())

    @property
    def abstract(self) -> str:
        return self.sections.get("abstract", "")

    @property
    def abstract_word_count(self) -> int:
        return len(self.abstract.split())

    @property
    def keywords(self) -> list[str]:
        raw = self.sections.get("keywords", "")
        return [k.strip() for k in raw.replace(";", ",").split(",") if k.strip()]

    def page_for_offset(self, char_offset: int) -> int:
        """Map a character offset in ``full_text`` back to a page number."""
        running = 0
        for page in self.pages:
            running += len(page.text) + 2  # the "\n\n" join
            if char_offset < running:
                return page.page_number
        return self.pages[-1].page_number if self.pages else 1


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


def _strip_noise(text: str) -> str:
    kept = [
        line
        for line in text.splitlines()
        if not any(p.search(line) for p in _NOISE_PATTERNS)
    ]
    return "\n".join(kept)


def _clean(text: str) -> str:
    """Repair hyphenation and collapse whitespace without losing paragraphs."""
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(path: str | Path) -> ExtractedDocument:
    """Extract text, pages and sections from a PDF.

    Raises ``PDFExtractionError`` for unreadable files or image-only PDFs that
    produce no text layer.
    """
    path = Path(path)
    if not path.exists():
        raise PDFExtractionError(f"File not found: {path}")

    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # noqa: BLE001 - surface any PyMuPDF failure uniformly
        raise PDFExtractionError(f"Could not open {path.name}: {exc}") from exc

    try:
        raw_metadata = doc.metadata or {}
        pages: list[PageText] = []
        synthetic = False

        for index, page in enumerate(doc, start=1):
            raw = page.get_text("text") or ""
            if "SYNTHETIC DEMONSTRATION DOCUMENT" in raw:
                synthetic = True
            cleaned = _clean(_strip_noise(raw))
            if cleaned:
                pages.append(PageText(page_number=index, text=cleaned))
    finally:
        doc.close()

    if not pages:
        raise PDFExtractionError(
            f"No extractable text in {path.name}. The file may be image-only; "
            "OCR would be required and is out of scope for this application."
        )

    full = "\n\n".join(p.text for p in pages)
    doc_id_match = _DOC_ID_PATTERN.search(full)

    title = _derive_title(pages[0].text, raw_metadata, path)
    sections, missing = _parse_sections(full)

    metadata = {
        k: str(v)
        for k, v in raw_metadata.items()
        if v and k in {"title", "author", "subject", "creator"}
    }

    return ExtractedDocument(
        source_path=path,
        title=title,
        pages=pages,
        sections=sections,
        doc_id=doc_id_match.group(1).upper() if doc_id_match else None,
        metadata=metadata,
        missing_sections=missing,
        is_synthetic=synthetic,
    )


def _derive_title(first_page: str, metadata: dict, path: Path) -> str:
    """Find the document title, preferring embedded metadata.

    Setup D prepends the title to every passage, so a wrong title degrades
    retrieval quality directly. The fallback chain is ordered by reliability.
    """
    meta_title = (metadata.get("title") or "").strip()
    if meta_title and len(meta_title) > 4 and not meta_title.lower().endswith(".pdf"):
        return meta_title

    for line in first_page.splitlines():
        candidate = line.strip()
        if not candidate or len(candidate) < 8:
            continue
        if _META_LINE_PATTERN.search(candidate):
            continue
        if SECTION_PATTERNS["abstract"].match(candidate):
            continue
        if candidate.lower().startswith(("document id", "topic:", "abstract length")):
            continue
        return candidate.rstrip(".")

    # Last resort: the filename, de-slugged.
    stem = re.sub(r"^[A-Z]+-\d+_", "", path.stem)
    return stem.replace("_", " ").title()


def _parse_sections(text: str) -> tuple[dict[str, str], list[str]]:
    """Split text into named sections using heading heuristics."""
    lines = text.splitlines()
    sections: dict[str, list[str]] = {}
    current: str | None = None

    for line in lines:
        stripped = line.strip()
        matched = None
        if stripped and len(stripped) < 60:
            for name, pattern in SECTION_PATTERNS.items():
                if pattern.match(stripped):
                    matched = name
                    break
        if matched:
            current = matched
            sections.setdefault(current, [])
            continue
        if current and stripped:
            sections[current].append(stripped)

    parsed = {name: _clean(" ".join(body)) for name, body in sections.items() if body}
    missing = [name for name in SECTION_PATTERNS if name not in parsed]
    return parsed, missing


# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------


def compute_file_hash(path: str | Path, chunk_size: int = 1 << 16) -> str:
    """SHA-256 of file bytes, used to detect duplicate uploads."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def stable_doc_id(extracted: ExtractedDocument) -> str:
    """A stable identifier for a document.

    Prefers an explicit in-document ID so a regenerated corpus keeps the same
    identifiers; otherwise derives one from the file content hash.
    """
    if extracted.doc_id:
        return extracted.doc_id
    digest = compute_file_hash(extracted.source_path)[:10]
    return f"DOC-{digest.upper()}"
