"""Generate the 100 synthetic demonstration research PDFs.

Every page carries a visible banner marking the document synthetic, as required
by the project's document-authenticity rule. No real authors, institutions,
journals or DOIs are produced.

Usage:
    python scripts/generate_corpus_pdfs.py [--force]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    ListFlowable,
    ListItem,
    PageTemplate,
    Paragraph,
    Spacer,
)

from config import settings
from src import corpus_spec
from src.corpus_spec import ResearchDocument

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger("generate_corpus_pdfs")

BANNER_BG = HexColor("#FEF3C7")
BANNER_FG = HexColor("#92400E")
ACCENT = HexColor("#1E3A8A")
MUTED = HexColor("#64748B")
RULE = HexColor("#CBD5E1")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DocTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=ACCENT,
            alignment=0,
            spaceAfter=2,
        ),
        "meta": ParagraphStyle(
            "Meta",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=MUTED,
            spaceAfter=10,
        ),
        "heading": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=ACCENT,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.4,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "listitem": ParagraphStyle(
            "ListItemBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.2,
            alignment=TA_JUSTIFY,
            spaceAfter=2,
        ),
        "keywords": ParagraphStyle(
            "Keywords",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=12.6,
            textColor=MUTED,
            spaceAfter=4,
        ),
        "notice": ParagraphStyle(
            "Notice",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.6,
            textColor=BANNER_FG,
            alignment=TA_JUSTIFY,
        ),
    }


def _draw_page_furniture(canvas, doc) -> None:
    """Synthetic-document banner on every page, plus footer."""
    canvas.saveState()
    width, height = A4

    # Top banner
    banner_h = 13 * mm
    canvas.setFillColor(BANNER_BG)
    canvas.rect(0, height - banner_h, width, banner_h, stroke=0, fill=1)
    canvas.setFillColor(BANNER_FG)
    canvas.setFont("Helvetica-Bold", 8.6)
    canvas.drawCentredString(
        width / 2.0, height - banner_h + 4.6 * mm, corpus_spec.SYNTHETIC_BANNER
    )

    # Footer
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 7.4)
    canvas.drawString(
        18 * mm,
        10 * mm,
        f"{settings.APP_NAME} - demonstration corpus - synthetic, not peer reviewed",
    )
    canvas.drawRightString(width - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(doc_spec: ResearchDocument, out_path: Path) -> None:
    st = _styles()
    width, height = A4

    template = BaseDocTemplate(
        str(out_path),
        pagesize=A4,
        title=doc_spec.title,
        author="AgriSearch Intelligence (synthetic corpus generator)",
        subject=f"Synthetic demonstration document - {settings.topic_label(doc_spec.topic)}",
        creator=settings.APP_NAME,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=19 * mm,
        bottomMargin=18 * mm,
    )
    frame = Frame(
        template.leftMargin,
        template.bottomMargin,
        width - template.leftMargin - template.rightMargin,
        height - template.topMargin - template.bottomMargin,
        id="main",
    )
    template.addPageTemplates(
        [PageTemplate(id="std", frames=[frame], onPage=_draw_page_furniture)]
    )

    flow: list = []
    flow.append(Paragraph(doc_spec.title, st["title"]))
    flow.append(
        Paragraph(
            f"Document ID {doc_spec.doc_id} &nbsp;|&nbsp; "
            f"Topic: {settings.topic_label(doc_spec.topic)} &nbsp;|&nbsp; "
            f"Abstract length: {doc_spec.abstract_word_count} words",
            st["meta"],
        )
    )

    # Only the abstract and keywords are guaranteed. The 15 original
    # documents also carry Introduction through Conclusion; the remaining 85
    # are abstract-only, which is the retrieval unit the problem statement
    # describes. Empty sections are omitted rather than rendered as blank
    # headings, so extraction never records a section that has no content.
    flow.append(Paragraph("Abstract", st["heading"]))
    flow.append(Paragraph(doc_spec.abstract, st["body"]))

    if doc_spec.introduction:
        flow.append(Paragraph("Introduction", st["heading"]))
        flow.append(Paragraph(doc_spec.introduction, st["body"]))

    if doc_spec.objectives:
        flow.append(Paragraph("Research Objectives", st["heading"]))
        flow.append(
            ListFlowable(
                [
                    ListItem(Paragraph(o, st["listitem"]), leftIndent=12)
                    for o in doc_spec.objectives
                ],
                bulletType="1",
                bulletFontSize=9,
                leftIndent=14,
            )
        )

    if doc_spec.methodology:
        flow.append(Paragraph("Methodology", st["heading"]))
        flow.append(Paragraph(doc_spec.methodology, st["body"]))

    if doc_spec.findings:
        flow.append(Paragraph("Key Findings", st["heading"]))
        flow.append(
            ListFlowable(
                [
                    ListItem(Paragraph(f, st["listitem"]), leftIndent=12)
                    for f in doc_spec.findings
                ],
                bulletType="1",
                bulletFontSize=9,
                leftIndent=14,
            )
        )

    if doc_spec.conclusion:
        flow.append(Paragraph("Conclusion", st["heading"]))
        flow.append(Paragraph(doc_spec.conclusion, st["body"]))

    flow.append(Paragraph("Keywords", st["heading"]))
    flow.append(Paragraph(", ".join(doc_spec.keywords), st["keywords"]))

    flow.append(Spacer(1, 7 * mm))
    flow.append(Paragraph("Document authenticity notice", st["heading"]))
    flow.append(Paragraph(corpus_spec.SYNTHETIC_NOTICE, st["notice"]))

    template.build(flow)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic demonstration PDFs.")
    parser.add_argument(
        "--force", action="store_true", help="Regenerate PDFs that already exist."
    )
    args = parser.parse_args()

    # Refuse to generate from a corpus that has drifted out of specification:
    # experiments run on the wrong corpus are worse than no experiments.
    problems = corpus_spec.validate_corpus()
    if problems:
        for problem in problems:
            logger.error("corpus specification: %s", problem)
        logger.error("%d problem(s) found; nothing generated.", len(problems))
        return 1

    manifest: list[dict] = []
    written = skipped = 0

    for spec in corpus_spec.DOCUMENTS:
        topic = settings.TOPIC_BY_KEY[spec.topic]
        out_dir = settings.DATA_DIR / topic.folder
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / spec.pdf_filename

        if out_path.exists() and not args.force:
            logger.info("skip (exists)  %s", out_path.relative_to(settings.PROJECT_ROOT))
            skipped += 1
        else:
            build_pdf(spec, out_path)
            logger.info("wrote          %s", out_path.relative_to(settings.PROJECT_ROOT))
            written += 1

        manifest.append(
            {
                "doc_id": spec.doc_id,
                "title": spec.title,
                "topic": spec.topic,
                "topic_label": topic.label,
                "relative_path": str(out_path.relative_to(settings.PROJECT_ROOT)),
                "abstract_word_count": spec.abstract_word_count,
                "intended_length_band": spec.intended_length_band,
                "keywords": list(spec.keywords),
                "has_full_sections": spec.has_full_sections,
                "evaluation_corpus": True,
                "synthetic": True,
            }
        )

    settings.CORPUS_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    settings.CORPUS_MANIFEST_PATH.write_text(
        json.dumps(
            {
                "generator": "scripts/generate_corpus_pdfs.py",
                "authenticity": corpus_spec.SYNTHETIC_BANNER,
                "notice": corpus_spec.SYNTHETIC_NOTICE,
                "document_count": len(manifest),
                "abstract_length_summary": corpus_spec.abstract_length_summary(),
                "band_distribution": corpus_spec.band_distribution(),
                "band_distribution_by_topic": corpus_spec.band_distribution_by_topic(),
                "length_bands": {
                    band: list(bounds)
                    for band, bounds in corpus_spec.LENGTH_BANDS.items()
                },
                "documents": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("")
    logger.info("%d written, %d skipped", written, skipped)
    logger.info("manifest -> %s", settings.CORPUS_MANIFEST_PATH.relative_to(settings.PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
