from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from app.documents.markdown import timestamp
from app.models import SpeakerTurn


NAVY = colors.HexColor("#172554")
BLUE = colors.HexColor("#2563EB")
MUTED = colors.HexColor("#64748B")
LIGHT = colors.HexColor("#E2E8F0")
SPEAKER_COLORS = [BLUE, colors.HexColor("#7C3AED"), colors.HexColor("#059669")]


def _page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LIGHT)
    canvas.line(22 * mm, 16 * mm, A4[0] - 22 * mm, 16 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(22 * mm, 10 * mm, "Local Transcriber")
    canvas.drawRightString(A4[0] - 22 * mm, 10 * mm, f"{doc.page}")
    canvas.restoreState()


def write_pdf(
    path: Path,
    title: str,
    duration: str,
    turns: list[SpeakerTurn],
    created_at: datetime | None = None,
) -> None:
    created_at = created_at or datetime.now().astimezone()
    path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=20 * mm,
        bottomMargin=23 * mm,
        title=title,
        author="Local Transcriber",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MeetingTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=24, leading=29, textColor=NAVY, alignment=TA_CENTER, spaceAfter=8 * mm
    )
    metadata_style = ParagraphStyle(
        "Metadata", parent=styles["BodyText"], fontSize=10, leading=15,
        textColor=MUTED, alignment=TA_CENTER, spaceAfter=12 * mm
    )
    heading_style = ParagraphStyle(
        "Section", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=16, leading=20, textColor=NAVY, spaceAfter=7 * mm
    )
    turn_style = ParagraphStyle(
        "Turn", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=10.5, leading=15, textColor=colors.HexColor("#1E293B"),
        spaceAfter=5 * mm, allowWidows=0, allowOrphans=0
    )
    label_style = ParagraphStyle(
        "Speaker", parent=styles["Heading3"], fontName="Helvetica-Bold",
        fontSize=10, leading=13, spaceBefore=2 * mm, spaceAfter=1.5 * mm
    )

    story = [
        Spacer(1, 12 * mm),
        Paragraph(escape(title), title_style),
        Paragraph(
            f"{created_at:%d/%m/%Y} &nbsp;&nbsp;|&nbsp;&nbsp; Duração: {escape(duration)}",
            metadata_style,
        ),
        Paragraph("Transcrição", heading_style),
    ]
    for turn in turns:
        label_style.textColor = SPEAKER_COLORS[turn.speaker % len(SPEAKER_COLORS)]
        story.append(
            Paragraph(
                f"Speaker {turn.speaker + 1} &nbsp; <font color='#64748B'>{timestamp(turn.start)}</font>",
                label_style,
            )
        )
        story.append(Paragraph(escape(turn.text), turn_style))

    document.build(story, onFirstPage=_page, onLaterPages=_page)
