from datetime import datetime

from app.documents.markdown import render_markdown, timestamp
from app.models import SpeakerTurn


def test_timestamp() -> None:
    assert timestamp(65.9) == "01:05"
    assert timestamp(3661) == "01:01:01"


def test_markdown_contains_speaker_and_metadata() -> None:
    turns = [SpeakerTurn(8, 12, 0, ["Bom dia."])]
    content = render_markdown(
        "Reunião", "00:27:11", turns, datetime(2026, 8, 19)
    )
    assert "# Reunião" in content
    assert "Speaker 1 - 00:08" in content
    assert "Bom dia." in content
