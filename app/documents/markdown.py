from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.models import SpeakerTurn


def timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def render_markdown(
    title: str,
    duration: str,
    turns: list[SpeakerTurn],
    created_at: datetime | None = None,
) -> str:
    created_at = created_at or datetime.now().astimezone()
    lines = [
        f"# {title}",
        "",
        f"**Data:** {created_at:%d/%m/%Y}",
        f"**Duração:** {duration}",
        "",
        "## Transcrição",
        "",
    ]
    for turn in turns:
        lines.extend(
            [
                f"### Speaker {turn.speaker + 1} - {timestamp(turn.start)}",
                "",
                turn.text,
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
