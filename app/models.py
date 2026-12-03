from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class SpeakerSegment:
    start: float
    end: float
    speaker: int


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: int
    texts: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.texts).strip()
