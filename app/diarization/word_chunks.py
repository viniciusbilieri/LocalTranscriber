from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TimedWord:
    start: float
    end: float
    text: str
    probability: float = 1.0


@dataclass
class WordChunk:
    start: float
    end: float
    words: list[TimedWord] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(word.text for word in self.words).strip()


def flatten_words(segments: list[dict]) -> list[TimedWord]:
    return [
        TimedWord(
            start=float(word["start"]),
            end=float(word["end"]),
            text=word.get("text", word.get("word", "")),
            probability=float(word.get("probability", 1.0)),
        )
        for segment in segments
        for word in segment.get("words", [])
        if word.get("start") is not None and word.get("end") is not None
    ]


def build_word_chunks(
    words: list[TimedWord],
    max_duration: float = 4.0,
    silence_gap: float = 0.45,
    min_sentence_duration: float = 1.2,
) -> list[WordChunk]:
    chunks: list[WordChunk] = []
    current: WordChunk | None = None
    for word in words:
        if current is None:
            current = WordChunk(word.start, word.end, [word])
            continue
        gap = word.start - current.end
        duration = current.end - current.start
        if gap >= silence_gap and duration >= 0.8:
            chunks.append(current)
            current = WordChunk(word.start, word.end, [word])
        else:
            current.words.append(word)
            current.end = word.end
        duration = current.end - current.start
        ends_sentence = word.text.rstrip().endswith((".", "?", "!"))
        if duration >= max_duration or (ends_sentence and duration >= min_sentence_duration):
            chunks.append(current)
            current = None
    if current is not None:
        chunks.append(current)
    return [chunk for chunk in chunks if chunk.text]
