from __future__ import annotations

from app.models import SpeakerSegment, SpeakerTurn, TranscriptSegment


def overlap_seconds(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def speaker_for_segment(
    segment: TranscriptSegment, diarization: list[SpeakerSegment]
) -> int:
    scores: dict[int, float] = {}
    for item in diarization:
        overlap = overlap_seconds(segment.start, segment.end, item.start, item.end)
        if overlap:
            scores[item.speaker] = scores.get(item.speaker, 0.0) + overlap
    if scores:
        return max(scores, key=scores.get)

    midpoint = (segment.start + segment.end) / 2
    nearest = min(
        diarization,
        key=lambda item: min(abs(midpoint - item.start), abs(midpoint - item.end)),
        default=None,
    )
    return nearest.speaker if nearest else 0


def build_turns(
    transcript: list[TranscriptSegment],
    diarization: list[SpeakerSegment],
    merge_gap_seconds: float = 1.5,
) -> list[SpeakerTurn]:
    turns: list[SpeakerTurn] = []
    for segment in transcript:
        speaker = speaker_for_segment(segment, diarization)
        if (
            turns
            and turns[-1].speaker == speaker
            and segment.start - turns[-1].end <= merge_gap_seconds
        ):
            turns[-1].end = segment.end
            turns[-1].texts.append(segment.text.strip())
        else:
            turns.append(
                SpeakerTurn(
                    start=segment.start,
                    end=segment.end,
                    speaker=speaker,
                    texts=[segment.text.strip()],
                )
            )
    return turns
