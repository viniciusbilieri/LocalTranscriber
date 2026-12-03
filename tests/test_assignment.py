from app.diarization.assignment import build_turns, overlap_seconds, speaker_for_segment
from app.models import SpeakerSegment, TranscriptSegment


def test_overlap_seconds() -> None:
    assert overlap_seconds(0, 5, 3, 8) == 2
    assert overlap_seconds(0, 2, 3, 4) == 0


def test_assigns_speaker_with_greatest_overlap() -> None:
    transcript = TranscriptSegment(1, 5, "Olá")
    speakers = [SpeakerSegment(0, 2, 0), SpeakerSegment(2, 6, 1)]
    assert speaker_for_segment(transcript, speakers) == 1


def test_merges_adjacent_segments_from_same_speaker() -> None:
    transcript = [
        TranscriptSegment(0, 2, "Olá."),
        TranscriptSegment(2.5, 4, "Tudo bem?"),
        TranscriptSegment(4, 6, "Sim."),
    ]
    speakers = [SpeakerSegment(0, 4, 0), SpeakerSegment(4, 6, 1)]
    turns = build_turns(transcript, speakers)
    assert len(turns) == 2
    assert turns[0].text == "Olá. Tudo bem?"
    assert turns[1].speaker == 1
