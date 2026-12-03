from ensemble_transcripts import word_stats, words_in_interval


def test_score_penalizes_low_confidence_and_repetition() -> None:
    good = word_stats([{"text": " bom", "probability": 0.9}, {"text": " dia", "probability": 0.8}])
    bad = word_stats([{"text": " vai", "probability": 0.2}, {"text": " vai", "probability": 0.2}])
    assert good["score"] > bad["score"]


def test_words_in_interval_uses_midpoint() -> None:
    words = [
        {"start": 0.0, "end": 1.0, "text": "a"},
        {"start": 1.0, "end": 2.0, "text": "b"},
    ]
    assert [word["text"] for word in words_in_interval(words, 0.5, 1.5)] == ["a"]
