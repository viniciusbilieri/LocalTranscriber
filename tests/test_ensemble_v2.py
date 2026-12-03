from ensemble_transcripts_v2 import comparable


def timed_words(*values: str) -> list[dict]:
    return [
        {"text": value, "start": index, "end": index + 1}
        for index, value in enumerate(values)
    ]


def test_rejects_unrelated_fragment() -> None:
    assert not comparable("Entendi", "vida tá", timed_words("vida", "tá"), 0, 2)


def test_accepts_similar_complete_hypothesis() -> None:
    assert comparable(
        "eu estou muito intimisto",
        "eu estou muito otimista",
        timed_words("eu", "estou", "muito", "otimista"),
        0,
        4,
    )
