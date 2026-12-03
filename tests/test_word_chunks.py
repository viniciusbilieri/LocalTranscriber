from app.diarization.word_chunks import TimedWord, build_word_chunks, flatten_words


def test_flatten_words_accepts_text_field() -> None:
    words = flatten_words(
        [{"words": [{"start": 0, "end": 0.4, "text": " Olá", "probability": 0.9}]}]
    )
    assert words[0].text == " Olá"


def test_chunks_split_on_sentence_and_preserve_spacing() -> None:
    words = [
        TimedWord(0, 0.5, " Olá"),
        TimedWord(0.5, 1.3, ", tudo"),
        TimedWord(1.3, 2.0, " bem?"),
        TimedWord(2.1, 2.5, " Sim."),
    ]
    chunks = build_word_chunks(words)
    assert len(chunks) == 2
    assert chunks[0].text == "Olá, tudo bem?"
    assert chunks[1].text == "Sim."


def test_chunks_split_on_silence() -> None:
    words = [TimedWord(0, 1, " Primeiro"), TimedWord(2, 3, " Segundo")]
    chunks = build_word_chunks(words)
    assert [chunk.text for chunk in chunks] == ["Primeiro", "Segundo"]
