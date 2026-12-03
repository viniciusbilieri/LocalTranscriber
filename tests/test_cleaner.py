from app.postprocessing.cleaner import apply_glossary, clean_segment, normalize_text, remove_repeated_words


def words(*values: str) -> list[dict]:
    return [{"text": f" {value}"} for value in values]


def test_removes_three_consecutive_words_but_keeps_two() -> None:
    filtered, changed = remove_repeated_words(words("vai", "vai", "vai", "agora"))
    assert changed
    assert [item["text"].strip() for item in filtered] == ["vai", "agora"]
    filtered, changed = remove_repeated_words(words("não", "não", "vou"))
    assert not changed
    assert len(filtered) == 3


def test_removes_repeated_phrase() -> None:
    filtered, changed = remove_repeated_words(
        words("eu", "fico", "com", "o", "tempo", "eu", "fico", "com", "o", "tempo")
    )
    assert changed
    assert " ".join(item["text"].strip() for item in filtered) == "eu fico com o tempo"


def test_glossary_is_explicit_and_audited() -> None:
    result, changes = apply_glossary(
        "pensar em algum bitucir", [{"canonical": "B2C", "aliases": ["bitucir"]}]
    )
    assert result == "pensar em algum B2C"
    assert changes[0].rule == "glossary"


def test_clean_segment_preserves_original() -> None:
    segment, changes = clean_segment(
        {"text": "oi oi oi", "words": words("oi", "oi", "oi")}, []
    )
    assert segment["original_text"] == "oi oi oi"
    assert segment["text"] == "Oi"
    assert changes


def test_normalize_typography() -> None:
    assert normalize_text("  olá ,tudo bem? ") == "Olá, tudo bem?"
