from app.postprocessing.cleaner_v2 import clean_segment, normalize_spacing


def test_only_capitalizes_start_of_turn() -> None:
    first, _ = clean_segment({"text": "bom dia", "words": []}, [], starts_turn=True)
    continuation, _ = clean_segment(
        {"text": "vamos começar", "words": []}, [], starts_turn=False
    )
    assert first["text"] == "Bom dia"
    assert continuation["text"] == "vamos começar"


def test_normalize_spacing_does_not_change_case() -> None:
    assert normalize_spacing("  vamos ,começar ") == "vamos, começar"
