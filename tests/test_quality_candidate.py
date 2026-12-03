import json

from transcribe_quality_candidate import glossary_terms


def test_glossary_terms_are_unique(tmp_path) -> None:
    path = tmp_path / "glossary.json"
    path.write_text(
        json.dumps(
            {"entries": [{"canonical": "IA"}, {"canonical": "B2C"}, {"canonical": "IA"}]}
        ),
        encoding="utf-8",
    )
    assert glossary_terms(path) == ["IA", "B2C"]
