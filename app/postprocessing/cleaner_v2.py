from __future__ import annotations

import re

from app.postprocessing.cleaner import Change, apply_glossary, join_words, remove_repeated_words


def normalize_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return re.sub(r"([,;:!?])(?=[^\s,;:!?])", r"\1 ", text)


def capitalize_first(text: str) -> str:
    match = re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", text)
    if not match:
        return text
    index = match.start()
    return text[:index] + text[index].upper() + text[index + 1 :]


def clean_segment(
    segment: dict,
    glossary: list[dict],
    starts_turn: bool,
) -> tuple[dict, list[Change]]:
    original = str(segment.get("text", "")).strip()
    words = list(segment.get("words", []))
    filtered, repeated = remove_repeated_words(words)
    text = join_words(filtered, original)
    changes: list[Change] = []
    if repeated and text != original:
        changes.append(Change("repeated_words", original, text))
    spaced = normalize_spacing(text)
    if spaced != text:
        changes.append(Change("spacing", text, spaced))
    text = capitalize_first(spaced) if starts_turn else spaced
    if text != spaced:
        changes.append(Change("turn_capitalization", spaced, text))
    cleaned, glossary_changes = apply_glossary(text, glossary)
    changes.extend(glossary_changes)
    return {**segment, "original_text": original, "text": cleaned}, changes
