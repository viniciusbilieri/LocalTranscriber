from __future__ import annotations

import re
from dataclasses import dataclass


TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class Change:
    rule: str
    before: str
    after: str


def normalized_word(value: str) -> str:
    match = TOKEN_RE.search(value.casefold())
    return match.group(0) if match else ""


def remove_repeated_words(words: list[dict]) -> tuple[list[dict], bool]:
    if not words:
        return words, False
    tokens = [normalized_word(str(word.get("text", ""))) for word in words]
    keep = [True] * len(words)
    changed = False

    index = 0
    while index < len(tokens):
        end = index + 1
        while end < len(tokens) and tokens[end] and tokens[end] == tokens[index]:
            end += 1
        if end - index >= 3:
            for duplicate in range(index + 1, end):
                keep[duplicate] = False
            changed = True
        index = end

    active = [i for i, value in enumerate(keep) if value and tokens[i]]
    position = 0
    while position < len(active):
        removed = False
        for size in range(min(8, position, len(active) - position), 1, -1):
            previous = active[position - size : position]
            current = active[position : position + size]
            if [tokens[i] for i in previous] == [tokens[i] for i in current]:
                for item in current:
                    keep[item] = False
                del active[position : position + size]
                changed = removed = True
                break
        if not removed:
            position += 1
    return [word for word, selected in zip(words, keep, strict=True) if selected], changed


def join_words(words: list[dict], fallback: str) -> str:
    if not words:
        return fallback
    return "".join(str(word.get("text", "")) for word in words).strip()


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;:!?])(?=[^\s,;:!?])", r"\1 ", text)
    match = re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", text)
    if match:
        index = match.start()
        text = text[:index] + text[index].upper() + text[index + 1 :]
    return text


def apply_glossary(text: str, entries: list[dict]) -> tuple[str, list[Change]]:
    changes: list[Change] = []
    for entry in entries:
        canonical = str(entry["canonical"])
        for alias in entry.get("aliases", []):
            pattern = re.compile(rf"(?<!\w){re.escape(str(alias))}(?!\w)", re.IGNORECASE)
            if pattern.search(text):
                before = text
                text = pattern.sub(canonical, text)
                if text != before:
                    changes.append(Change("glossary", before, text))
    return text, changes


def clean_segment(segment: dict, glossary: list[dict]) -> tuple[dict, list[Change]]:
    original = str(segment.get("text", "")).strip()
    words = list(segment.get("words", []))
    filtered, repeated = remove_repeated_words(words)
    text = join_words(filtered, original)
    changes: list[Change] = []
    if repeated and text != original:
        changes.append(Change("repeated_words", original, text))
    normalized = normalize_text(text)
    if normalized != text:
        changes.append(Change("typography", text, normalized))
    cleaned, glossary_changes = apply_glossary(normalized, glossary)
    changes.extend(glossary_changes)
    result = {**segment, "original_text": original, "text": cleaned}
    return result, changes
