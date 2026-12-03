from __future__ import annotations

import argparse
import json
from pathlib import Path

from ensemble_transcripts import flatten_words, normalized, word_stats, words_in_interval


def tokens(text: str) -> list[str]:
    return [token for token in (normalized(value) for value in text.split()) if token]


def comparable(primary: str, candidate: str, candidate_words: list[dict], start: float, end: float) -> bool:
    primary_tokens, candidate_tokens = tokens(primary), tokens(candidate)
    if len(primary_tokens) < 2 or len(candidate_tokens) < 2:
        return False
    ratio = len(candidate_tokens) / len(primary_tokens)
    if not 0.65 <= ratio <= 1.50:
        return False
    shared = set(primary_tokens) & set(candidate_tokens)
    overlap = len(shared) / max(1, min(len(set(primary_tokens)), len(set(candidate_tokens))))
    if overlap < 0.25:
        return False
    if not candidate_words or end <= start:
        return False
    covered = (
        float(candidate_words[-1]["end"]) - float(candidate_words[0]["start"])
    ) / (end - start)
    return covered >= 0.55


def main() -> int:
    parser = argparse.ArgumentParser(description="Ensemble ASR conservador.")
    parser.add_argument("primary_chunks", type=Path)
    parser.add_argument("fallback_words", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--margin", type=float, default=0.08)
    args = parser.parse_args()
    primary = json.loads(args.primary_chunks.read_text(encoding="utf-8"))
    fallback = json.loads(args.fallback_words.read_text(encoding="utf-8"))
    fallback_words = flatten_words(fallback)
    output_segments, audit = [], []
    for index, segment in enumerate(primary["segments"]):
        start, end = float(segment["start"]), float(segment["end"])
        primary_words = list(segment.get("words", []))
        candidate_words = words_in_interval(fallback_words, start, end)
        candidate_text = "".join(str(word.get("text", "")) for word in candidate_words).strip()
        primary_stats = word_stats(primary_words)
        candidate_stats = word_stats(candidate_words)
        use_fallback = bool(
            comparable(segment["text"], candidate_text, candidate_words, start, end)
            and candidate_stats["score"] >= primary_stats["score"] + args.margin
        )
        output_segments.append(
            {
                **segment,
                "text": candidate_text if use_fallback else segment["text"],
                "words": candidate_words if use_fallback else primary_words,
                "asr_source": "medium" if use_fallback else "large-v3-turbo",
            }
        )
        if use_fallback:
            audit.append(
                {
                    "segment": index, "start": start, "end": end,
                    "turbo_text": segment["text"], "medium_text": candidate_text,
                    "turbo_stats": primary_stats, "medium_stats": candidate_stats,
                }
            )
    result = {
        **primary,
        "ensemble": {
            "version": 2, "primary": "large-v3-turbo", "fallback": "medium",
            "margin": args.margin, "fallback_segments": len(audit),
        },
        "segments": output_segments,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Trocas conservadoras para medium: {len(audit)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
