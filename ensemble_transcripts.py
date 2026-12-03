from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def normalized(value: str) -> str:
    return re.sub(r"[^\wÀ-ÿ]+", "", value.casefold())


def word_stats(words: list[dict]) -> dict[str, float]:
    probabilities = [
        float(word["probability"])
        for word in words
        if word.get("probability") is not None
    ]
    if not probabilities:
        return {"score": 0.0, "average": 0.0, "low_ratio": 1.0, "repeat_ratio": 0.0}
    tokens = [normalized(str(word.get("text", ""))) for word in words]
    tokens = [token for token in tokens if token]
    repeats = sum(a == b for a, b in zip(tokens, tokens[1:]))
    repeat_ratio = repeats / max(1, len(tokens) - 1)
    average = sum(probabilities) / len(probabilities)
    low_ratio = sum(value < 0.25 for value in probabilities) / len(probabilities)
    score = average - 0.35 * low_ratio - 0.25 * repeat_ratio
    return {
        "score": score,
        "average": average,
        "low_ratio": low_ratio,
        "repeat_ratio": repeat_ratio,
    }


def flatten_words(payload: dict) -> list[dict]:
    return [word for segment in payload["segments"] for word in segment.get("words", [])]


def words_in_interval(words: list[dict], start: float, end: float) -> list[dict]:
    return [
        word
        for word in words
        if word.get("start") is not None
        and word.get("end") is not None
        and start <= (float(word["start"]) + float(word["end"])) / 2 < end
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Combina hipóteses ASR por confiança.")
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
        primary_stats = word_stats(primary_words)
        candidate_stats = word_stats(candidate_words)
        candidate_text = "".join(str(word.get("text", "")) for word in candidate_words).strip()
        use_fallback = bool(
            candidate_text
            and candidate_stats["score"] >= primary_stats["score"] + args.margin
        )
        selected_words = candidate_words if use_fallback else primary_words
        selected_text = candidate_text if use_fallback else segment["text"]
        output_segments.append(
            {
                **segment,
                "text": selected_text,
                "words": selected_words,
                "asr_source": "medium" if use_fallback else "large-v3-turbo",
            }
        )
        if use_fallback:
            audit.append(
                {
                    "segment": index,
                    "start": start,
                    "end": end,
                    "turbo_text": segment["text"],
                    "medium_text": candidate_text,
                    "turbo_stats": primary_stats,
                    "medium_stats": candidate_stats,
                }
            )
    result = {
        **primary,
        "ensemble": {
            "primary": "large-v3-turbo",
            "fallback": "medium",
            "margin": args.margin,
            "fallback_segments": len(audit),
        },
        "segments": output_segments,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Seleções: {dict(Counter(s['asr_source'] for s in output_segments))}")
    print(f"Trocas para medium: {len(audit)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
