from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.diarization.word_chunks import build_word_chunks, flatten_words


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Subdivide segmentos longos sem cruzar fronteiras do Whisper."
    )
    parser.add_argument("words_json", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.words_json.read_text(encoding="utf-8"))
    chunks = []
    split_parents = 0
    for parent_index, segment in enumerate(payload["segments"]):
        words = flatten_words([segment])
        segment_chunks = build_word_chunks(
            words, max_duration=3.0, silence_gap=0.35, min_sentence_duration=0.9
        )
        if not segment_chunks:
            chunks.append(
                {
                    "start": segment["start"], "end": segment["end"],
                    "text": segment["text"], "words": [],
                    "parent_segment": parent_index,
                }
            )
            continue
        split_parents += len(segment_chunks) > 1
        chunks.extend(
            {
                "start": chunk.start,
                "end": chunk.end,
                "text": chunk.text,
                "words": [word.__dict__ for word in chunk.words],
                "parent_segment": parent_index,
            }
            for chunk in segment_chunks
        )
    result = {
        **{key: value for key, value in payload.items() if key != "segments"},
        "granularity": "segment_word_chunks",
        "segments": chunks,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Segmentos originais: {len(payload['segments'])}")
    print(f"Segmentos subdivididos: {split_parents}")
    print(f"Blocos finais: {len(chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
