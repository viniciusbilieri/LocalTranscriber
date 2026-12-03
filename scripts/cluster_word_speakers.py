from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sherpa_onnx

from app.diarization.embedding_clustering import embedding_for_window, kmeans_cosine
from app.diarization.sherpa import load_mono_audio
from app.diarization.word_chunks import build_word_chunks, flatten_words


def main() -> int:
    parser = argparse.ArgumentParser(description="Agrupa palavras por interlocutor.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("words_json", type=Path)
    parser.add_argument("embedding_model", type=Path)
    parser.add_argument("output_transcript", type=Path)
    parser.add_argument("output_diarization", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.words_json.read_text(encoding="utf-8"))
    words = flatten_words(payload["segments"])
    chunks = build_word_chunks(words)
    if len(chunks) < 2:
        raise ValueError("Poucos blocos de palavras para identificar interlocutores.")
    print(f"Palavras: {len(words)}")
    print(f"Blocos:   {len(chunks)}")
    audio = load_mono_audio(args.audio)
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(args.embedding_model))
    )
    vectors = []
    for index, chunk in enumerate(chunks):
        vectors.append(embedding_for_window(extractor, audio, chunk.start, chunk.end))
        if index % 50 == 0:
            print(f"Embeddings: {index}/{len(chunks)}", flush=True)
    weights = np.asarray([max(0.5, chunk.end - chunk.start) for chunk in chunks])
    labels = kmeans_cosine(np.vstack(vectors), weights)
    transcript_payload = {
        **{key: value for key, value in payload.items() if key != "segments"},
        "granularity": "word_chunks",
        "segments": [
            {
                "start": chunk.start,
                "end": chunk.end,
                "text": chunk.text,
                "words": [word.__dict__ for word in chunk.words],
            }
            for chunk in chunks
        ],
    }
    diarization_payload = [
        {"start": chunk.start, "end": chunk.end, "speaker": int(label)}
        for chunk, label in zip(chunks, labels, strict=True)
    ]
    args.output_transcript.write_text(
        json.dumps(transcript_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    args.output_diarization.write_text(
        json.dumps(diarization_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    counts = Counter(int(label) for label in labels)
    for speaker in sorted(counts):
        selected = labels == speaker
        print(
            f"Speaker {speaker}: {counts[speaker]} blocos, "
            f"{float(weights[selected].sum()):.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
