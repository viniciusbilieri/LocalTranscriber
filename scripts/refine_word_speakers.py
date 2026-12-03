from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sherpa_onnx

from app.diarization.embedding_clustering import embedding_for_window, normalized
from app.diarization.sherpa import load_mono_audio


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classifica blocos de palavras usando perfis vocais estáveis."
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("segment_transcript", type=Path)
    parser.add_argument("segment_diarization", type=Path)
    parser.add_argument("word_chunk_transcript", type=Path)
    parser.add_argument("embedding_model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    segments = json.loads(args.segment_transcript.read_text(encoding="utf-8"))["segments"]
    segment_labels = json.loads(args.segment_diarization.read_text(encoding="utf-8"))
    chunks = json.loads(args.word_chunk_transcript.read_text(encoding="utf-8"))["segments"]
    if len(segments) != len(segment_labels):
        raise ValueError("Transcrição e speakers de referência têm tamanhos diferentes.")
    audio = load_mono_audio(args.audio)
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(args.embedding_model))
    )
    reference_vectors: list[np.ndarray] = []
    reference_speakers: list[int] = []
    reference_weights: list[float] = []
    for index, (segment, label) in enumerate(zip(segments, segment_labels, strict=True)):
        duration = float(segment["end"]) - float(segment["start"])
        if duration < 1.2:
            continue
        reference_vectors.append(
            embedding_for_window(
                extractor, audio, float(segment["start"]), float(segment["end"])
            )
        )
        reference_speakers.append(int(label["speaker"]))
        reference_weights.append(min(duration, 8.0))
        if index % 100 == 0:
            print(f"Perfis: {index}/{len(segments)}", flush=True)
    matrix = np.vstack(reference_vectors)
    labels = np.asarray(reference_speakers)
    weights = np.asarray(reference_weights)
    centroids = np.vstack(
        [
            normalized(np.average(matrix[labels == speaker], axis=0, weights=weights[labels == speaker]))
            for speaker in sorted(set(labels))
        ]
    )
    result = []
    counts: Counter[int] = Counter()
    durations: Counter[int] = Counter()
    for index, chunk in enumerate(chunks):
        vector = embedding_for_window(
            extractor, audio, float(chunk["start"]), float(chunk["end"])
        )
        speaker = int(np.argmax(vector @ centroids.T))
        result.append(
            {"start": chunk["start"], "end": chunk["end"], "speaker": speaker}
        )
        counts[speaker] += 1
        durations[speaker] += float(chunk["end"]) - float(chunk["start"])
        if index % 50 == 0:
            print(f"Blocos: {index}/{len(chunks)}", flush=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Blocos por speaker: {dict(counts)}")
    print(f"Duração por speaker: {dict(durations)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
