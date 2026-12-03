from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sherpa_onnx

from app.diarization.assignment import overlap_seconds
from app.diarization.embedding_clustering import embedding_for_window, normalized
from app.diarization.sherpa import load_mono_audio


def main() -> int:
    parser = argparse.ArgumentParser(description="Detecta trocas internas por alinhamento temporal.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("reference_transcript", type=Path)
    parser.add_argument("reference_diarization", type=Path)
    parser.add_argument("chunk_transcript", type=Path)
    parser.add_argument("embedding_model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--margin", type=float, default=0.08)
    args = parser.parse_args()
    reference_segments = json.loads(
        args.reference_transcript.read_text(encoding="utf-8")
    )["segments"]
    reference_labels = json.loads(args.reference_diarization.read_text(encoding="utf-8"))
    chunks = json.loads(args.chunk_transcript.read_text(encoding="utf-8"))["segments"]
    audio = load_mono_audio(args.audio)
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(args.embedding_model))
    )
    vectors, labels, weights = [], [], []
    for segment, label in zip(reference_segments, reference_labels, strict=True):
        duration = float(segment["end"]) - float(segment["start"])
        if duration < 1.2:
            continue
        vectors.append(
            embedding_for_window(
                extractor, audio, float(segment["start"]), float(segment["end"])
            )
        )
        labels.append(int(label["speaker"]))
        weights.append(min(duration, 8.0))
    matrix, label_array, weight_array = np.vstack(vectors), np.asarray(labels), np.asarray(weights)
    speakers = sorted(set(labels))
    centroids = np.vstack(
        [
            normalized(
                np.average(
                    matrix[label_array == speaker], axis=0,
                    weights=weight_array[label_array == speaker],
                )
            )
            for speaker in speakers
        ]
    )
    parent_counts = Counter(int(chunk["parent_segment"]) for chunk in chunks)
    result, changes = [], 0
    for index, chunk in enumerate(chunks):
        base_item = max(
            reference_labels,
            key=lambda item: overlap_seconds(
                float(chunk["start"]), float(chunk["end"]),
                float(item["start"]), float(item["end"]),
            ),
        )
        base = int(base_item["speaker"])
        speaker = base
        if parent_counts[int(chunk["parent_segment"])] > 1:
            vector = embedding_for_window(
                extractor, audio, float(chunk["start"]), float(chunk["end"])
            )
            similarities = vector @ centroids.T
            order = np.argsort(similarities)
            predicted = int(speakers[int(order[-1])])
            margin = float(similarities[order[-1]] - similarities[order[-2]])
            if predicted != base and margin >= args.margin:
                speaker = predicted
                changes += 1
        result.append({"start": chunk["start"], "end": chunk["end"], "speaker": speaker})
        if index % 100 == 0:
            print(f"Blocos: {index}/{len(chunks)}", flush=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Trocas internas aceitas: {changes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
