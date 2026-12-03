from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sherpa_onnx

from app.diarization.assignment import overlap_seconds
from app.diarization.embedding_clustering import embedding_for_window, normalized
from app.diarization.sherpa import load_mono_audio


THRESHOLDS = (0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 1.00)


def main() -> int:
    parser = argparse.ArgumentParser(description="Refina speakers com troca conservadora.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("segment_transcript", type=Path)
    parser.add_argument("segment_diarization", type=Path)
    parser.add_argument("word_chunk_transcript", type=Path)
    parser.add_argument("embedding_model", type=Path)
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    segments = json.loads(args.segment_transcript.read_text(encoding="utf-8"))["segments"]
    segment_labels = json.loads(args.segment_diarization.read_text(encoding="utf-8"))
    chunks = json.loads(args.word_chunk_transcript.read_text(encoding="utf-8"))["segments"]
    audio = load_mono_audio(args.audio)
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(args.embedding_model))
    )
    vectors, labels, weights = [], [], []
    for segment, label in zip(segments, segment_labels, strict=True):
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
    matrix, labels_array, weights_array = (
        np.vstack(vectors), np.asarray(labels), np.asarray(weights)
    )
    speakers = sorted(set(labels))
    centroids = np.vstack(
        [
            normalized(
                np.average(
                    matrix[labels_array == speaker],
                    axis=0,
                    weights=weights_array[labels_array == speaker],
                )
            )
            for speaker in speakers
        ]
    )
    candidates = []
    for index, chunk in enumerate(chunks):
        base_item = max(
            segment_labels,
            key=lambda item: overlap_seconds(
                float(chunk["start"]), float(chunk["end"]),
                float(item["start"]), float(item["end"]),
            ),
        )
        base = int(base_item["speaker"])
        vector = embedding_for_window(
            extractor, audio, float(chunk["start"]), float(chunk["end"])
        )
        similarities = vector @ centroids.T
        order = np.argsort(similarities)
        predicted = int(speakers[int(order[-1])])
        margin = float(similarities[order[-1]] - similarities[order[-2]])
        candidates.append((chunk, base, predicted, margin))
        if index % 50 == 0:
            print(f"Blocos: {index}/{len(chunks)}", flush=True)
    for threshold in THRESHOLDS:
        result = [
            {
                "start": chunk["start"],
                "end": chunk["end"],
                "speaker": predicted if predicted != base and margin >= threshold else base,
            }
            for chunk, base, predicted, margin in candidates
        ]
        suffix = f"{threshold:.2f}".replace(".", "_")
        output = args.output_prefix.with_name(f"{args.output_prefix.name}-{suffix}.json")
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        changed = sum(item["speaker"] != base for item, (_, base, _, _) in zip(result, candidates))
        print(f"{threshold:.2f}: {output.name} ({changed} trocas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
