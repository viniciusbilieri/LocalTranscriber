from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sherpa_onnx

from app.diarization.sherpa import TARGET_SAMPLE_RATE, load_mono_audio
from app.models import SpeakerSegment


def normalized(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def kmeans_cosine(
    embeddings: np.ndarray, weights: np.ndarray, clusters: int = 2, iterations: int = 50
) -> np.ndarray:
    mean = normalized(np.average(embeddings, axis=0, weights=weights))
    first = int(np.argmin(embeddings @ mean))
    centers = [embeddings[first]]
    while len(centers) < clusters:
        similarity = np.max(embeddings @ np.vstack(centers).T, axis=1)
        centers.append(embeddings[int(np.argmin(similarity))])
    centers_array = np.vstack(centers)
    labels = np.zeros(len(embeddings), dtype=np.int32)
    for _ in range(iterations):
        new_labels = np.argmax(embeddings @ centers_array.T, axis=1)
        if np.array_equal(labels, new_labels) and _:
            break
        labels = new_labels
        for cluster in range(clusters):
            members = labels == cluster
            if np.any(members):
                centers_array[cluster] = normalized(
                    np.average(embeddings[members], axis=0, weights=weights[members])
                )
    return labels


def embedding_for_window(
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
    audio: np.ndarray,
    start: float,
    end: float,
) -> np.ndarray:
    midpoint = (start + end) / 2
    window = min(8.0, max(2.5, end - start))
    left = max(0.0, midpoint - window / 2)
    right = min(len(audio) / TARGET_SAMPLE_RATE, midpoint + window / 2)
    samples = audio[int(left * TARGET_SAMPLE_RATE) : int(right * TARGET_SAMPLE_RATE)]
    stream = extractor.create_stream()
    stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
    stream.input_finished()
    if not extractor.is_ready(stream):
        padding = np.zeros(TARGET_SAMPLE_RATE * 3, dtype=np.float32)
        stream = extractor.create_stream()
        stream.accept_waveform(TARGET_SAMPLE_RATE, np.concatenate([samples, padding]))
        stream.input_finished()
    return normalized(np.asarray(extractor.compute(stream), dtype=np.float32))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("transcript_json", type=Path)
    parser.add_argument("embedding_model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.transcript_json.read_text(encoding="utf-8"))
    segments = payload["segments"]
    audio = load_mono_audio(args.audio)
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(args.embedding_model))
    )
    vectors: list[np.ndarray] = []
    for index, item in enumerate(segments):
        vectors.append(
            embedding_for_window(
                extractor, audio, float(item["start"]), float(item["end"])
            )
        )
        if index % 50 == 0:
            print(f"Embeddings: {index}/{len(segments)}", flush=True)
    matrix = np.vstack(vectors)
    weights = np.asarray(
        [max(0.5, float(item["end"]) - float(item["start"])) for item in segments]
    )
    labels = kmeans_cosine(matrix, weights)
    result = [
        SpeakerSegment(float(item["start"]), float(item["end"]), int(label))
        for item, label in zip(segments, labels, strict=True)
    ]
    args.output.write_text(
        json.dumps([asdict(item) for item in result], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for speaker in sorted(set(labels)):
        selected = labels == speaker
        print(
            f"Speaker {speaker}: {int(selected.sum())} segmentos, "
            f"{float(weights[selected].sum()):.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
