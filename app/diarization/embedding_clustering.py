from __future__ import annotations

import numpy as np
import sherpa_onnx

from app.diarization.sherpa import TARGET_SAMPLE_RATE


def normalized(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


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
        stream = extractor.create_stream()
        stream.accept_waveform(
            TARGET_SAMPLE_RATE,
            np.concatenate([samples, np.zeros(TARGET_SAMPLE_RATE * 3, dtype=np.float32)]),
        )
        stream.input_finished()
    return normalized(np.asarray(extractor.compute(stream), dtype=np.float32))


def kmeans_cosine(
    embeddings: np.ndarray,
    weights: np.ndarray,
    clusters: int = 2,
    iterations: int = 50,
) -> np.ndarray:
    mean = normalized(np.average(embeddings, axis=0, weights=weights))
    first = int(np.argmin(embeddings @ mean))
    centers = [embeddings[first]]
    while len(centers) < clusters:
        similarity = np.max(embeddings @ np.vstack(centers).T, axis=1)
        centers.append(embeddings[int(np.argmin(similarity))])
    centers_array = np.vstack(centers)
    labels = np.zeros(len(embeddings), dtype=np.int32)
    for iteration in range(iterations):
        new_labels = np.argmax(embeddings @ centers_array.T, axis=1)
        if iteration and np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cluster in range(clusters):
            members = labels == cluster
            if np.any(members):
                centers_array[cluster] = normalized(
                    np.average(embeddings[members], axis=0, weights=weights[members])
                )
    return labels
