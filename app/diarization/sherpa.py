from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import av
import numpy as np
import sherpa_onnx

from app.models import SpeakerSegment


TARGET_SAMPLE_RATE = 16_000


def load_mono_audio(path: Path) -> np.ndarray:
    chunks: list[np.ndarray] = []
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=TARGET_SAMPLE_RATE)
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            converted = resampler.resample(frame)
            for output_frame in converted:
                chunks.append(output_frame.to_ndarray().reshape(-1).astype(np.float32))
        for output_frame in resampler.resample(None):
            chunks.append(output_frame.to_ndarray().reshape(-1).astype(np.float32))
    if not chunks:
        raise ValueError(f"O áudio não contém amostras decodificáveis: {path}")
    return np.concatenate(chunks)


def diarize(
    audio_path: Path,
    segmentation_model: Path,
    embedding_model: Path,
    num_speakers: int = 0,
    progress: Callable[[float], None] | None = None,
) -> list[SpeakerSegment]:
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(segmentation_model)
            )
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(embedding_model)
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers, threshold=0.5
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise ValueError("Configuração de diarização inválida; verifique os modelos.")

    engine = sherpa_onnx.OfflineSpeakerDiarization(config)
    samples = load_mono_audio(audio_path)

    def callback(processed: int, total: int) -> int:
        if progress and total:
            progress(processed / total)
        return 0

    result = engine.process(samples, callback=callback).sort_by_start_time()
    return [
        SpeakerSegment(start=item.start, end=item.end, speaker=item.speaker)
        for item in result
    ]
