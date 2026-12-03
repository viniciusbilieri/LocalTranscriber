"""Benchmark local transcription with faster-whisper on CPU/INT8."""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import av
import psutil
from faster_whisper import WhisperModel

SUPPORTED_MODELS = ("small", "medium")


@dataclass(frozen=True)
class SegmentResult:
    start: float
    end: float
    text: str


def format_duration(seconds: float) -> str:
    total = max(0, round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def audio_duration(path: Path) -> float:
    with av.open(str(path)) as container:
        if container.duration is not None:
            return float(container.duration / av.time_base)
        stream = next((item for item in container.streams if item.type == "audio"), None)
        if stream and stream.duration is not None and stream.time_base is not None:
            return float(stream.duration * stream.time_base)
    raise ValueError(f"Não foi possível determinar a duração de {path}")


class PeakMemoryMonitor:
    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        process = psutil.Process(os.getpid())
        while not self._stop.is_set():
            try:
                processes = [process, *process.children(recursive=True)]
                current = sum(p.memory_info().rss for p in processes if p.is_running())
                self.peak_bytes = max(self.peak_bytes, current)
            except (psutil.Error, OSError):
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakMemoryMonitor":
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


def safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.") or "audio"


def transcribe(audio: Path, model_name: str, language: str, output_dir: Path) -> dict[str, Any]:
    duration = audio_duration(audio)
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    with PeakMemoryMonitor() as memory:
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        raw_segments, info = model.transcribe(
            str(audio), language=language, beam_size=5, vad_filter=True
        )
        segments = [
            SegmentResult(item.start, item.end, item.text.strip())
            for item in raw_segments if item.text.strip()
        ]
    elapsed = time.perf_counter() - started
    result: dict[str, Any] = {
        "source_file": str(audio.resolve()),
        "model": model_name,
        "device": "cpu",
        "compute_type": "int8",
        "requested_language": language,
        "detected_language": info.language,
        "language_probability": round(info.language_probability, 6),
        "duration_seconds": round(duration, 3),
        "duration_formatted": format_duration(duration),
        "processing_time_seconds": round(elapsed, 3),
        "processing_time_formatted": format_duration(elapsed),
        "rtf": round(elapsed / duration, 4) if duration else None,
        "peak_memory_mb": round(memory.peak_bytes / 1024**2, 1),
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "segments": [asdict(item) for item in segments],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    base = f"{safe_stem(audio.stem)}.{model_name}"
    (output_dir / f"{base}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / f"{base}.txt").write_text(
        "\n".join(item.text for item in segments) + "\n", encoding="utf-8"
    )
    return result


def print_summary(result: dict[str, Any]) -> None:
    print(f"Duração áudio:        {result['duration_formatted']}")
    print(f"Modelo:               {result['model']} (CPU INT8)")
    print(f"Tempo processamento:  {result['processing_time_formatted']}")
    print(f"RAM máxima:           {result['peak_memory_mb']:.1f} MB")
    print(f"RTF:                  {result['rtf']:.4f}")
    print(f"Idioma detectado:     {result['detected_language']}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Arquivo de áudio, por exemplo .m4a")
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default="small")
    parser.add_argument("--language", default="pt")
    parser.add_argument("--output-dir", type=Path, default=Path("data/output"))
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    if not args.audio.is_file():
        raise SystemExit(f"Arquivo não encontrado: {args.audio}")
    print_summary(transcribe(args.audio, args.model, args.language, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
