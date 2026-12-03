"""Executa um candidato de qualidade com contexto, hotwords e palavras temporizadas."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from faster_whisper import WhisperModel

from transcribe_benchmark import PeakMemoryMonitor, audio_duration, format_duration, safe_stem


def glossary_terms(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(dict.fromkeys(str(item["canonical"]) for item in payload["entries"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--language", default="pt")
    parser.add_argument(
        "--glossary", type=Path, default=Path("config/glossary.habibs.json")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/output"))
    args = parser.parse_args()
    terms = glossary_terms(args.glossary)
    hotwords = ", ".join(terms)
    prompt = (
        "Conversa informal em português brasileiro entre duas pessoas sobre "
        "tecnologia, seguros, produtos digitais, inteligência artificial e negócios. "
        f"Vocabulário relevante: {hotwords}."
    )
    duration = audio_duration(args.audio)
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    with PeakMemoryMonitor() as memory:
        model = WhisperModel(args.model, device="cpu", compute_type="int8")
        raw_segments, info = model.transcribe(
            str(args.audio),
            language=args.language,
            beam_size=5,
            vad_filter=True,
            word_timestamps=True,
            initial_prompt=prompt,
            hotwords=hotwords,
        )
        segments = []
        for segment in raw_segments:
            segments.append(
                {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                    "words": [
                        {
                            "start": word.start,
                            "end": word.end,
                            "text": word.word,
                            "probability": round(word.probability, 6),
                        }
                        for word in (segment.words or [])
                        if word.start is not None and word.end is not None
                    ],
                }
            )
    elapsed = time.perf_counter() - started
    result = {
        "source_file": str(args.audio.resolve()),
        "model": args.model,
        "device": "cpu",
        "compute_type": "int8",
        "requested_language": args.language,
        "detected_language": info.language,
        "duration_seconds": round(duration, 3),
        "duration_formatted": format_duration(duration),
        "processing_time_seconds": round(elapsed, 3),
        "processing_time_formatted": format_duration(elapsed),
        "rtf": round(elapsed / duration, 4),
        "peak_memory_mb": round(memory.peak_bytes / 1024**2, 1),
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "quality_context": {
            "initial_prompt": prompt,
            "hotwords": terms,
            "glossary": str(args.glossary),
        },
        "segments": segments,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_slug = safe_stem(args.model)
    base = f"{safe_stem(args.audio.stem)}.{model_slug}.context"
    output = args.output_dir / f"{base}.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Modelo:       {args.model}")
    print(f"Duração:      {result['duration_formatted']}")
    print(f"Processamento:{result['processing_time_formatted']}")
    print(f"RTF:          {result['rtf']:.4f}")
    print(f"RAM:          {result['peak_memory_mb']:.1f} MB")
    print(f"JSON:         {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
