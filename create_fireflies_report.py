from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from app.diarization.assignment import build_turns
from app.diarization.sherpa import diarize
from app.documents.markdown import render_markdown, write_markdown
from app.documents.pdf import write_pdf
from app.models import SpeakerSegment, TranscriptSegment

DEFAULT_MODELS = Path("data/models/diarization")


def load_transcript(path: Path) -> tuple[dict, list[TranscriptSegment]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    segments = [
        TranscriptSegment(float(item["start"]), float(item["end"]), item["text"].strip())
        for item in payload["segments"]
        if item.get("text", "").strip()
    ]
    return payload, segments


def find_model(directory: Path, pattern: str) -> Path:
    matches = list(directory.rglob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"Modelo {pattern} não encontrado em {directory}. "
            "Execute scripts/download_diarization_models.py."
        )
    return matches[0]


def load_or_create_diarization(
    audio: Path, cache_path: Path, models_dir: Path, num_speakers: int
) -> list[SpeakerSegment]:
    if cache_path.is_file():
        items = json.loads(cache_path.read_text(encoding="utf-8"))
        return [SpeakerSegment(**item) for item in items]
    segmentation = find_model(models_dir, "*segmentation*.onnx")
    embedding = find_model(models_dir, "*3dspeaker*.onnx")
    last_bucket = -1

    def progress(value: float) -> None:
        nonlocal last_bucket
        bucket = int(value * 20)
        if bucket != last_bucket:
            last_bucket = bucket
            print(f"Diarização: {min(100, bucket * 5):3d}%", flush=True)

    items = diarize(audio, segmentation, embedding, num_speakers, progress)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps([asdict(item) for item in items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera transcrição por interlocutor em Markdown e PDF."
    )
    parser.add_argument("transcript_json", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--num-speakers", type=int, default=0)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", type=Path, default=Path("data/output"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("output/pdf"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload, transcript = load_transcript(args.transcript_json)
    base = args.transcript_json.stem
    title = args.title or Path(payload.get("source_file", args.audio)).stem
    diarization_path = args.output_dir / f"{base}.diarization.json"
    speakers = load_or_create_diarization(
        args.audio, diarization_path, args.models_dir, args.num_speakers
    )
    turns = build_turns(transcript, speakers)
    turns_path = args.output_dir / f"{base}.turns.json"
    turns_path.write_text(
        json.dumps(
            [{"start": t.start, "end": t.end, "speaker": t.speaker, "text": t.text} for t in turns],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    duration = payload.get("duration_formatted", "")
    markdown_path = args.output_dir / f"{base}.fireflies.md"
    pdf_path = args.pdf_dir / f"{base}.fireflies.pdf"
    write_markdown(markdown_path, render_markdown(title, duration, turns))
    write_pdf(pdf_path, title, duration, turns)
    print(f"Turnos:   {len(turns)}")
    print(f"Markdown: {markdown_path.resolve()}")
    print(f"PDF:      {pdf_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
