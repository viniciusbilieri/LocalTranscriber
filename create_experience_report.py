from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from app.diarization.assignment import build_turns
from app.diarization.sherpa import diarize
from app.documents.fireflies_pdf import write_pdf
from app.documents.markdown import render_markdown, write_markdown
from app.models import SpeakerSegment, TranscriptSegment


def find_models(directory: Path) -> tuple[Path, Path]:
    onnx_files = list(directory.rglob("*.onnx"))
    segmentation = next(
        (path for path in onnx_files if "segmentation" in str(path.parent).lower()), None
    )
    embedding = next((path for path in onnx_files if "3dspeaker" in path.name.lower()), None)
    if not segmentation or not embedding:
        raise FileNotFoundError(
            "Modelos de diarização ausentes. Execute scripts/download_diarization_models.py."
        )
    return segmentation, embedding


def load_transcript(path: Path) -> tuple[dict, list[TranscriptSegment]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload, [
        TranscriptSegment(float(item["start"]), float(item["end"]), item["text"].strip())
        for item in payload["segments"] if item.get("text", "").strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gera experiência local semelhante ao Fireflies.")
    parser.add_argument("transcript_json", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--num-speakers", type=int, default=0)
    parser.add_argument("--models-dir", type=Path, default=Path("data/models/diarization"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/output"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("output/pdf"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload, transcript = load_transcript(args.transcript_json)
    base = args.transcript_json.stem
    title = args.title or Path(payload.get("source_file", args.audio)).stem
    diarization_path = args.output_dir / f"{base}.diarization.json"
    if diarization_path.is_file():
        speakers = [
            SpeakerSegment(**item)
            for item in json.loads(diarization_path.read_text(encoding="utf-8"))
        ]
    else:
        segmentation, embedding = find_models(args.models_dir)
        last_bucket = -1

        def progress(value: float) -> None:
            nonlocal last_bucket
            bucket = int(value * 20)
            if bucket != last_bucket:
                last_bucket = bucket
                print(f"Diarização: {min(100, bucket * 5):3d}%", flush=True)

        speakers = diarize(
            args.audio, segmentation, embedding, args.num_speakers, progress
        )
        diarization_path.write_text(
            json.dumps([asdict(item) for item in speakers], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    turns = build_turns(transcript, speakers)
    turns_path = args.output_dir / f"{base}.turns.json"
    turns_path.write_text(
        json.dumps(
            [{"start": t.start, "end": t.end, "speaker": t.speaker, "text": t.text} for t in turns],
            ensure_ascii=False, indent=2,
        ), encoding="utf-8"
    )
    duration = payload.get("duration_formatted", "")
    markdown_path = args.output_dir / f"{base}.fireflies.md"
    pdf_path = args.pdf_dir / f"{base}.fireflies.pdf"
    write_markdown(markdown_path, render_markdown(title, duration, turns))
    write_pdf(pdf_path, title, duration, turns)
    print(f"Falantes: {len({item.speaker for item in speakers})}")
    print(f"Turnos:   {len(turns)}")
    print(f"Markdown: {markdown_path.resolve()}")
    print(f"PDF:      {pdf_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
