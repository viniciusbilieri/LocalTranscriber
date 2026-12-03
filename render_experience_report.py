from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.diarization.assignment import build_turns
from app.documents.fireflies_pdf import write_pdf
from app.documents.markdown import render_markdown, write_markdown
from app.models import SpeakerSegment, TranscriptSegment


def main() -> int:
    parser = argparse.ArgumentParser(description="Renderiza Markdown e PDF por falante.")
    parser.add_argument("transcript_json", type=Path)
    parser.add_argument("diarization_json", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--output-dir", type=Path, default=Path("data/output"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("output/pdf"))
    args = parser.parse_args()
    payload = json.loads(args.transcript_json.read_text(encoding="utf-8"))
    transcript = [
        TranscriptSegment(float(item["start"]), float(item["end"]), item["text"].strip())
        for item in payload["segments"] if item.get("text", "").strip()
    ]
    speakers = [
        SpeakerSegment(**item)
        for item in json.loads(args.diarization_json.read_text(encoding="utf-8"))
    ]
    turns = build_turns(transcript, speakers)
    title = args.title or Path(payload.get("source_file", "Reunião")).stem
    base = args.transcript_json.stem
    turns_path = args.output_dir / f"{base}.turns.json"
    turns_path.write_text(
        json.dumps(
            [{"start": t.start, "end": t.end, "speaker": t.speaker, "text": t.text} for t in turns],
            ensure_ascii=False, indent=2,
        ), encoding="utf-8"
    )
    markdown_path = args.output_dir / f"{base}.fireflies.md"
    pdf_path = args.pdf_dir / f"{base}.fireflies.pdf"
    duration = payload.get("duration_formatted", "")
    write_markdown(markdown_path, render_markdown(title, duration, turns))
    write_pdf(pdf_path, title, duration, turns)
    print(f"Turnos: {len(turns)}")
    print(markdown_path.resolve())
    print(pdf_path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
