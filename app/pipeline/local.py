from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.diarization.assignment import build_turns
from app.documents.fireflies_pdf import write_pdf
from app.documents.markdown import render_markdown, write_markdown
from app.models import SpeakerSegment, TranscriptSegment
from transcribe_benchmark import safe_stem


@dataclass(frozen=True)
class PipelineResult:
    markdown: Path
    pdf: Path
    duration: str
    processing_seconds: float


class LocalPipeline:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.python = Path(sys.executable)
        self.jobs = self.root / "data/jobs"
        self.embedding_model = self.root / "data/models/diarization/nemo_en_titanet_small.onnx"

    def _run(self, *arguments: str) -> None:
        env = os.environ.copy()
        current = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(self.root) if not current else f"{self.root}{os.pathsep}{current}"
        subprocess.run([str(self.python), *arguments], cwd=self.root, check=True, env=env)

    def _find_resumable_job(self, audio: Path) -> Path | None:
        expected = audio.resolve()
        candidates = sorted(
            self.jobs.glob("*/transcript.json"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        for transcript in candidates:
            try:
                payload = json.loads(transcript.read_text(encoding="utf-8"))
                if Path(payload["source_file"]).resolve() == expected:
                    return transcript.parent
            except (KeyError, OSError, ValueError, json.JSONDecodeError):
                continue
        return None

    def process(self, audio: Path, title: str) -> PipelineResult:
        started = time.perf_counter()
        job_dir = self._find_resumable_job(audio) or self.jobs / uuid.uuid4().hex
        job_dir.mkdir(parents=True, exist_ok=True)
        transcript, chunks = job_dir / "transcript.json", job_dir / "chunks.json"
        diarization, cleaned, audit = job_dir / "diarization.json", job_dir / "cleaned.json", job_dir / "audit.json"
        if not transcript.exists():
            self._run("transcribe_quality_candidate.py", str(audio), "--output-dir", str(job_dir))
            next(job_dir.glob("*.large-v3-turbo.context.json")).replace(transcript)
        self._run("scripts/cluster_word_speakers.py", str(audio), str(transcript), str(self.embedding_model), str(chunks), str(diarization))
        self._run("postprocess_turn_aware.py", str(chunks), str(diarization), str(cleaned), str(audit), "--glossary", "config/glossary.pt-BR.json")
        payload = json.loads(cleaned.read_text(encoding="utf-8"))
        diarization_data = json.loads(diarization.read_text(encoding="utf-8"))
        segments = [TranscriptSegment(float(x["start"]), float(x["end"]), x["text"]) for x in payload["segments"]]
        speakers = [SpeakerSegment(float(x["start"]), float(x["end"]), int(x["speaker"])) for x in diarization_data]
        turns = build_turns(segments, speakers)
        duration = payload["duration_formatted"]
        base = safe_stem(title) or "transcricao"
        markdown, pdf = job_dir / f"{base}.md", job_dir / f"{base}.pdf"
        write_markdown(markdown, render_markdown(title, duration, turns))
        write_pdf(pdf, title, duration, turns)
        return PipelineResult(markdown, pdf, duration, time.perf_counter() - started)
