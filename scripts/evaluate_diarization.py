from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from app.diarization.sherpa import diarize


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("segmentation", type=Path)
    parser.add_argument("embedding", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--num-speakers", type=int, default=2)
    args = parser.parse_args()
    last = -1

    def progress(value: float) -> None:
        nonlocal last
        bucket = int(value * 10)
        if bucket != last:
            last = bucket
            print(f"Progresso: {min(bucket * 10, 100)}%", flush=True)

    result = diarize(
        args.audio, args.segmentation, args.embedding, args.num_speakers, progress
    )
    args.output.write_text(
        json.dumps([asdict(item) for item in result], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    counts = Counter(item.speaker for item in result)
    durations = Counter()
    for item in result:
        durations[item.speaker] += item.end - item.start
    print(f"Segmentos: {dict(counts)}")
    print(f"Duração por falante: {dict(durations)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
