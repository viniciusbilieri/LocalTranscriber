from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def seconds(value: str) -> int:
    minutes, secs = map(int, value.split(":"))
    return minutes * 60 + secs


def reference_intervals(text: str, duration: float) -> list[tuple[float, float, int]]:
    markers = [
        (seconds(match.group(2)), int(match.group(1)) - 1)
        for match in re.finditer(r"Speaker ([12]) - (\d\d:\d\d)", text)
    ]
    return [
        (start, markers[index + 1][0] if index + 1 < len(markers) else duration, speaker)
        for index, (start, speaker) in enumerate(markers)
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_text", type=Path)
    parser.add_argument("diarization_json", type=Path)
    parser.add_argument("--duration", type=float, required=True)
    args = parser.parse_args()
    intervals = reference_intervals(
        args.reference_text.read_text(encoding="utf-8"), args.duration
    )
    segments = json.loads(args.diarization_json.read_text(encoding="utf-8"))
    correct = [0.0, 0.0]
    total = 0.0
    for item in segments:
        midpoint = (item["start"] + item["end"]) / 2
        reference = next(
            (speaker for start, end, speaker in intervals if start <= midpoint < end), None
        )
        if reference is None:
            continue
        weight = max(0.0, item["end"] - item["start"])
        total += weight
        predicted = int(item["speaker"])
        correct[0] += weight if predicted == reference else 0
        correct[1] += weight if (1 - predicted) == reference else 0
    print(f"Concordância ponderada: {max(correct) / total:.1%}")
    print(f"Permutação: {'invertida' if correct[1] > correct[0] else 'direta'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
