from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.documents.markdown import timestamp


def main() -> int:
    parser = argparse.ArgumentParser(description="Lista trechos de baixa confiança.")
    parser.add_argument("transcript_json", type=Path)
    parser.add_argument("output_markdown", type=Path)
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()
    payload = json.loads(args.transcript_json.read_text(encoding="utf-8"))
    flagged = []
    for segment in payload["segments"]:
        probabilities = [
            float(word["probability"])
            for word in segment.get("words", [])
            if word.get("probability") is not None
        ]
        if not probabilities:
            continue
        average = sum(probabilities) / len(probabilities)
        minimum = min(probabilities)
        if average < args.threshold or minimum < 0.20:
            flagged.append((segment, average, minimum))
    lines = [
        "# Trechos para revisão",
        "",
        "Gerado localmente a partir das probabilidades por palavra do Whisper.",
        "Os trechos abaixo não estão necessariamente errados; apenas merecem atenção.",
        "",
        f"**Total:** {len(flagged)} trechos",
        "",
    ]
    for segment, average, minimum in flagged:
        lines.extend(
            [
                f"## [{timestamp(float(segment['start']))}] Confiança média {average:.0%}",
                "",
                f"> {segment['text']}",
                "",
                f"Menor confiança de palavra: {minimum:.0%}",
                "",
            ]
        )
    args.output_markdown.write_text("\n".join(lines), encoding="utf-8")
    print(f"Trechos sinalizados: {len(flagged)}")
    print(args.output_markdown.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
