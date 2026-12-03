from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.documents.markdown import timestamp


def main() -> int:
    parser = argparse.ArgumentParser(description="Lista trechos realmente prioritários.")
    parser.add_argument("transcript_json", type=Path)
    parser.add_argument("output_markdown", type=Path)
    parser.add_argument("--average-threshold", type=float, default=0.40)
    parser.add_argument("--word-threshold", type=float, default=0.25)
    parser.add_argument("--low-word-ratio", type=float, default=0.50)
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
        low_ratio = sum(value < args.word_threshold for value in probabilities) / len(probabilities)
        if average < args.average_threshold or low_ratio >= args.low_word_ratio:
            flagged.append((segment, average, low_ratio))
    lines = [
        "# Revisão prioritária",
        "",
        "Trechos sinalizados localmente pela confiança das palavras.",
        "A sinalização indica incerteza, não confirma que o texto esteja errado.",
        "",
        f"**Total:** {len(flagged)} de {len(payload['segments'])} blocos",
        "",
    ]
    for segment, average, low_ratio in flagged:
        lines.extend(
            [
                f"## [{timestamp(float(segment['start']))}] Confiança média {average:.0%}",
                "",
                f"> {segment['text']}",
                "",
                f"Palavras de baixa confiança: {low_ratio:.0%}",
                "",
            ]
        )
    args.output_markdown.write_text("\n".join(lines), encoding="utf-8")
    print(f"Trechos prioritários: {len(flagged)}")
    print(args.output_markdown.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
