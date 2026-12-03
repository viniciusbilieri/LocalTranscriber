from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from app.postprocessing.cleaner import clean_segment


def main() -> int:
    parser = argparse.ArgumentParser(description="Limpa transcrição localmente com auditoria.")
    parser.add_argument("transcript_json", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("audit_json", type=Path)
    parser.add_argument(
        "--glossary", type=Path, default=Path("config/glossary.pt-BR.json")
    )
    args = parser.parse_args()
    payload = json.loads(args.transcript_json.read_text(encoding="utf-8"))
    glossary = json.loads(args.glossary.read_text(encoding="utf-8"))["entries"]
    cleaned_segments, audit = [], []
    for index, segment in enumerate(payload["segments"]):
        cleaned, changes = clean_segment(segment, glossary)
        cleaned_segments.append(cleaned)
        audit.extend(
            {
                "segment": index,
                "start": segment["start"],
                "end": segment["end"],
                "rule": change.rule,
                "before": change.before,
                "after": change.after,
            }
            for change in changes
        )
    result = {
        **payload,
        "postprocessing": {
            "mode": "deterministic_auditable",
            "glossary": str(args.glossary),
            "changes": len(audit),
        },
        "segments": cleaned_segments,
    }
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    args.audit_json.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Segmentos: {len(cleaned_segments)}")
    print(f"Alterações: {len(audit)}")
    print(f"Por regra: {dict(Counter(item['rule'] for item in audit))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
