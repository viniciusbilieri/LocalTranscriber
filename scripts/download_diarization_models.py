from __future__ import annotations

import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "models" / "diarization"
SEGMENTATION_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMBEDDING_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"


def download(url: str, destination: Path) -> None:
    if destination.is_file():
        print(f"Já existe: {destination.name}")
        return
    print(f"Baixando {destination.name}...")
    request = urllib.request.Request(url, headers={"User-Agent": "local-transcriber"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    archive = MODEL_DIR / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
    embedding = MODEL_DIR / Path(EMBEDDING_URL).name
    download(SEGMENTATION_URL, archive)
    download(EMBEDDING_URL, embedding)
    extracted = MODEL_DIR / "sherpa-onnx-pyannote-segmentation-3-0"
    if not extracted.is_dir():
        print("Extraindo modelo de segmentação...")
        with tarfile.open(archive, "r:bz2") as package:
            package.extractall(MODEL_DIR, filter="data")
    models = list(extracted.rglob("*.onnx"))
    if not models:
        raise RuntimeError("Modelo ONNX de segmentação não encontrado após extração.")
    print(f"Segmentação: {models[0]}")
    print(f"Embeddings:  {embedding}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
