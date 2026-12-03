# Local Transcriber — benchmark inicial

Primeiro marco: medir `faster-whisper` com os modelos `small` e `medium`, usando
CPU e quantização INT8 em um áudio real em português.

## Pré-requisitos

- Windows 10/11
- Python 3.11 ou 3.12 de 64 bits
- internet na primeira execução de cada modelo (para download)

O script usa PyAV para ler `.m4a`; FFmpeg será incorporado quando implementarmos
a etapa de normalização.

## Preparação (PowerShell)

```powershell
cd "$env:USERPROFILE\dev\local-transcriber"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Se não houver Python 3.12, troque `py -3.12` por `py -3.11`.

## Executar

Coloque o áudio em `data/input/reuniao.m4a` e rode:

```powershell
.\.venv\Scripts\python.exe transcribe_benchmark.py data/input/reuniao.m4a --model small
.\.venv\Scripts\python.exe transcribe_benchmark.py data/input/reuniao.m4a --model medium
```

Cada execução cria em `data/output/` um `.txt` e um `.json` com métricas,
idioma e segmentos com timestamps. O RTF é tempo de processamento dividido pela
duração: `0.30` significa cerca de 18 minutos para uma hora de áudio.

## Testes

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Compare tempo, pico de memória e erros relevantes usando o mesmo arquivo. Para
qualidade, observe especialmente nomes próprios, números, decisões e falas
sobrepostas.
