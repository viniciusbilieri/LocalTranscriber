from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
from pathlib import Path
from pathlib import PurePosixPath

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from app.pipeline.local import LocalPipeline

ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS = ROOT / "data/input/telegram"
SUPPORTED = {".m4a", ".mp3", ".wav", ".ogg", ".mp4", ".aac", ".flac"}
TELEGRAM_CLOUD_DOWNLOAD_LIMIT = 20 * 1024 * 1024
queue: asyncio.Queue[tuple[int, Path, str]] = asyncio.Queue()


def safe_title(filename: str) -> str:
    title = Path(filename).stem.replace("_", " ").replace("-", " ")
    title = re.sub(r"\s+", " ", title).strip()[:80]
    return title if title and not title.startswith(".") else "Reunião"


def find_local_download(root: Path, suffix: str, expected_size: int) -> Path:
    candidates = [
        path for path in root.rglob(f"*{suffix}")
        if path.is_file() and path.stat().st_size == expected_size
    ]
    if not candidates:
        raise FileNotFoundError("Arquivo concluído não encontrado no volume compartilhado.")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text("Envie um áudio ou arquivo de reunião. Eu devolvo Markdown e PDF.")


async def receive(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    item = message.audio or message.voice or message.document
    if not item:
        return
    filename = getattr(item, "file_name", None) or f"audio-{item.file_unique_id}.ogg"
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        await message.reply_text("Formato não suportado. Envie M4A, MP3, WAV, OGG, MP4, AAC ou FLAC.")
        return
    size = getattr(item, "file_size", 0) or 0
    await message.reply_text(f"🎙️ Áudio recebido ({size / 1024**2:.1f} MB).\nVerificando o arquivo…")
    if size > TELEGRAM_CLOUD_DOWNLOAD_LIMIT and not os.getenv("TELEGRAM_BOT_API_BASE_URL"):
        await message.reply_text(
            "⚠️ O Telegram entregou a mensagem, mas a API padrão de bots só permite "
            "baixar arquivos de até 20 MB. Estamos preparando o servidor local do "
            "Telegram para aceitar reuniões grandes."
        )
        return
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    target = DOWNLOADS / f"{item.file_unique_id}{suffix}"
    try:
        telegram_file = await context.bot.get_file(
            item.file_id,
            read_timeout=600,
            write_timeout=60,
            connect_timeout=30,
            pool_timeout=30,
        )
        if os.getenv("TELEGRAM_BOT_API_BASE_URL"):
            source = await asyncio.to_thread(
                find_local_download,
                ROOT / "data/telegram-bot-api",
                suffix,
                size,
            )
            await asyncio.to_thread(shutil.copyfile, source, target)
        else:
            await telegram_file.download_to_drive(
                target,
                read_timeout=600,
                write_timeout=60,
                connect_timeout=30,
                pool_timeout=30,
            )
    except Exception:
        logging.exception("Falha ao baixar %s", filename)
        await message.reply_text(
            "❌ O download não foi concluído. O erro ficou registrado no ThinkPad."
        )
        return
    await queue.put((message.chat_id, target, safe_title(filename)))
    await message.reply_text(f"✅ Arquivo baixado.\nStatus: aguardando processamento.\nPosição na fila: {queue.qsize()}")


async def worker(application: Application) -> None:
    pipeline = LocalPipeline(ROOT)
    while True:
        chat_id, audio, title = await queue.get()
        try:
            await application.bot.send_message(chat_id, "⚙️ Transcrevendo…\nModelo: large-v3-turbo")
            result = await asyncio.to_thread(pipeline.process, audio, title)
            await application.bot.send_message(chat_id, f"✅ Transcrição concluída.\nDuração: {result.duration}\nProcessamento: {result.processing_seconds / 60:.1f} min")
            with result.markdown.open("rb") as file:
                await application.bot.send_document(chat_id, file)
            with result.pdf.open("rb") as file:
                await application.bot.send_document(chat_id, file)
        except Exception:
            logging.exception("Falha ao processar %s", audio)
            await application.bot.send_message(chat_id, "❌ Não consegui processar este áudio. O erro ficou registrado no ThinkPad.")
        finally:
            queue.task_done()


async def post_init(application: Application) -> None:
    application.bot_data["worker"] = asyncio.create_task(worker(application))


async def post_shutdown(application: Application) -> None:
    task = application.bot_data.get("worker")
    if task:
        task.cancel()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_dotenv(ROOT / ".env")
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN não definido no .env")
    builder = Application.builder().token(token)
    base_url = os.getenv("TELEGRAM_BOT_API_BASE_URL")
    if base_url:
        base_url = base_url.rstrip("/")
        builder = builder.base_url(f"{base_url}/bot").base_file_url(f"{base_url}/file/bot").local_mode(True)
    application = builder.post_init(post_init).post_shutdown(post_shutdown).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.AUDIO | filters.VOICE | filters.Document.ALL, receive))
    application.run_polling(drop_pending_updates=False)


if __name__ == "__main__":
    main()
