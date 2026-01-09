import asyncio
import logging
import os
import uuid
import tempfile
from pathlib import Path

from aiogram import F, Router
from aiogram.enums import ContentType
from aiogram.types import Message, CallbackQuery, FSInputFile

from app.keyboards.keyboards import analiz_kb
from app.services import WhisperService


ALLOWED_EXT = {".ogg", ".mp3", ".m4a", ".mp4", ".mp4a", ".wav", ".webm"}

r = Router()
logger = logging.getLogger(__name__)

# job_id -> {"user_id": int, "tmpdir": Path, "txt_path": Path|None}
J = {}
JOB_TTL_SECONDS = 30 * 60


async def _cleanup_job(job_id: str, delay: int = JOB_TTL_SECONDS) -> None:
    await asyncio.sleep(delay)
    d = J.pop(job_id, None)
    if not d:
        return
    tmpdir: Path = d["tmpdir"]
    try:
        for p in tmpdir.glob("*"):
            p.unlink(missing_ok=True)
        tmpdir.rmdir()
    except Exception:
        pass


def _guess_ext(m: Message) -> str | None:
    fn = None
    if m.document and m.document.file_name:
        fn = m.document.file_name
    elif m.audio and m.audio.file_name:
        fn = m.audio.file_name
    elif m.voice:
        fn = "voice.ogg"
    elif m.video and m.video.file_name:
        fn = m.video.file_name

    if not fn:
        return None

    e = Path(fn).suffix.lower()
    if e == ".mp4a":
        return ".m4a"
    return e


async def _download_to(bot, m: Message, tmpdir: Path) -> Path:
    if m.document:
        file_id = m.document.file_id
        ext = _guess_ext(m) or ".bin"
    elif m.audio:
        file_id = m.audio.file_id
        ext = _guess_ext(m) or ".mp3"
    elif m.voice:
        file_id = m.voice.file_id
        ext = ".ogg"
    elif m.video:
        file_id = m.video.file_id
        ext = _guess_ext(m) or ".mp4"
    else:
        raise ValueError("Unsupported content")

    p = tmpdir / f"input{ext}"
    f = await bot.get_file(file_id)
    await bot.download_file(f.file_path, destination=p)
    return p


@r.message(F.text.in_({"/start", "start"}))
async def start(message: Message):
    logger.info("start from user_id=%s chat_id=%s", message.from_user.id, message.chat.id)
    await message.answer("Привет. Кидай аудио/видео (.ogg/.mp3/.m4a/.mp4) — я пришлю транскрипт .txt.")


@r.message(
    F.content_type.in_(
        {ContentType.DOCUMENT, ContentType.AUDIO, ContentType.VOICE, ContentType.VIDEO}
    )
)
async def media(message: Message, bot, whisper: WhisperService):
    logger.info(
        "media from user_id=%s chat_id=%s content_type=%s",
        message.from_user.id,
        message.chat.id,
        message.content_type,
    )
    ext = _guess_ext(message)
    if not ext or ext not in ALLOWED_EXT:
        await message.answer("Кидай файлом .ogg/.mp3/.m4a/.mp4/.wav/.webm. Я расшифрую и пришлю .txt.")
        return

    job_id = uuid.uuid4().hex[:10]
    tmpdir = Path(tempfile.mkdtemp(prefix="tg_whisper_"))

    J[job_id] = {"user_id": message.from_user.id, "tmpdir": tmpdir, "txt_path": None}
    asyncio.create_task(_cleanup_job(job_id))

    await message.answer("Принял. Расшифровываю… (модель large, дословно, но не мгновенно)")

    try:
        inp = await _download_to(bot, message, tmpdir)
        raw_txt = await whisper.transcribe_to_txt(inp, tmpdir)

        out_name = f"transcript_{job_id}.txt"
        out_path = tmpdir / out_name
        out_path.write_text(raw_txt.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")

        J[job_id]["txt_path"] = out_path

        await message.answer_document(
            FSInputFile(str(out_path), filename=out_name),
            caption="Готово. Нужен анализ?",
            reply_markup=analiz_kb(job_id),
        )

    except Exception as e:
        await message.answer(f"Ошибка: {e}")
        # уборка
        try:
            for p in tmpdir.glob("*"):
                p.unlink(missing_ok=True)
            tmpdir.rmdir()
        except Exception:
            pass
        J.pop(job_id, None)


@r.callback_query(F.data.startswith("analyze:"))
async def analyze(callback: CallbackQuery):
    parts = (callback.data or "").split(":")
    if len(parts) != 3:
        await callback.answer()
        return

    _, ans, job_id = parts
    d = J.get(job_id)
    if not d:
        await callback.answer("Этот запрос уже неактуален.", show_alert=True)
        return

    if d["user_id"] != callback.from_user.id:
        await callback.answer("Не твоё.", show_alert=True)
        return

    await callback.answer()

    if ans == "no":
        await callback.message.answer("Ок, без анализа. Закрыл задачу.")
    else:
        # Заглушка под будущий анализ
        await callback.message.answer("Анализ пока не подключён. Каркас готов ✅")

    # cleanup
    tmpdir: Path = d["tmpdir"]
    try:
        for p in tmpdir.glob("*"):
            p.unlink(missing_ok=True)
        tmpdir.rmdir()
    except Exception:
        pass
    J.pop(job_id, None)


def register(dp):
    dp.include_router(r)
