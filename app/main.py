import asyncio
import logging
import os
import tempfile
import uuid
from pathlib import Path

from aiogram import Bot, Dispatcher, Router, F
from aiogram.enums import ContentType
from aiogram.types import Message, FSInputFile, CallbackQuery
from dotenv import load_dotenv
import httpx
import json

import matplotlib
import pandas as pd
import re

from app.keyboards.keyboards import analiz_kb

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("tg_whisper_bot")

    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(env_path)

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

    token = os.getenv("BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("BOT_TOKEN не найден в .env")

    model = os.getenv("WHISPER_MODEL", "large").strip() or "large"
    language = os.getenv("WHISPER_LANGUAGE", "Russian").strip() or "Russian"

    bot = Bot(token=token)
    dp = Dispatcher()
    r = Router()
    jobs = {}
    job_ttl_seconds = 30 * 60

    async def _analyze_with_mistral(text: str) -> str:
        api_key = os.getenv("MISTRAL_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY не найден в .env")
        model_name = os.getenv("MISTRAL_MODEL", "mistral-small-latest").strip() or "mistral-small-latest"
        prompt = (
            "Ты — эксперт по B2B-продажам проектов “под ключ” с фокусом на сложные технические и инвестиционные продукты.\n"
            "Проанализируй расшифровку диалога менеджера и клиента о строительстве фермы CS2 под ключ.\n\n"
            "Твоя задача — оценить качество продажи и поведение менеджера на ключевых этапах:\n\n"
            "выявление потребностей клиента,\n\n"
            "упаковка ценности и выгод,\n\n"
            "работа с возражениями и сомнениями,\n\n"
            "фиксация договорённостей и следующего шага.\n\n"
            "Формат ответа (строго соблюдать):\n\n"
            "1. Вердикт\n"
            "Краткий итог в 1–2 предложениях: состоялась ли продажа как процесс и был ли контроль над диалогом.\n\n"
            "2. Сильные стороны\n"
            "2–3 пункта кратко. Только реальные сильные моменты, без воды.\n\n"
            "3. Точки роста\n"
            "2–3 пункта.\n"
            "Для каждого пункта:\n\n"
            "что было сделано слабо или упущено,\n\n"
            "исправленная формулировка фразы менеджера, как нужно было сказать.\n\n"
            "4. Рекомендации\n"
            "1–2 конкретных и прикладных шага для следующего контакта с этим клиентом\n"
            "(например: что уточнить, что зафиксировать, какой шаг предложить).\n\n"
            "5. Оценка и данные для аналитики\n\n"
            "Общая оценка продажника: [число]/100\n\n"
            "Данные для графика вовлечённости клиента:\n\n"
            "time_seconds: массив временных отметок в секундах от начала разговора\n"
            "(например: [0, 30, 60, 90, ...])\n\n"
            "engagement_score: массив оценок вовлечённости клиента от 1 до 10\n"
            "(например: [3, 8, 5, 4, ...])\n\n"
            "Принципы оценки (обязательно учитывать):\n\n"
            "Вовлечённость клиента (engagement_score) определяется только по репликам клиента:\n\n"
            "вопросы, уточнения, инициативные комментарии, согласие → высокий балл,\n\n"
            "односложные ответы, возражения, паузы, уход от темы → низкий балл.\n\n"
            "Общая оценка формируется на основе:\n\n"
            "глубины выявления потребностей,\n\n"
            "качества работы с возражениями,\n\n"
            "чёткости и зафиксированности следующего шага.\n\n"
            "Временные отрезки формируются автоматически:\n\n"
            "либо по 30 секунд,\n\n"
            "либо логически по репликам, если диалог неравномерный.\n\n"
            "Масштаб графика должен соответствовать реальной длине разговора.\n\n"
            "Начинай анализ без вступлений и пояснений.\n\n"
            "Важно: после раздела 5 и строки с общей оценкой добавь отдельный блок данных.\n"
            "Формат блока данных:\n"
            "DATA:\n"
            "{\"time_seconds\":[...],\"engagement_score\":[...]}\n"
            "Блок DATA — строго JSON на одной строке, без пояснений.\n\n"
            "Расшифровка с таймкодами:\n"
            f"{text}"
        )
        headers = {"Authorization": f"Bearer {api_key}"}
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post("https://api.mistral.ai/v1/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
        return data["choices"][0]["message"]["content"].strip()

    def _split_analysis_and_data(raw: str) -> tuple[str, dict]:
        if "DATA:" not in raw:
            raise ValueError("DATA block not found in response")
        analysis_part, data_part = raw.split("DATA:", 1)
        analysis_text = analysis_part.strip()
        data_line = data_part.strip().splitlines()[0].strip()
        try:
            data = json.loads(data_line)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid DATA json: {e}") from e
        if not isinstance(data, dict):
            raise ValueError("DATA is not a JSON object")
        if "time_seconds" not in data or "engagement_score" not in data:
            raise ValueError("DATA missing required keys")
        return analysis_text, data

    def _plot_engagement(data: dict, out_path: Path) -> None:
        time_seconds = data.get("time_seconds", [])
        engagement_score = data.get("engagement_score", [])
        if not time_seconds or not engagement_score:
            raise ValueError("Empty time_seconds or engagement_score")
        if len(time_seconds) != len(engagement_score):
            raise ValueError("time_seconds and engagement_score length mismatch")
        df = pd.DataFrame(
            {"time_seconds": time_seconds, "engagement_score": engagement_score}
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df["time_seconds"], df["engagement_score"], marker="o")
        ax.set_xlabel("Время (сек.)")
        ax.set_ylabel("Вовлечённость (1–10)")
        ax.set_title("Вовлечённость клиента во времени")
        ax.set_ylim(0, 10)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path, format="png", dpi=150)
        plt.close(fig)

    def _format_telegram_markdown(text: str) -> str:
        # Make section headers bold: "1. Вердикт" -> "**1. Вердикт**"
        return re.sub(r"(?m)^(\d+\.\s+.+)$", r"**\1**", text)

    async def _cleanup_job(job_id: str, delay: int = job_ttl_seconds) -> None:
        await asyncio.sleep(delay)
        d = jobs.pop(job_id, None)
        if not d:
            return
        tmpdir: Path = d["tmpdir"]
        try:
            for p in tmpdir.glob("*"):
                p.unlink(missing_ok=True)
            tmpdir.rmdir()
            logger.info("cleanup ttl done job_id=%s", job_id)
        except Exception:
            logger.warning("cleanup ttl failed job_id=%s", job_id)

    from app.services import WhisperService

    whisper = WhisperService(model=model, language=language)

    @r.message(F.text.in_({"/start", "start"}))
    async def start(message: Message):
        await message.answer(
            "Привет! Я на связи 👋\n"
            "Скинь аудио/видео файлом для расшифровки."
        )

    @r.message(
        F.content_type.in_(
            {ContentType.DOCUMENT, ContentType.AUDIO, ContentType.VOICE, ContentType.VIDEO}
        )
    )
    async def media(message: Message):
        logger.info(
            "media received user_id=%s chat_id=%s content_type=%s",
            message.from_user.id,
            message.chat.id,
            message.content_type,
        )

        if not whisper.is_model_loaded():
            await message.answer(
                "Файл получил. Сейчас первый раз подтяну модель (может занять время), потом расшифрую…"
            )
            logger.info("model not loaded yet; downloading on first transcribe")
        else:
            await message.answer("Файл получил. Начинаю расшифровку…")
        tmpdir = Path(tempfile.mkdtemp(prefix="tg_whisper_"))
        job_id = uuid.uuid4().hex[:10]
        jobs[job_id] = {"user_id": message.from_user.id, "tmpdir": tmpdir}
        asyncio.create_task(_cleanup_job(job_id))

        try:
            logger.info("download start job_id=%s", job_id)
            file_id = None
            if message.document:
                file_id = message.document.file_id
            elif message.audio:
                file_id = message.audio.file_id
            elif message.voice:
                file_id = message.voice.file_id
            elif message.video:
                file_id = message.video.file_id

            if not file_id:
                await message.answer("Не вижу файла. Попробуй отправить как документ.")
                return

            f = await bot.get_file(file_id)
            logger.info("telegram file path=%s size=%s", f.file_path, f.file_size)
            inp = tmpdir / "input.bin"
            await bot.download_file(f.file_path, destination=inp)
            logger.info(
                "download done job_id=%s path=%s size=%s",
                job_id,
                inp,
                inp.stat().st_size if inp.exists() else None,
            )

            logger.info("transcribe start job_id=%s model=%s", job_id, model)
            vtt_path = await whisper.transcribe_to_vtt(inp, tmpdir)
            logger.info(
                "transcribe done job_id=%s vtt=%s size=%s",
                job_id,
                vtt_path,
                vtt_path.stat().st_size if vtt_path.exists() else None,
            )

            out_name = f"transcript_{job_id}.vtt"
            out_path = tmpdir / out_name
            if vtt_path != out_path:
                out_path.write_text(
                    vtt_path.read_text(encoding="utf-8", errors="ignore"),
                    encoding="utf-8",
                )

            await message.answer_document(
                document=FSInputFile(str(out_path), filename=out_name),
                caption="Готово ✅ Нужен анализ?",
                reply_markup=analiz_kb(job_id),
            )
            jobs[job_id]["transcript_path"] = out_path
            logger.info("sent result job_id=%s", job_id)
        except Exception as e:
            logger.exception("transcribe failed job_id=%s error=%s", job_id, e)
            await message.answer(f"Ошибка: {e}")
            try:
                for p in tmpdir.glob("*"):
                    p.unlink(missing_ok=True)
                tmpdir.rmdir()
                logger.info("cleanup done job_id=%s", job_id)
            except Exception:
                logger.warning("cleanup failed job_id=%s", job_id)
            jobs.pop(job_id, None)

    @r.callback_query(F.data.startswith("analyze:"))
    async def analyze(callback: CallbackQuery):
        parts = (callback.data or "").split(":")
        if len(parts) != 3:
            await callback.answer()
            return

        _, ans, job_id = parts
        d = jobs.get(job_id)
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
            transcript_path = d.get("transcript_path")
            if not transcript_path or not Path(transcript_path).exists():
                await callback.message.answer("Не нашел текст для анализа. Попробуй снова.")
            else:
                await callback.message.answer("Делаю анализ…")
                logger.info("analysis start job_id=%s", job_id)
                try:
                    text = Path(transcript_path).read_text(encoding="utf-8", errors="ignore")
                    raw = await _analyze_with_mistral(text)
                    analysis, data = _split_analysis_and_data(raw)
                    analysis_md = _format_telegram_markdown(analysis)
                    await callback.message.answer(analysis_md, parse_mode="Markdown")
                    chart_path = Path(d["tmpdir"]) / f"engagement_{job_id}.png"
                    _plot_engagement(data, chart_path)
                    await callback.message.answer_photo(
                        FSInputFile(str(chart_path), filename="engagement.png")
                    )
                    logger.info("analysis done job_id=%s", job_id)
                except Exception as e:
                    logger.exception("analysis failed job_id=%s error=%s", job_id, e)
                    await callback.message.answer(f"Ошибка анализа: {e}")

        tmpdir: Path = d["tmpdir"]
        try:
            for p in tmpdir.glob("*"):
                p.unlink(missing_ok=True)
            tmpdir.rmdir()
            logger.info("cleanup done job_id=%s", job_id)
        except Exception:
            logger.warning("cleanup failed job_id=%s", job_id)
        jobs.pop(job_id, None)

    dp.include_router(r)

    logger.info("Bot starting polling")
    dp.run_polling(bot)


if __name__ == "__main__":
    main()
