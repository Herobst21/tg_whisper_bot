import asyncio
import logging
import os
import time
from pathlib import Path

from faster_whisper import WhisperModel


class WhisperService:
    def __init__(self, model: str = "large", language: str = "Russian"):
        self._logger = logging.getLogger(__name__)
        self.model = model
        self.language = self._normalize_language(language)
        # Model load is expensive; delay until first use.
        self._model = None

    async def transcribe_to_vtt(self, inp: Path, outdir: Path) -> Path:
        """
        Транскрибирует файл и возвращает путь до .vtt результата.
        """
        try:
            vtt_text = await asyncio.to_thread(self._transcribe_vtt_sync, inp)
        except Exception as e:
            raise RuntimeError(f"Whisper error: {e}") from e

        vtt = outdir / f"{inp.stem}.vtt"
        vtt.write_text(vtt_text, encoding="utf-8")
        return vtt

    def _transcribe_vtt_sync(self, inp: Path) -> str:
        if self._model is None:
            t0 = time.time()
            self._logger.info("whisper model load start model=%s", self.model)
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
            self._model = WhisperModel(self.model)
            self._logger.info(
                "whisper model load done model=%s elapsed=%.2fs",
                self.model,
                time.time() - t0,
            )
        t1 = time.time()
        self._logger.info(
            "whisper transcribe start path=%s language=%s", inp, self.language
        )
        segments, _info = self._model.transcribe(str(inp), language=self.language)
        vtt_lines = ["WEBVTT", ""]
        char_count = 0
        for idx, seg in enumerate(segments, start=1):
            start_ts = self._format_timestamp(seg.start)
            end_ts = self._format_timestamp(seg.end)
            text = seg.text.strip()
            char_count += len(text)
            vtt_lines.append(str(idx))
            vtt_lines.append(f"{start_ts} --> {end_ts}")
            vtt_lines.append(text)
            vtt_lines.append("")
        vtt_text = "\n".join(vtt_lines).strip() + "\n"
        self._logger.info(
            "whisper transcribe done chars=%s elapsed=%.2fs",
            char_count,
            time.time() - t1,
        )
        return vtt_text

    def is_model_loaded(self) -> bool:
        return self._model is not None

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        if seconds < 0:
            seconds = 0
        ms_total = int(seconds * 1000)
        ms = ms_total % 1000
        sec_total = ms_total // 1000
        s = sec_total % 60
        m_total = sec_total // 60
        m = m_total % 60
        h = m_total // 60
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

    @staticmethod
    def _normalize_language(language: str | None) -> str | None:
        if not language:
            return None
        val = language.strip().lower()
        if val in {"auto", "none"}:
            return None
        if val in {"russian", "ru"}:
            return "ru"
        if val in {"english", "en"}:
            return "en"
        return language
