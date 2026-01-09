from aiogram.utils.keyboard import InlineKeyboardBuilder


def analiz_kb(job_id: str):
    analiz_kb = InlineKeyboardBuilder()
    analiz_kb.button(text="✅ Да, анализ", callback_data=f"analyze:yes:{job_id}")
    analiz_kb.button(text="❌ Нет", callback_data=f"analyze:no:{job_id}")
    analiz_kb.adjust(2)
    return analiz_kb.as_markup()
