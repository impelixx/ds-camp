"""Промпт для LLM: весь диалог и кандидаты-цены под буквами, вариант «Z) NONE».

Точная строка цены всегда берётся из кандидата, поэтому формат ответа не может «поплыть».
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from price_extractor.candidates import Candidate, extract_candidates, mask_escapes  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXY"  # до 25 кандидатов
NONE_LETTER = "Z"
ROLE = {False: "Покупатель", True: "Продавец"}
SYSTEM = (
    "Ты анализируешь переписку покупателя и продавца на Авито. Нужно выбрать максимальную цену, "
    "которую ПОКУПАТЕЛЬ сам предложил или назвал приемлемой (предложение, бюджет, «заберу за …»). "
    "Цены продавца, скидка, доставка и доплата при обмене — не подходят. Для диапазона — верхняя "
    "граница. Варианты могут отличаться только написанием (с точкой или без, с «т» или без) — выбери "
    "то, как принято записывать ответ. Если подходящей цены нет — выбери Z. Ответь одной буквой."
)


def _render_dialog(messages: list[dict], max_message_chars: int = 400, max_chars: int = 3000) -> str:
    lines = [f"[{i}] {ROLE[m['side']]}: {mask_escapes(m['text']).strip()[:max_message_chars]}" for i, m in enumerate(messages)]
    text = "\n".join(lines)
    if len(text) > max_chars:  # длинный диалог: начало и конец
        text = text[: max_chars // 2] + "\n…\n" + text[-max_chars // 2 :]
    return text


def options_of(messages: list[dict]) -> list[Candidate]:
    return extract_candidates(messages)[: len(LETTERS)]


def prompt_messages(vertical: str, messages: list[dict], candidates: list[Candidate]) -> list[dict]:
    options = "\n".join(f"{LETTERS[i]}) «{c.text}» — в реплике [{c.message_index}]" for i, c in enumerate(candidates))
    user = f"Категория: {vertical}\nДиалог:\n{_render_dialog(messages)}\n\nВарианты:\n{options}\n{NONE_LETTER}) NONE"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
