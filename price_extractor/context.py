"""Контекст вокруг кандидата: соседние слова и признаки «это не цена».

Используется и правилами (rules.py), и признаками ранжирующей модели (ranker.py).
"""

from __future__ import annotations

import re

from .candidates import Candidate, mask_escapes

# Слова, с которыми покупатель называет свою цену или бюджет.
OFFER_WORDS = re.compile(
    r"\b(?:за|до|бюджет\w*|максимум|макс|max|могу|готов\w*|предлага\w*|предложить|предложу"
    r"|отдад\w*|отда\w*|забер\w*|забрать|возьм\w*|взять|куплю|купить|договор\w*|уступ\w*"
    r"|сдад\w*|сним\w*|рассматрива\w*|устроит|подойд\w*|вариант|наличн\w*|нал|на\s+руках"
    r"|потянем|потяну|согласен|сойд\w*|сторгуемся|продад\w*|отдаст\w*)\b",
    re.IGNORECASE,
)
# Слова, после которых число почти наверняка не цена покупки.
NOT_PRICE_AFTER = re.compile(
    r"^\s*(?:см|мм|м2|м²|кв\.?|квм|кг|гр?\b|км|л\b|л\.с|лс|шт|%|процент|лет|год|г\.|гг|этаж|эт\b"
    r"|час|ч\b|мин|сек|дн|сут|ноч|человек|чел|комнат|раз|размер|рост|мес|месяц\w*\s+назад"
    r"|:\d|[-.]\d{2}\b|года|году|кузов|вин|шин|колес|дюйм|\")",
    re.IGNORECASE,
)
# Признаки скидки/доставки/доплаты: по условию это не цена покупки.
NOT_PURCHASE_BEFORE = re.compile(
    r"(?:скидк\w*|скинуть|скинете|скиньте|доставк\w*|доплат\w*|доплачу|разниц\w*|сбросить|подвинуться|уступить)"
    r"\s*(?:на|в|за)?\s*$",
    re.IGNORECASE,
)


def left_context(messages: list[dict], c: Candidate, width: int = 40) -> str:
    text = mask_escapes(messages[c.message_index]["text"])
    return text[max(0, c.start - width) : c.start]


def right_context(messages: list[dict], c: Candidate, width: int = 40) -> str:
    text = mask_escapes(messages[c.message_index]["text"])
    return text[c.end : c.end + width]


def looks_like_year(c: Candidate) -> bool:
    return c.text.isdigit() and len(c.text) == 4 and 1950 <= int(c.text) <= 2035


def looks_like_phone_or_id(c: Candidate) -> bool:
    return sum(ch.isdigit() for ch in c.text) >= 9 and not c.has_multiplier and not c.has_currency


def is_offer_context(messages: list[dict], c: Candidate) -> bool:
    """Есть ли рядом слово-маркер предложения цены или вопрос «За 500?»."""
    left = left_context(messages, c, 30)
    right = right_context(messages, c, 30)
    if OFFER_WORDS.search(left) or OFFER_WORDS.search(right):
        return True
    # Реплика, состоящая только из цены: «4000», «50к?»
    whole = mask_escapes(messages[c.message_index]["text"]).strip(" ?!.,)\n")
    return whole == c.text.strip(".")
