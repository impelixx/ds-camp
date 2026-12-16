"""Поиск кандидатов в цены в репликах покупателя.

Кандидат — фрагмент реплики ровно в том виде, в каком его надо вернуть:
число с разделителями, множителем («к», «тыс», «млн») и валютой («₽», «руб»).
Выбирает из кандидатов уже правило или модель (см. rules.py, ranker.py).

На train в списке кандидатов есть правильный ответ для ~98.6% диалогов с ценой —
это потолок для любого метода, работающего поверх кандидатов.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace


_SPACE = r"[   ]"
# «30 000», «1 200 000», «30.000», «12,5», «2.5», «1.000.000»
_NUMBER = rf"\d{{1,3}}(?:{_SPACE}\d{{3}})+(?:[.,]\d+)?|\d+(?:[.,]\d+)*"

# Множители разрядности: «тысяч», «тыс.», «т.р.», «тр», «к», «кк», «млн», «лям»
_MULTIPLIER = (
    r"тысяч[аиу]?|тыщ[аиу]?|тыс\.?|т\.\s?р\.?|т\s?р\.?|тр\.?|т\.?|кк|[кkКK]"
    r"|млн\.?|миллион(?:а|ов)?|мил+(?:ион\w*)?|миль|мл|м|лям\w*"
)
# Валюта: «руб», «рублей», «р.», «₽», «$», «€»
_CURRENCY = r"руб(?:лей|ля|ль)?\.?|р\.?|₽|\$|€|долл\w*|евро"
_UNIT = rf"(?:{_MULTIPLIER})(?:{_SPACE}?(?:{_CURRENCY}))?|(?:{_CURRENCY})"

# Число не продолжает другое число («1.5» не режется на «5»); единица должна
# кончаться на границе слова, а само число может быть приклеено к тексту
# («за 2000заберу», «Здравствуйте,1500?»).
_DIGIT_PRICE = re.compile(
    rf"(?<!\d)(?<!\d[.,])(?P<num>{_NUMBER})"
    rf"(?:{_SPACE}?(?P<unit>{_UNIT})(?!\w))?(?!\d)",
    re.IGNORECASE,
)
# «1 млн 200», «2 млн 500», «лям 500»: миллионы и следом остаток.
_COMPOSITE_TAIL = re.compile(rf"^{_SPACE}+\d{{1,3}}(?![\d.,]\d)(?:{_SPACE}?(?:{_UNIT})(?!\w))?")
_MILLION_UNIT = re.compile(r"^(?:млн|миллион|мил|лям|м$|м\.)", re.IGNORECASE)

# Тире между числами — признак диапазона «30-50 тысяч».
_RANGE_DASH = re.compile(rf"^{_SPACE}*[-–—]{_SPACE}*$")

# Эмодзи в данных записаны текстом: '🤝'.
_ESCAPED_EMOJI = re.compile(r"\\u[0-9A-Fa-f]{4}")


_NUMBER_WORDS = (
    r"один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять"
    r"|\w+надцать|двадцать|тридцать|сорок|пятьдесят|пятьсят|шестьдесят|семьдесят"
    r"|восемьдесят|девяносто|сто|двести|двестиписят|триста|трёхсот|трехсот|четыреста"
    r"|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы"
    r"|тысяч[аиу]?|тыщ[аиу]?|миллион\w*|мил+ион\w*|мильон\w*|лям\w*|лимон\w*"
    r"|полмиллиона|сотк[аиу]|полтинник\w*|пятёрк[аиу]|пятерк[аиу]|десятк[аиу]|единичк[аиу]"
)
_WORD_PRICE = re.compile(
    rf"(?<!\w)(?:{_NUMBER_WORDS})(?:\s+(?:{_NUMBER_WORDS}))*"
    rf"(?:\s+(?:рублей|рубля|руб|доллар\w*))?(?!\w)",
    re.IGNORECASE,
)
_WORD_MAGNITUDE = {
    "полмиллиона": 5e5, "миллион": 1e6, "мильон": 1e6, "милион": 1e6, "лям": 1e6,
    "лимон": 1e6, "тысяч": 1e3, "тыщ": 1e3, "сотк": 100, "полтинник": 50,
}


@dataclass(frozen=True)
class Candidate:
    """Фрагмент реплики покупателя, который может оказаться ответом."""

    text: str  # фрагмент в исходном написании — это и есть ответ
    message_index: int  # номер реплики в диалоге
    start: int  # позиция внутри реплики
    end: int
    value: float | None  # значение с учётом множителя — для сравнения кандидатов
    is_word: bool = False  # записано словами («миллион»), а не цифрами
    is_range_upper: bool = False  # верхняя граница диапазона «a-b»
    is_composite: bool = False  # «1 млн 200»
    dot_stripped: bool = False  # вариант без завершающей точки («25тр.» -> «25тр»)
    has_multiplier: bool = False
    has_currency: bool = False
    kind: str = ""  # каким правилом найден дополнительный кандидат (см. _extra_candidates)


def mask_escapes(text: str) -> str:
    """Заменяет текстовые коды эмодзи пробелами той же длины: цифры из кодов
    не становятся кандидатами, а позиции остальных символов не сдвигаются."""
    return _ESCAPED_EMOJI.sub(lambda m: " " * len(m.group(0)), text)


def extract_candidates(messages: list[dict]) -> list[Candidate]:
    """Все кандидаты из реплик покупателя (side == False) в порядке появления."""
    candidates: list[Candidate] = []
    for idx, message in enumerate(messages):
        if message["side"]:
            continue
        text = mask_escapes(message["text"])
        found = _digit_candidates(text, idx) + _word_candidates(text, idx)
        found = _dedupe(found + _extra_candidates(text, idx, found))
        candidates.extend(_with_dot_variants(found))
    return candidates


def seller_values(messages: list[dict]) -> set[float]:
    """Суммы, которые называл продавец (с учётом «к», «тыс», «млн»)."""
    values = set()
    for idx, message in enumerate(messages):
        if message["side"]:
            values.update(c.value for c in _digit_candidates(mask_escapes(message["text"]), idx) if c.value)
    return values




def parse_number(raw: str) -> float | None:
    """'30 000' -> 30000, '12,5' -> 12.5, '30.000' -> 30000, '1.000.000' -> 1e6."""
    s = re.sub(_SPACE, "", raw)
    parts = re.split(r"[.,]", s)
    if len(parts) == 1:
        return float(parts[0])
    if len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:]):
        return float("".join(parts))  # точка/запятая — разделитель тысяч
    if len(parts) == 2:
        return float(f"{parts[0]}.{parts[1]}")  # десятичная дробь
    return None


def unit_multiplier(unit: str | None) -> float:
    if not unit:
        return 1.0
    u = unit.lower()
    if u.startswith("кк") or re.match(r"млн|мил|лям|мл|м\b|м\.|м$", u):
        return 1e6
    if re.match(r"тыс|тыщ|т|к|k", u):
        return 1e3
    return 1.0


def _digit_candidates(text: str, idx: int) -> list[Candidate]:
    found = []
    matches = list(_DIGIT_PRICE.finditer(text))
    for i, m in enumerate(matches):
        unit = m.group("unit")
        prev_m = matches[i - 1] if i > 0 else None
        next_m = matches[i + 1] if i + 1 < len(matches) else None

        # Нижняя граница диапазона («30» в «30-50 тысяч») — не кандидат.
        if next_m and not unit and _RANGE_DASH.match(text[m.end() : next_m.start()]):
            continue
        is_range_upper = bool(prev_m and _RANGE_DASH.match(text[prev_m.end() : m.start()]))

        number = parse_number(m.group("num"))
        multiplier = unit_multiplier(unit)
        value = None if number is None else number * multiplier
        common = dict(
            message_index=idx,
            is_range_upper=is_range_upper,
            has_multiplier=multiplier > 1,
            has_currency=bool(unit and re.search(_CURRENCY, unit, re.IGNORECASE)),
        )
        found.append(Candidate(text=m.group(0), start=m.start(), end=m.end(), value=value, **common))

        # «1 млн 200» — дополнительно предлагаем составной кандидат.
        if unit and _MILLION_UNIT.match(unit):
            tail = _COMPOSITE_TAIL.match(text[m.end() :])
            if tail:
                end = m.end() + tail.end()
                found.append(
                    Candidate(text=text[m.start() : end], start=m.start(), end=end,
                              value=value, is_composite=True, **common)
                )
    return found


def _word_candidates(text: str, idx: int) -> list[Candidate]:
    found = []
    for m in _WORD_PRICE.finditer(text):
        lowered = m.group(0).lower()
        magnitude = next((v for stem, v in _WORD_MAGNITUDE.items() if stem in lowered), None)
        found.append(
            Candidate(
                text=m.group(0),
                message_index=idx,
                start=m.start(),
                end=m.end(),
                value=magnitude,
                is_word=True,
                has_multiplier=magnitude is not None and magnitude >= 1e3,
                has_currency=bool(re.search(r"руб|доллар", lowered)),
            )
        )
    return found


def _with_dot_variants(candidates: list[Candidate]) -> list[Candidate]:
    """Разметка непоследовательна: «25тр.» обычно размечено как «25тр», а «т.р.»
    бывает и с точкой, и без. Даём оба варианта, выбирает модель."""
    result = []
    for c in candidates:
        result.append(c)
        if c.text.endswith(".") and len(c.text) > 1:
            result.append(
                replace(c, text=c.text[:-1], end=c.end - 1, dot_stripped=True)
            )
    return result


# Дополнительные кандидаты для редких форм записи, добавляются поверх основных.

_NUM_EXT = (
    rf"\d{{4}}(?:{_SPACE}\d{{3}})+"                    # «1300 000»
    rf"|\d{{1,3}}[.,]\d{{3}}(?:{_SPACE}\d{{3}})+"      # «1,150 000», «4.900 000»
    rf"|\d{{1,3}}:\d{{3}}"                             # «500:000»
    rf"|\d{{1,3}}{_SPACE}?\.{_SPACE}\d{{3}}"           # «70. 000», «140 . 000»
    rf"|\d{{1,3}}[’']\d{{3}}"                          # «1’850»
)
_MULT_TYPO = r"тысч\w*|тыч\w*|тч|т[иы]с\w*|тсч|тиш|тыр|тым"
_CUR_EXT = rf"{_CURRENCY}|рэ|лур|дирхам\w*"
_MULT_ALL = rf"{_MULTIPLIER}|{_MULT_TYPO}"
# множитель, затем валюта через точку/пробел: «мил.рублей», «2м. Рублей», «1.2 мл.р»
_UNIT_EXT = rf"(?:{_MULT_ALL})(?:\.?{_SPACE}?(?:{_CUR_EXT}))?|(?:{_CUR_EXT})"

_NEW_NUM = re.compile(
    rf"(?<![\d.,:])(?P<num>{_NUM_EXT})(?:{_SPACE}?(?P<unit>{_UNIT_EXT})(?!\w))?(?![\d])", re.I)
_TYPO_UNIT = re.compile(
    rf"(?<![\d.,])(?P<num>{_NUMBER})(?:{_SPACE}?(?P<unit>(?:{_MULT_TYPO})(?:\.?{_SPACE}?(?:{_CUR_EXT}))?|рэ|лур|дирхам\w*))(?!\w)", re.I)
# «70.тр», «105.тыс»
_DOT_UNIT = re.compile(rf"(?<![\d.,])(?P<num>\d+)\.(?P<unit>(?:{_MULT_ALL})(?:\.?{_SPACE}?(?:{_CUR_EXT}))?)(?!\w)", re.I)
# «1,6 мил.», «5мил. Рублей», «2м. Рублей»
_UNIT_DOT = re.compile(
    rf"(?<![\d.,])(?P<num>{_NUMBER}){_SPACE}?(?P<unit>(?:мил+|млн|м|мл|тыс|т)\.(?:{_SPACE}?(?:руб\w*|р)\.?)?)(?!\w)", re.I)
# «тысяч 10», «Тыс 50», «лям 150», «миллион 300»
_WORD_NUM = re.compile(
    rf"(?<!\d)(?<!\d{_SPACE})(?<!\w)(?P<w>тысяч[аиу]?|тыс\.?|лям|миллион|мил){_SPACE}+(?P<num>\d{{1,3}})(?![\d.,]?\d)(?![\w])", re.I)
# суффиксы, которые разметка нередко включает в ответ
_SUFFIX = re.compile(rf"^(?:{_SPACE}?/{_SPACE}?(?:мес(?:яц)?|м2|час|сут\w*)|{_SPACE}?нал\b|{_SPACE}?\+{_SPACE}?(?:ку|коммуналка)\b)", re.I)


def parse_number_ext(raw: str) -> float | None:
    """Как parse_number, но понимает «1300 000», «500:000», «70. 000», «1’850»."""
    s = re.sub(rf"{_SPACE}", " ", raw)
    if re.search(r"[ :’']|\. ", s) or re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s.replace(" ", "")):
        digits = re.sub(r"[^\d]", "", s)
        return float(digits) if digits else None
    return parse_number(raw)


def _make(text: str, idx: int, start: int, end: int, value: float | None, kind: str, **flags) -> Candidate:
    return Candidate(text=text[start:end], message_index=idx, start=start, end=end, value=value, kind=kind, **flags)


def _extra_candidates(text: str, idx: int, base: list[Candidate]) -> list[Candidate]:
    """Кандидаты в редких формах записи и варианты границ уже найденных кандидатов."""
    out: list[Candidate] = []

    def add_number(m: re.Match, kind: str) -> None:
        unit = m.group("unit")
        number = parse_number_ext(m.group("num"))
        multiplier = unit_multiplier(unit)
        value = None if number is None else number * multiplier
        has_currency = bool(unit and re.search(_CUR_EXT, unit, re.I))
        out.append(_make(text, idx, m.start(), m.end(), value, kind,
                         has_multiplier=multiplier > 1, has_currency=has_currency))
        if unit:  # и вариант без единицы
            out.append(_make(text, idx, m.start(), m.start("num") + len(m.group("num")), number, "nounit"))

    for pattern, kind in [(_NEW_NUM, "num"), (_TYPO_UNIT, "typo"), (_DOT_UNIT, "dotunit"), (_UNIT_DOT, "unitdot")]:
        for m in pattern.finditer(text):
            add_number(m, kind)

    # «тысяч 10» = 10 000, «лям 150» = 1 150 000
    for m in _WORD_NUM.finditer(text):
        n = float(m.group("num"))
        value = 1e6 + n * 1e3 if m.group("w").lower().startswith(("лям", "мил")) else n * 1e3
        out.append(_make(text, idx, m.start(), m.end(), value, "wordnum", is_composite=True, has_multiplier=True))

    pool = base + out
    # Вариант с суффиксом «/мес», «нал», «+ку»: разметка нередко включает его в ответ.
    for c in pool:
        suffix = None if c.is_word else _SUFFIX.match(text[c.end:])
        if suffix:
            out.append(replace(c, text=c.text + suffix.group(0), end=c.end + suffix.end(), kind="suffix"))
    # «300 000 т» -> ещё и «300 000» (только для больших сумм).
    for c in pool:
        bare = re.fullmatch(rf"(.*\d){_SPACE}т", c.text)
        if bare and (c.value or 0) >= 1e6:
            out.append(replace(c, text=bare.group(1), end=c.start + len(bare.group(1)),
                               value=c.value / 1e3, has_multiplier=False, kind="bare_t"))
    return out


def _dedupe(cands: list[Candidate]) -> list[Candidate]:
    """Один кандидат на каждую пару (start, end); порядок — по позиции в реплике."""
    seen, res = set(), []
    for c in sorted(cands, key=lambda c: (c.start, -c.end)):
        key = (c.start, c.end)
        if key in seen:
            continue
        seen.add(key)
        res.append(c)
    return res
