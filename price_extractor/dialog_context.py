"""Признаки всего диалога и реакции продавца на кандидата.

Помогают решению «покупатель назвал цену / NONE» — главному источнику ошибок
(особенно в Services: выкуп авто, услуги, где роли покупателя и продавца размыты).
"""

from __future__ import annotations

import math
import re

from .candidates import Candidate, _digit_candidates, mask_escapes

_W = re.IGNORECASE

# Покупатель спрашивает цену («сколько», «какая цена»).
ASK_PRICE = re.compile(r"сколько|скок|какая\s+цена|по\s+чем|почем|стоимост|цена\s*\?|прайс|расцен", _W)
# Продавец просит покупателя назвать цену («ваша цена», «за сколько возьмёте», «предложите»).
SELLER_ASKS_OFFER = re.compile(
    r"ваш[аеу]?\s+(?:цен|предлож|бюджет|сумм)|предлагайте|предложите|за\s+сколько|рассчитываете|бюджет"
    r"|какую\s+(?:цену|сумму)|сколько\s+(?:готовы|предлож|хотите|дадите|бы\s+хотели)|ваше\s+предложение|предлагаете", _W)
# Выкуп / оценка: покупатель в роли продавца вещи (Services, Transport).
BUYOUT = re.compile(r"выкуп|оценк|оцени|продать|продаю|продам|срочн\w*\s+выкуп|автовыкуп|скупк|скупаем|купим", _W)
# Аренда / работа.
RENT = re.compile(r"аренд|сним|сдаете|сдаёте|сдается|сдаётся|в\s+месяц|посуточ|залог|депозит|коммунал", _W)
JOB = re.compile(r"ваканси|зарплат|оплата\s+труда|смен[аыу]|график|подработ|резюме", _W)
SERVICE = re.compile(r"уборк|мастер|ремонт|работ[аы]|услуг|сделать|выезд|материал", _W)
# Реакция продавца на предложение.
AGREE = re.compile(r"^\s*(?:да|ок|окей|хорошо|давайте|договорились|согласен|согласна|можно|забирайте|приезжайте|идет|идёт|пойдет|пойдёт|подходит|устраивает|без\s+проблем|ладно|го)\b|👍|🤝|\\ud83d\\udc4d|\\ud83e\\udd1d", _W)
REFUSE = re.compile(r"^\s*нет\b|\bне\s+(?:могу|отдам|получится|продам|устраивает|подходит|вариант)|\bмало\b|\bдешево\b|\bнизк|\bне\s+торг|\bторга\s+нет|\bбез\s+торга", _W)
TRADE = re.compile(r"торг|уступ|скидк|подвин|договоримся|обсуд", _W)

KEYS = ["ask_price", "seller_asks_offer", "buyout", "rent", "job", "service", "trade"]
REGEXES = [ASK_PRICE, SELLER_ASKS_OFFER, BUYOUT, RENT, JOB, SERVICE, TRADE]


def _seller_numbers(text: str, idx: int) -> list[float]:
    return [c.value for c in _digit_candidates(mask_escapes(text), idx) if c.value and c.value >= 10 and not (1950 <= c.value <= 2035 and c.text.isdigit())]


def dialog_level(messages: list[dict]) -> tuple[dict, list[float]]:
    """Признаки диалога целиком и список сумм, которые называл продавец."""
    buyer = [mask_escapes(m["text"]) for m in messages if not m["side"]]
    seller = [mask_escapes(m["text"]) for m in messages if m["side"]]
    b_all, s_all = "\n".join(buyer), "\n".join(seller)
    s_vals = [v for i, m in enumerate(messages) if m["side"] for v in _seller_numbers(m["text"], i)]
    f = {
        "d_n_msgs": len(messages),
        "d_n_buyer": len(buyer),
        "d_n_seller": len(seller),
        "d_buyer_first": float(bool(messages) and not messages[0]["side"]),
        "d_buyer_chars": len(b_all),
        "d_seller_chars": len(s_all),
        "d_seller_n_values": len(s_vals),
        "d_seller_max_log": math.log10(max(s_vals) + 1) if s_vals else -1.0,
        "d_seller_min_log": math.log10(min(s_vals) + 1) if s_vals else -1.0,
        "d_buyer_images": sum("<IMAGE>" in t for t in buyer),
        "d_seller_images": sum("<IMAGE>" in t for t in seller),
    }
    for key, rx in zip(KEYS, REGEXES):
        f[f"d_b_{key}"] = len(rx.findall(b_all))
        f[f"d_s_{key}"] = len(rx.findall(s_all))
    return f, s_vals


def candidate_level(messages: list[dict], c: Candidate, s_vals: list[float]) -> dict:
    """Реакция продавца до и после кандидата и сравнение с его ценами."""
    v = c.value or 0.0
    lv = math.log10(v + 1)
    # Следующая реплика продавца после реплики с кандидатом и предыдущая.
    nxt = next((i for i in range(c.message_index + 1, len(messages)) if messages[i]["side"]), None)
    prv = next((i for i in range(c.message_index - 1, -1, -1) if messages[i]["side"]), None)
    f = {
        "c_next_seller_exists": float(nxt is not None),
        "c_next_seller_gap": (nxt - c.message_index) if nxt is not None else -1,
        "c_buyer_msgs_after": sum(not m["side"] for m in messages[c.message_index + 1 :]),
        "c_seller_msgs_after": sum(m["side"] for m in messages[c.message_index + 1 :]),
    }
    if nxt is not None:
        t = mask_escapes(messages[nxt]["text"])
        nv = _seller_numbers(t, nxt)
        f.update(
            c_next_agree=float(bool(AGREE.search(t))),
            c_next_refuse=float(bool(REFUSE.search(t))),
            c_next_trade=float(bool(TRADE.search(t))),
            c_next_len=len(t),
            c_next_has_num=float(bool(nv)),
            c_next_num_gt=float(any(x > v * 1.001 for x in nv)),
            c_next_num_eq=float(any(abs(x - v) <= 1e-6 * max(v, 1) for x in nv)),
            c_next_num_logratio=(math.log10(max(nv) + 1) - lv) if nv else 0.0,
        )
    else:
        f.update(c_next_agree=-1.0, c_next_refuse=-1.0, c_next_trade=-1.0, c_next_len=-1, c_next_has_num=-1.0,
                 c_next_num_gt=-1.0, c_next_num_eq=-1.0, c_next_num_logratio=0.0)
    if prv is not None:
        t = mask_escapes(messages[prv]["text"])
        pv = _seller_numbers(t, prv)
        f.update(
            c_prev_asks_offer=float(bool(SELLER_ASKS_OFFER.search(t))),
            c_prev_has_num=float(bool(pv)),
            c_prev_num_logratio=(math.log10(max(pv) + 1) - lv) if pv else 0.0,
            c_prev_buyout=float(bool(BUYOUT.search(t))),
        )
    else:
        f.update(c_prev_asks_offer=-1.0, c_prev_has_num=-1.0, c_prev_num_logratio=0.0, c_prev_buyout=-1.0)
    # Сравнение со всеми ценами продавца.
    if s_vals and v > 0:
        ratios = [math.log10(x + 1) - lv for x in s_vals]
        f.update(
            c_seller_closest_logratio=min(ratios, key=abs),
            c_seller_max_logratio=max(ratios),
            c_below_all_seller=float(all(x > v for x in s_vals)),
            c_seller_within_50=float(any(0.5 <= x / v <= 2 for x in s_vals)),
        )
    else:
        f.update(c_seller_closest_logratio=0.0, c_seller_max_logratio=0.0, c_below_all_seller=-1.0, c_seller_within_50=-1.0)
    # Сама реплика покупателя: просил ли он цену у продавца в этой же реплике.
    msg = mask_escapes(messages[c.message_index]["text"])
    f["c_msg_ask_price"] = float(bool(ASK_PRICE.search(msg)))
    f["c_msg_buyout"] = float(bool(BUYOUT.search(msg)))
    f["c_msg_n_numbers"] = len(_digit_candidates(msg, c.message_index))
    return f
