"""Траектория торга: суммы покупателя и продавца по времени.

Сравнивает кандидата с суммами продавца до и после него (с приведением масштаба «350» / «350 000»),
с прошлыми и будущими суммами покупателя; кто первым назвал сумму, сходится ли торг.
"""

from __future__ import annotations

import math

from .candidates import Candidate
from .context import looks_like_phone_or_id, looks_like_year


def _plausible(c) -> bool:
    return bool(c.value) and c.value >= 10 and not looks_like_year(c) and not looks_like_phone_or_id(c)


def _same_scale(a: float, b: float) -> float | None:
    """Приводит b к масштабу a (×1000 / ÷1000), если так отношение ближе к 1; возвращает b'."""
    best = None
    for k in (1, 1000, 1e-3, 1e6, 1e-6):
        x = b * k
        if best is None or abs(math.log(x / a)) < abs(math.log(best / a)):
            best = x
    return best


def trajectory_features(cands: list[Candidate], i: int, seller: list[tuple[int, float]]) -> dict:
    """seller — суммы продавца [(номер реплики, значение)] в порядке диалога (dialog_context._seller_numbers)."""
    c = cands[i]
    v = c.value or 0.0
    buyer = [(o.message_index, o.value) for o in cands if _plausible(o)]
    f = {}
    if v <= 0:
        v = 1.0
    s_before = [s for k, s in seller if k < c.message_index]
    s_after = [s for k, s in seller if k > c.message_index]
    b_before = [b for k, b in buyer if k < c.message_index]
    b_after = [b for k, b in buyer if k > c.message_index]

    def lr(x):
        return math.log10(_same_scale(v, x) / v)

    # Совпадение с суммой продавца ДО кандидата (покупатель цитирует цену продавца)
    # и ПОСЛЕ (продавец повторяет предложение покупателя: «зачем продавать за 1.4?»).
    eq = lambda s: abs(s / v - 1) < 1e-6  # noqa: E731
    eq_sc = lambda s: abs(_same_scale(v, s) / v - 1) < 1e-6  # noqa: E731
    f["t_seller_same_before"] = float(any(eq(s) for s in s_before))
    f["t_seller_same_after"] = float(any(eq(s) for s in s_after))
    f["t_seller_scaled_before"] = float(any(eq_sc(s) for s in s_before))
    f["t_seller_scaled_after"] = float(any(eq_sc(s) for s in s_after))
    f["t_first_seller_lr"] = lr(seller[0][1]) if seller else 0.0
    f["t_last_seller_before_lr"] = lr(s_before[-1]) if s_before else 0.0
    f["t_first_seller_after_lr"] = lr(s_after[0]) if s_after else 0.0
    f["t_last_seller_lr"] = lr(seller[-1][1]) if seller else 0.0
    f["t_n_seller_before"] = len(s_before)
    f["t_n_seller_after"] = len(s_after)
    f["t_n_buyer_before"] = len(b_before)
    f["t_n_buyer_after"] = len(b_after)
    # Масштаб: кандидат в 0.3–1.5 от какой-либо суммы продавца (после приведения к масштабу).
    near = [x for x in (_same_scale(v, s) for _, s in seller) if 0.3 <= x / v <= 3.5]
    f["t_n_seller_near"] = len(near)
    f["t_below_seller_near"] = float(bool(near) and all(x >= v for x in near))
    f["t_scaled_match"] = float(any(abs(_same_scale(v, s) / v - 1) < 1e-6 and abs(s / v - 1) > 1e-6 for _, s in seller))
    # Сходящийся торг: раньше покупатель называл меньше, продавец — больше.
    bb = [_same_scale(v, b) for b in b_before]
    f["t_buyer_prev_lower"] = float(any(0.3 <= b / v < 1 for b in bb))
    f["t_buyer_prev_higher"] = float(any(1 < b / v <= 3 for b in bb))
    f["t_converge"] = float(any(0.3 <= b / v < 1 for b in bb) and any(1 < _same_scale(v, s) / v <= 3 for s in s_before))
    ba = [_same_scale(v, b) for b in b_after]
    f["t_buyer_later_higher_near"] = float(any(1 < b / v <= 2 for b in ba))
    f["t_buyer_later_lower_near"] = float(any(0.5 <= b / v < 1 for b in ba))
    f["t_buyer_later_same"] = float(any(abs(b / v - 1) < 1e-6 for b in ba))
    # Ответ продавца суммой между v и его прошлой ценой — встречное предложение.
    if s_after and s_before:
        a, p = _same_scale(v, s_after[0]), _same_scale(v, s_before[-1])
        f["t_counter"] = float(v < a < p or abs(a - p) < 1e-9 and a > v)
    else:
        f["t_counter"] = -1.0
    # Кто первым назвал сумму.
    first_b = buyer[0][0] if buyer else 10**6
    first_s = seller[0][0] if seller else 10**6
    f["t_buyer_named_first"] = float(first_b < first_s)
    f["t_is_first_buyer_value"] = float(bool(buyer) and c.message_index == first_b)
    f["t_is_last_buyer_msg_value"] = float(bool(buyer) and c.message_index == buyer[-1][0])
    # Ранг среди «правдоподобных» сумм покупателя в масштабе продавца.
    vals = [b for _, b in buyer]
    f["t_rank_plausible"] = float(sum(b > v for b in vals)) if _plausible(c) else -1.0
    f["t_n_plausible"] = len(vals)
    f["t_n_distinct_plausible"] = len(set(vals))
    f["t_is_plausible"] = float(_plausible(c))
    return f


