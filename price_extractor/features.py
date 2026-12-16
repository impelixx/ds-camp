"""Признаки кандидата для ранжирующей модели.

Каждый кандидат описывается:
  * числовыми признаками (значение, единицы, позиция в диалоге, сравнение
    с другими кандидатами и с ценами продавца);
  * признаками выбора между вариантами записи одного числа («3млн.» / «3млн»);
  * признаками всего диалога и реакции продавца (dialog_context.py);
  * словами слева и справа от него (мешок слов через хеширование).
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from .candidates import Candidate, extract_candidates, mask_escapes, seller_values
from .context import (
    NOT_PRICE_AFTER,
    NOT_PURCHASE_BEFORE,
    OFFER_WORDS,
    is_offer_context,
    left_context,
    looks_like_phone_or_id,
    looks_like_year,
    right_context,
)
from .data import NONE, VERTICALS
from .dialog_context import _seller_numbers, candidate_level, dialog_level
from .trajectory import trajectory_features

_TOKEN = re.compile(r"\w+|[?!₽$€:/+%-]")
# «За 4000 не готов», «дорого за 300000», «много»: покупатель отвергает сумму, а не предлагает.
_REJECTION = re.compile(r"\bне\s+(?:готов\w*|могу|возьм\w*|куплю|интерес\w*|устраива\w*)|дорог\w*|много|завышен\w*", re.I)


def build_candidate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на кандидата: chat_id, vertical, текст, метка и все признаки."""
    rows = []
    has_target = "target" in df.columns
    for row in df.itertuples(index=False):
        messages = row.messages
        candidates = extract_candidates(messages)
        if not candidates:
            continue
        dialog = _DialogContext.of(messages, candidates)
        for i, c in enumerate(candidates):
            feats = _all_features(messages, c, i, candidates, dialog)
            feats.update(
                chat_id=row.chat_id,
                vertical=row.vertical,
                text=c.text,
                left=left_context(messages, c, 60),
                right=right_context(messages, c, 60),
                label=int(has_target and c.text == row.target),
            )
            rows.append(feats)
    return pd.DataFrame(rows)


class _DialogContext:
    """То, что считается один раз на диалог и нужно признакам каждого кандидата."""

    def __init__(self, values, seller_said, n_buyer, dialog_feats, seller_amounts, seller_seq):
        self.values, self.max_value = values, max(values)
        self.seller_seq = seller_seq  # [(номер реплики, сумма)] продавца по порядку — для trajectory.py
        self.seller_said, self.n_buyer = seller_said, n_buyer
        self.dialog_feats, self.seller_amounts = dialog_feats, seller_amounts

    @classmethod
    def of(cls, messages: list[dict], candidates: list[Candidate]) -> "_DialogContext":
        dialog_feats, seller_amounts = dialog_level(messages)
        return cls(
            values=[c.value or 0.0 for c in candidates],
            seller_said=seller_values(messages),
            n_buyer=sum(not m["side"] for m in messages),
            dialog_feats=dialog_feats,
            seller_amounts=seller_amounts,
            seller_seq=[(k, v) for k, m in enumerate(messages) if m["side"] for v in _seller_numbers(m["text"], k)],
        )


def _all_features(messages, c: Candidate, i: int, candidates: list[Candidate], dialog: _DialogContext) -> dict:
    return {
        **_candidate_features(
            messages, c, i, candidates, dialog.values, dialog.max_value, dialog.seller_said, dialog.n_buyer
        ),
        **_variant_features(messages, c, candidates),
        **dialog.dialog_feats,
        **candidate_level(messages, c, dialog.seller_amounts),
        **trajectory_features(candidates, i, dialog.seller_seq),
    }


def _candidate_features(messages, c: Candidate, i, candidates, values, max_value, seller_said: set[float], n_buyer) -> dict:
    message = mask_escapes(messages[c.message_index]["text"])
    left, right = left_context(messages, c, 30), right_context(messages, c, 30)
    value = c.value or 0.0
    seller_before = any(m["side"] for m in messages[: c.message_index])
    buyer_index = sum(not m["side"] for m in messages[: c.message_index])
    same_text_count = sum(o.text == c.text for o in candidates)
    return {
        "log_value": math.log10(value + 1),
        "value_is_max": float(value == max_value and value > 0),
        "value_to_max": value / max_value if max_value else 0.0,
        "value_rank": sum(v > value for v in values),
        "n_candidates": len(candidates),
        "cand_position": i / len(candidates),
        "is_last_candidate": float(i == len(candidates) - 1),
        "same_text_count": same_text_count,
        "buyer_msg_position": buyer_index / max(n_buyer, 1),
        "message_index": c.message_index,
        "seller_spoke_before": float(seller_before),
        "seller_said_same_value": float(value in seller_said),
        "seller_said_value_x1000": float(value * 1000 in seller_said or value / 1000 in seller_said),
        "rejection_nearby": float(bool(_REJECTION.search(left) or _REJECTION.search(right))),
        "same_value_later": float(sum(v == value for v in values[i + 1 :])),
        "larger_value_later": float(any(v > value for v in values[i + 1 :])),
        "is_word": float(c.is_word),
        "word_has_magnitude": float(c.is_word and c.value is not None),
        "is_range_upper": float(c.is_range_upper),
        "is_composite": float(c.is_composite),
        "dot_stripped": float(c.dot_stripped),
        "ends_with_dot": float(c.text.endswith(".")),
        "has_multiplier": float(c.has_multiplier),
        "has_currency": float(c.has_currency),
        "n_chars": len(c.text),
        "n_digits": sum(ch.isdigit() for ch in c.text),
        "is_round": float(value > 0 and value == round(value, -int(math.log10(value)) if value >= 1 else 0)),
        "has_decimal": float(bool(re.search(r"\d[.,]\d{1,2}(?!\d)", c.text))),
        "is_year": float(looks_like_year(c)),
        "is_phone": float(looks_like_phone_or_id(c)),
        "not_price_after": float(bool(NOT_PRICE_AFTER.match(right_context(messages, c)))),
        "not_purchase_before": float(bool(NOT_PURCHASE_BEFORE.search(left_context(messages, c)))),
        "offer_word_left": float(bool(OFFER_WORDS.search(left))),
        "offer_word_right": float(bool(OFFER_WORDS.search(right))),
        "offer_context": float(is_offer_context(messages, c)),
        "message_is_only_price": float(message.strip(" ?!.,)\n") == c.text.strip(".")),
        "question_in_message": float("?" in message),
        "message_len": len(message),
        "glued_left": float(c.start > 0 and message[c.start - 1].isalpha()),
        "glued_right": float(c.end < len(message) and message[c.end].isalpha()),
        **{f"vertical_{v}": 0.0 for v in VERTICALS},
    }



KINDS = ("extra", "num", "typo", "dotunit", "unitdot", "wordnum", "suffix", "bare_t", "nounit")


def _after_class(s: str) -> float:
    """0 — конец реплики, 1 — пробел, 2 — пунктуация, 3 — буква, 4 — цифра."""
    if not s:
        return 0.0
    ch = s[0]
    if ch.isspace():
        return 1.0
    if ch.isalpha():
        return 3.0
    if ch.isdigit():
        return 4.0
    return 2.0


def _variant_features(messages: list[dict], c: Candidate, candidates: list[Candidate]) -> dict:
    """Выбор между вариантами записи одного числа: «3млн.» / «3млн», «300 000» / «300 000 т».

    Разметка непоследовательна (финальная точка, отдельная «т»), поэтому кандидаты
    генерируются во всех вариантах, а модель учится выбирать по этим признакам.
    """
    msg = mask_escapes(messages[c.message_index]["text"])
    after = msg[c.end:]
    over = [o for o in candidates if o is not c and o.message_index == c.message_index
            and o.start < c.end and c.start < o.end]
    same_val = [o for o in over if o.value == c.value]
    longer = [o for o in over if o.start <= c.start and o.end >= c.end and (o.end - o.start) > (c.end - c.start)]
    shorter = [o for o in over if o.start >= c.start and o.end <= c.end and (o.end - o.start) < (c.end - c.start)]
    kind = getattr(c, "kind", "")
    # точка после кандидата: конец предложения (дальше пробел + заглавная/конец) или сокращение
    dot_after = after[:1] == "."
    sentence_dot = dot_after and (len(after) == 1 or re.match(r"\.\s*(?:[A-ZА-ЯЁ]|$)", after) is not None)
    last_unit = re.sub(r"[\d\s.,]+", " ", c.text).strip().lower()
    return {
        "v2_n_overlap": float(len(over)),
        "v2_n_overlap_same_value": float(len(same_val)),
        "v2_is_trimmed": float(bool(longer)),          # есть более длинный вариант того же места
        "v2_is_extended": float(bool(shorter)),       # есть более короткий вариант
        "v2_after_class": _after_class(after),
        "v2_dot_after": float(dot_after),
        "v2_sentence_dot_after": float(sentence_dot),
        "v2_text_ends_with_dot_before_space": float(c.text.endswith(".") and (after[:1].isspace() or not after)),
        "v2_space_before_unit": float(bool(re.search(r"\d\s+\D", c.text))),
        "v2_unit_len": float(len(last_unit)),
        "v2_unit_internal_dot": float("." in c.text.rstrip(".") and not re.search(r"\d\.\d", c.text)),
        **{f"v2_kind_{k}": float(kind == k) for k in KINDS},
    }


class ContextVectorizer:
    """Мешок слов из левого и правого контекста + сам текст кандидата (по форме)."""

    def __init__(self, n_features: int = 2**16):
        self._hasher = HashingVectorizer(
            n_features=n_features, analyzer=lambda doc: doc, alternate_sign=False, norm=None
        )

    def transform(self, table: pd.DataFrame) -> sparse.csr_matrix:
        docs = [
            self._tokens(left, right, text, vertical)
            for left, right, text, vertical in zip(table["left"], table["right"], table["text"], table["vertical"])
        ]
        return self._hasher.transform(docs).tocsr()

    @staticmethod
    def _tokens(left: str, right: str, text: str, vertical: str) -> list[str]:
        lt = _TOKEN.findall(left.lower())[-5:]
        rt = _TOKEN.findall(right.lower())[:5]
        shape = re.sub(r"\d+", "9", text.lower())
        tokens = [f"L:{t}" for t in lt] + [f"R:{t}" for t in rt]
        tokens += [f"L1:{t}" for t in lt[-1:]] + [f"R1:{t}" for t in rt[:1]]
        tokens += [f"L2:{' '.join(lt[-2:])}", f"R2:{' '.join(rt[:2])}"]
        tokens += [f"SHAPE:{shape}", f"V:{vertical}", f"V:{vertical}|L1:{lt[-1] if lt else ''}"]
        return tokens


def dense_matrix(table: pd.DataFrame) -> np.ndarray:
    """Числовые признаки; вертикаль кодируется one-hot."""
    table = table.copy()
    for v in VERTICALS:
        table[f"vertical_{v}"] = (table["vertical"] == v).astype(float)
    return table[DENSE_COLUMNS].to_numpy(dtype=np.float32)


DENSE_COLUMNS: list[str] = []  # заполняется ниже по ключам _all_features


def _init_dense_columns() -> None:
    dummy = Candidate(text="1", message_index=0, start=0, end=1, value=1.0)
    msgs = [{"side": False, "text": "1"}]
    DENSE_COLUMNS.extend(_all_features(msgs, dummy, 0, [dummy], _DialogContext.of(msgs, [dummy])).keys())


_init_dense_columns()


def select_per_dialog(table: pd.DataFrame, scores: np.ndarray, thresholds: dict[str, float]) -> dict[str, str]:
    """Для каждого диалога — кандидат с наибольшим скором, если скор выше порога вертикали."""
    t = table[["chat_id", "vertical", "text"]].assign(score=scores)
    best = t.loc[t.groupby("chat_id")["score"].idxmax()]
    return {
        row.chat_id: (row.text if row.score >= thresholds.get(row.vertical, 0.5) else NONE)
        for row in best.itertuples(index=False)
    }
