"""Метрика соревнования: макро-F1 по вертикалям с точным совпадением текста цены."""

from __future__ import annotations

from collections.abc import Sequence

from .data import NONE


def f1_exact(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """F1 = 2C / (P + T), где NONE с обеих сторон не влияет ни на один счётчик."""
    predicted = sum(p != NONE for p in y_pred)
    target = sum(t != NONE for t in y_true)
    correct = sum(t != NONE and t == p for t, p in zip(y_true, y_pred))
    if predicted + target == 0:
        return 1.0
    return 2 * correct / (predicted + target)
