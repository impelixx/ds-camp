"""Загрузка CSV с диалогами."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")


def load_dialogs(path: str | Path) -> pd.DataFrame:
    """Читает CSV, сохраняя chat_id и target строками, и разбирает payload в список реплик."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["messages"] = df["payload"].map(json.loads)
    return df
