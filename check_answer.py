"""Проверка answer.csv перед отправкой.

    python check_answer.py                 # answer.csv в корне
    python check_answer.py path/to/file.csv

Проверяет формат и печатает долю NONE по вертикалям рядом с долей в train.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def check(path: Path) -> list[str]:
    problems = []
    raw = path.read_bytes()
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        problems.append("файл не в UTF-8")

    answer = pd.read_csv(path, dtype=str, keep_default_na=False)
    test = pd.read_csv(ROOT / "test.csv", dtype=str, keep_default_na=False)

    if list(answer.columns) != ["chat_id", "target_price"]:
        problems.append(f"колонки {list(answer.columns)}, нужны ['chat_id', 'target_price']")
        return problems
    if len(answer) != len(test):
        problems.append(f"{len(answer)} строк, в test.csv {len(test)}")
    dup = answer.chat_id[answer.chat_id.duplicated()]
    if len(dup):
        problems.append(f"повторяются chat_id: {dup.head().tolist()}")
    missing = set(test.chat_id) - set(answer.chat_id)
    extra = set(answer.chat_id) - set(test.chat_id)
    if missing:
        problems.append(f"нет {len(missing)} chat_id из test.csv, например {sorted(missing)[:3]}")
    if extra:
        problems.append(f"{len(extra)} лишних chat_id, например {sorted(extra)[:3]}")
    empty = answer.target_price.str.strip() == ""
    if empty.any():
        problems.append(f"{int(empty.sum())} пустых ответов, вместо них нужен NONE")
    lower_none = answer.target_price.str.lower().eq("none") & answer.target_price.ne("NONE")
    if lower_none.any():
        problems.append(f"{int(lower_none.sum())} ответов none не в верхнем регистре")
    return problems


def none_shares(path: Path) -> pd.DataFrame:
    answer = pd.read_csv(path, dtype=str, keep_default_na=False)
    test = pd.read_csv(ROOT / "test.csv", dtype=str, keep_default_na=False)
    train = pd.read_csv(ROOT / "train.csv", dtype=str, keep_default_na=False)
    merged = test[["chat_id", "vertical"]].merge(answer, on="chat_id")
    return pd.DataFrame({
        "NONE в ответе": merged.groupby("vertical").target_price.apply(lambda s: (s == "NONE").mean()),
        "NONE в train": train.groupby("vertical").target.apply(lambda s: (s == "NONE").mean()),
    }).round(3)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "answer.csv"
    problems = check(path)
    if problems:
        print(f"{path}: найдены проблемы")
        for p in problems:
            print("  -", p)
        return 1
    rows = len(pd.read_csv(path, dtype=str))
    print(f"{path}: {rows} строк, формат в порядке")
    print(none_shares(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
