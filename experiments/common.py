"""train+val целиком, фиксированные 5 фолдов и загрузка оценок моделей из кэша.

Фолды стратифицированы по вертикали и наличию цены. Все модели обучаются на одних и тех же
фолдах, поэтому их out-of-fold оценки можно подавать в бустинг без утечки.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from price_extractor.data import NONE, load_dialogs  # noqa: E402

CACHE = ROOT / "artifacts" / "cache"
N_FOLDS = 5


def load_all() -> pd.DataFrame:
    return pd.concat([load_dialogs(ROOT / "train.csv"), load_dialogs(ROOT / "val.csv")], ignore_index=True)


def folds(data: pd.DataFrame) -> list[tuple]:
    strata = data["vertical"] + (data["target"] != NONE).astype(str)
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=0).split(data, strata))


def _logit(p):
    import numpy as np

    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_extra(names: list[str], test: bool = False):
    """Признаки-стекинг из кэшей OOF: BERT (вероятность -> логит) и LLM (уже лог-вероятности, 2 столбца).

    test=True — соответствующие оценки теста (`<имя>_test.npy` для BERT, `llm_<tag>_test.npy` для LLM).
    """
    import numpy as np

    cols = []
    for name in names:
        if name.startswith("llm_"):
            path = CACHE / (name.replace("_oof.npy", "_test.npy") if test else name)
            cols.append(np.load(path).reshape(len(np.load(path)), -1))
        else:
            path = CACHE / (name.replace(".npy", "_test.npy") if test else name)
            cols.append(_logit(np.load(path))[:, None])
    return np.hstack(cols) if cols else None
