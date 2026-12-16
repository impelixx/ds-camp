"""Вероятность «покупатель назвал в диалоге свою цену» по тексту всего диалога.

TF-IDF по словам и биграммам реплик с пометками «B:»/«S:» + логистическая регрессия.
Оценка подаётся признаком каждому кандидату диалога и помогает решению «цена / NONE».

Чтобы ранжировщик не переоценил признак, на обучающих диалогах он считается
out-of-fold; для новых диалогов — моделью, обученной на всех обучающих.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .data import NONE


def dialog_text(messages: list[dict]) -> str:
    return " ".join(("S: " if m["side"] else "B: ") + m["text"] for m in messages)


class DialogPriceModel:
    def fit(self, df: pd.DataFrame) -> "DialogPriceModel":
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
        X = self.vectorizer.fit_transform(df["messages"].map(dialog_text))
        self.model = LogisticRegression(C=4.0, max_iter=2000).fit(X, (df["target"] != NONE).to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.vectorizer.transform(df["messages"].map(dialog_text)))[:, 1]


def out_of_fold(df: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Оценки для обучающих диалогов, полученные моделями, которые их не видели."""
    has_price = (df["target"] != NONE).to_numpy()
    scores = np.zeros(len(df))
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=1).split(df, has_price):
        scores[te] = DialogPriceModel().fit(df.iloc[tr]).predict(df.iloc[te])
    return scores


def per_candidate(df: pd.DataFrame, dialog_scores: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """Раздаёт оценку диалога всем его кандидатам (строкам таблицы кандидатов)."""
    by_chat = pd.Series(dialog_scores, index=df["chat_id"].to_numpy()).groupby(level=0).first()
    return by_chat.reindex(table["chat_id"].to_numpy()).to_numpy()
