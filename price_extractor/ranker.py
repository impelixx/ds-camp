"""Ранжирование кандидатов градиентным бустингом: смесь LightGBM и CatBoost.

Схема:
  1. Для каждого диалога извлекаем кандидатов (candidates.py) и их признаки (features.py),
     плюс вероятность «в диалоге есть цена» по тексту всего диалога (dialog_prior.py).
  2. LightGBM (признаки + мешок слов контекста) и CatBoost (признаки + ближайшие слова
     как категории) оценивают, является ли кандидат ответом; их логиты усредняются.
  3. В диалоге берём кандидата с максимальной оценкой; если она ниже порога
     вертикали — отвечаем NONE. Пороги подбираются по out-of-fold предсказаниям
     на обучающей выборке.
"""

from __future__ import annotations

import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy import sparse
from sklearn.model_selection import GroupKFold

from . import dialog_prior
from .data import NONE, VERTICALS
from .features import _TOKEN, ContextVectorizer, build_candidate_table, dense_matrix, select_per_dialog
from .metric import f1_exact

def _threads() -> int:
    """Потоки для бустинга: BOOST_THREADS, иначе квота CPU контейнера (cgroup), иначе все ядра.

    В контейнерах nproc показывает все ядра хоста (на Vast 128 при квоте около 30). LightGBM и
    CatBoost по умолчанию берут все, и два параллельных процесса замедляются в десятки раз.
    """
    if os.environ.get("BOOST_THREADS"):
        return int(os.environ["BOOST_THREADS"])
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=10,
    feature_fraction=0.5,
    bagging_fraction=0.9,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    seed=0,
    num_threads=_threads(),
)
N_ROUNDS = 600
CATBOOST_PARAMS = dict(iterations=1000, learning_rate=0.06, depth=6, l2_leaf_reg=3, random_seed=0, verbose=0,
                       thread_count=_threads())
CATEGORICAL = ["vertical", "shape", "L1", "L2", "L3", "R1", "R2", "R3"]


def tune_thresholds(df: pd.DataFrame, table: pd.DataFrame, scores: np.ndarray) -> dict[str, float]:
    """Порог на вертикаль, максимизирующий F1 по точному совпадению."""
    grid = np.linspace(0.05, 0.95, 37)
    thresholds = {}
    for vertical in VERTICALS:
        part = df[df["vertical"] == vertical]
        mask = (table["vertical"] == vertical).to_numpy()

        def f1_at(th: float) -> float:
            chosen = select_per_dialog(table[mask], scores[mask], {vertical: th})
            pred = [chosen.get(cid, NONE) for cid in part["chat_id"]]
            return f1_exact(part["target"].tolist(), pred)

        thresholds[vertical] = float(max(grid, key=f1_at))
    return thresholds


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


class CandidateRanker:
    """Смесь LightGBM и CatBoost поверх признаков кандидата.

    extra — оценки BERT и LLM, выровненные по строкам таблицы кандидатов.
    """

    def __init__(self, n_folds: int = 5):
        self.n_folds = n_folds
        self.vectorizer = ContextVectorizer()
        self.thresholds: dict[str, float] = {}


    def _numeric(self, table: pd.DataFrame, prior: np.ndarray, extra: np.ndarray | None) -> np.ndarray:
        columns = [dense_matrix(table), prior.reshape(-1, 1)]
        if extra is not None:
            columns.append(extra.reshape(len(table), -1))
        return np.hstack(columns).astype(np.float32)

    def _lgb_matrix(self, table: pd.DataFrame, numeric: np.ndarray) -> sparse.csr_matrix:
        return sparse.hstack([sparse.csr_matrix(numeric), self.vectorizer.transform(table)]).tocsr()

    @staticmethod
    def _catboost_frame(table: pd.DataFrame, numeric: np.ndarray) -> pd.DataFrame:
        """Числовые признаки + вертикаль, форма числа и 1–3 ближайших слова как категории."""
        frame = pd.DataFrame(numeric, columns=[f"f{i}" for i in range(numeric.shape[1])])
        left = [_TOKEN.findall(x.lower())[-3:] for x in table["left"].fillna("")]
        right = [_TOKEN.findall(x.lower())[:3] for x in table["right"].fillna("")]
        frame["vertical"] = table["vertical"].to_numpy()
        frame["shape"] = table["text"].str.lower().str.replace(r"\d+", "9", regex=True).to_numpy()
        for n in (1, 2, 3):
            frame[f"L{n}"] = [" ".join(t[-n:]) for t in left]
            frame[f"R{n}"] = [" ".join(t[:n]) for t in right]
        return frame


    @staticmethod
    def _train(X_lgb, frame, y) -> tuple[lgb.Booster, CatBoostClassifier]:
        booster = lgb.train(LGB_PARAMS, lgb.Dataset(X_lgb, y), num_boost_round=N_ROUNDS)
        catboost = CatBoostClassifier(**CATBOOST_PARAMS).fit(Pool(frame, y, cat_features=CATEGORICAL))
        return booster, catboost

    @staticmethod
    def _blend(models, X_lgb, frame) -> np.ndarray:
        booster, catboost = models
        p_lgb = booster.predict(X_lgb)
        p_cat = catboost.predict_proba(Pool(frame, cat_features=CATEGORICAL))[:, 1]
        return _sigmoid((_logit(p_lgb) + _logit(p_cat)) / 2)

    def fit(self, df: pd.DataFrame, extra: np.ndarray | None = None) -> "CandidateRanker":
        table = build_candidate_table(df)
        prior = dialog_prior.per_candidate(df, dialog_prior.out_of_fold(df), table)
        self.prior_model = dialog_prior.DialogPriceModel().fit(df)

        numeric = self._numeric(table, prior, extra)
        X_lgb, frame, y = self._lgb_matrix(table, numeric), self._catboost_frame(table, numeric), table["label"].to_numpy()

        # Out-of-fold оценки — только для подбора порогов.
        oof = np.zeros(len(table))
        for tr, va in GroupKFold(self.n_folds).split(X_lgb, y, groups=table["chat_id"]):
            models = self._train(X_lgb[tr], frame.iloc[tr], y[tr])
            oof[va] = self._blend(models, X_lgb[va], frame.iloc[va])
        self.thresholds = tune_thresholds(df, table, oof)

        self.models = self._train(X_lgb, frame, y)
        return self

    def score(self, df: pd.DataFrame, extra: np.ndarray | None = None) -> tuple[pd.DataFrame, np.ndarray]:
        """Таблица кандидатов и вероятность «кандидат — ответ» для каждой её строки."""
        table = build_candidate_table(df)
        if table.empty:
            return table, np.zeros(0)
        prior = dialog_prior.per_candidate(df, self.prior_model.predict(df), table)
        numeric = self._numeric(table, prior, extra)
        return table, self._blend(self.models, self._lgb_matrix(table, numeric), self._catboost_frame(table, numeric))

    def predict(self, df: pd.DataFrame, extra: np.ndarray | None = None) -> list[str]:
        table, scores = self.score(df, extra)
        chosen = select_per_dialog(table, scores, self.thresholds) if len(table) else {}
        return [chosen.get(cid, NONE) for cid in df["chat_id"]]
