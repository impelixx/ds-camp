"""Бустинг на всём train+val с out-of-fold оценками моделей из кэша, пишет answer.csv.

    python experiments/final.py bert_ruBert-large_s0_h600.npy llm_q35_oof.npy llm_role32_oof.npy

Для теста берутся средние оценки пяти фолд-моделей: распределение признака совпадает с обучением.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from common import ROOT, load_all, load_extra
from price_extractor.data import NONE, VERTICALS, load_dialogs
from price_extractor.ranker import CandidateRanker

parser = argparse.ArgumentParser()
parser.add_argument("caches", nargs="*")
parser.add_argument("--output", default=str(ROOT / "answer.csv"))
args = parser.parse_args()

data, test = load_all(), load_dialogs(ROOT / "test.csv")
model = CandidateRanker().fit(data, extra=load_extra(args.caches))
pred = model.predict(test, extra=load_extra(args.caches, test=True))

with open(args.output, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)  # кавычки вокруг значений с запятыми ставит csv
    w.writerow(["chat_id", "target_price"])
    w.writerows(zip(test["chat_id"], pred))
share = {v: np.mean([p == NONE for p, vv in zip(pred, test["vertical"]) if vv == v]) for v in VERTICALS}
print("saved", args.output, len(pred), "NONE share:", {k: round(x, 3) for k, x in share.items()})
