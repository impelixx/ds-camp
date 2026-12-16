"""Out-of-fold оценки BERT для каждого кандидата train+val и среднее фолд-моделей на тесте.

    python experiments/bert_oof.py ai-forever/ruBert-large --lr 2e-5 --batch-size 32

Пишет artifacts/cache/bert_<model>_s0_h600.npy и ..._test.npy, строки в порядке build_candidate_table.
"""

from __future__ import annotations

import argparse

import numpy as np

from common import CACHE, ROOT, folds, load_all
from price_extractor.data import load_dialogs
from price_extractor.transformer import TransformerRanker, build_pairs

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--batch-size", type=int, default=32)
args = parser.parse_args()

data = load_all()
pairs = build_pairs(data)
chat_fold = {}
for k, (_, te) in enumerate(folds(data)):
    chat_fold.update({cid: k for cid in data["chat_id"].iloc[te]})
pair_fold = pairs["chat_id"].map(chat_fold).to_numpy()

test_pairs = build_pairs(load_dialogs(ROOT / "test.csv"))
scores, test_scores = np.zeros(len(pairs)), np.zeros(len(test_pairs))
for k in range(5):
    model = TransformerRanker(args.model, lr=args.lr, batch_size=args.batch_size)
    model.fit_pairs(pairs[pair_fold != k])
    scores[pair_fold == k] = model.score_pairs(pairs[pair_fold == k])
    test_scores += model.score_pairs(test_pairs) / 5
    print(f"fold {k + 1} done", flush=True)

CACHE.mkdir(parents=True, exist_ok=True)
name = f"bert_{args.model.split('/')[-1]}_s0_h600.npy"
np.save(CACHE / name, scores)
np.save(CACHE / name.replace(".npy", "_test.npy"), test_scores)
print("saved", CACHE / name)
