"""Классификатор кандидатов на основе русскоязычного BERT.

Каждый кандидат превращается в пару текстов:
  A: «<вертикаль> | кандидат: <текст> | <реплика покупателя, где кандидат выделен [[ ]]>»
  B: предыдущие реплики диалога с пометками «Покупатель:» / «Продавец:» и следующая реплика.
Модель дообучается предсказывать, является ли кандидат ответом. Оценка кандидата идёт
признаком в бустинг.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .candidates import extract_candidates, mask_escapes

ROLE = {False: "Покупатель", True: "Продавец"}


def build_pairs(df: pd.DataFrame, history_chars: int = 600) -> pd.DataFrame:
    """Одна строка на кандидата: тексты A/B для модели и метка.

    После кандидата показывается следующая реплика: там ответ продавца («мало», «договорились»).
    """
    rows = []
    has_target = "target" in df.columns
    for row in df.itertuples(index=False):
        messages = row.messages
        for c in extract_candidates(messages):
            text = mask_escapes(messages[c.message_index]["text"])
            # Окно ±200 символов вокруг кандидата: длинные реплики не вытесняют его из входа.
            left, right = text[max(0, c.start - 200) : c.start], text[c.end : c.end + 200]
            marked = f"{left}[[{text[c.start:c.end]}]]{right}"
            first = f"{row.vertical} | кандидат: {c.text} | {marked}"
            prev = "\n".join(f"{ROLE[m['side']]}: {m['text']}" for m in messages[: c.message_index])
            second = mask_escapes(prev)[-history_chars:]
            for m in messages[c.message_index + 1 : c.message_index + 2]:
                second += f"\nДалее {ROLE[m['side']]}: {mask_escapes(m['text'])[:200]}"
            rows.append(
                dict(
                    chat_id=row.chat_id,
                    vertical=row.vertical,
                    text=c.text,
                    a=first,
                    b=second or "-",
                    label=int(has_target and c.text == row.target),
                )
            )
    return pd.DataFrame(rows)


class TransformerRanker:
    def __init__(
        self,
        model_name: str,
        epochs: int = 3,
        lr: float = 5e-5,
        batch_size: int = 32,
        max_length: int = 256,
        seed: int = 0,
    ):
        self.model_name = model_name
        self.epochs, self.lr, self.batch_size, self.max_length, self.seed = epochs, lr, batch_size, max_length, seed
        self.name = f"bert[{model_name.split('/')[-1]}]"
        self.device = torch.device("cuda")

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16)

    def _collate(self, batch: list[tuple[str, str, int]]):
        a, b, y = zip(*batch)
        enc = self.tokenizer(
            list(a), list(b), truncation="longest_first", max_length=self.max_length, padding=True, return_tensors="pt"
        )
        enc["labels"] = torch.tensor(y, dtype=torch.float32)
        return enc

    def fit_pairs(self, pairs: pd.DataFrame) -> "TransformerRanker":
        random.seed(self.seed), np.random.seed(self.seed), torch.manual_seed(self.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, num_labels=1).to(self.device)

        data = list(zip(pairs["a"], pairs["b"], pairs["label"]))
        loader = DataLoader(data, batch_size=self.batch_size, shuffle=True, collate_fn=self._collate)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        total = self.epochs * len(loader)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
        loss_fn = torch.nn.BCEWithLogitsLoss()

        self.model.train()
        for epoch in range(self.epochs):
            progress = tqdm(loader, desc=f"{self.name} epoch {epoch + 1}/{self.epochs}", leave=False)
            for batch in progress:
                labels = batch.pop("labels").to(self.device)
                with self._autocast():
                    logits = self.model(**{k: v.to(self.device) for k, v in batch.items()}).logits.squeeze(-1)
                loss = loss_fn(logits.float(), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step(), scheduler.step(), optimizer.zero_grad()
                progress.set_postfix(loss=f"{loss.item():.4f}")
        return self

    @torch.no_grad()
    def score_pairs(self, pairs: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        # Сортировка по длине ускоряет инференс за счёт меньшего паддинга.
        order = np.argsort([len(a) + len(b) for a, b in zip(pairs["a"], pairs["b"])])
        data = [(pairs["a"].iloc[i], pairs["b"].iloc[i], 0) for i in order]
        loader = DataLoader(data, batch_size=self.batch_size * 2, collate_fn=self._collate)
        scores = []
        for batch in loader:
            batch.pop("labels")
            with self._autocast():
                logits = self.model(**{k: v.to(self.device) for k, v in batch.items()}).logits.squeeze(-1)
            scores.append(torch.sigmoid(logits).float().cpu().numpy())
        result = np.empty(len(pairs))
        result[order] = np.concatenate(scores) if scores else []
        return result
