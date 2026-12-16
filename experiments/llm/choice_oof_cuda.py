"""Qwen3.5-9B с LoRA выбирает ответ из кандидатов: out-of-fold оценки для бустинга.

Диалог и кандидаты подаются буквами A, B, C…, Z означает «цены нет». Лосс - кросс-энтропия
по 26 токенам букв на позиции ответа. При обучении порядок вариантов перемешивается, чтобы
модель не запоминала позицию буквы. Фолды те же, что у бустинга (common.folds), тест
оценивается каждой фолд-моделью, лог-вероятности усредняются.

    python experiments/llm/choice_oof_cuda.py Qwen/Qwen3.5-9B --tag q35

Пишет artifacts/cache/llm_<tag>_{oof,test}.npy: на каждую строку таблицы кандидатов
два столбца - log P(буква кандидата) и log P(NONE) диалога.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from choice import LETTERS, NONE_LETTER, options_of, prompt_messages  # noqa: E402
from common import CACHE, ROOT, folds, load_all  # noqa: E402
from price_extractor.candidates import extract_candidates  # noqa: E402
from price_extractor.data import NONE, load_dialogs  # noqa: E402

ALL_LETTERS = LETTERS + NONE_LETTER
MISSING = -20.0  # кандидат за пределами 25 вариантов
EPOCHS, LR, RANK = 1, 1e-4, 16
BATCH_TOKENS, SCORE_TOKENS = 12000, 48000


def encode(tok, vertical, messages, options) -> list[int]:
    text = tok.apply_chat_template(prompt_messages(vertical, messages, options),
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def example(tok, row, rng: random.Random | None):
    """(input_ids, номер правильной буквы). С rng порядок вариантов перемешивается."""
    options = options_of(row.messages)
    order = list(range(len(options)))
    if rng is not None:
        rng.shuffle(order)
    shown = [options[i] for i in order]
    target = row.target if hasattr(row, "target") else NONE
    label = next((p for p, c in enumerate(shown) if c.text == target), len(LETTERS))
    return encode(tok, row.vertical, row.messages, shown), label


def batches(items, batch_tokens: int):
    """Группирует примеры похожей длины, чтобы меньше тратить на паддинг."""
    items = sorted(items, key=lambda x: len(x[0]))
    out, cur = [], []
    for it in items:
        if cur and len(it[0]) * (len(cur) + 1) > batch_tokens:
            out.append(cur)
            cur = []
        cur.append(it)
    if cur:
        out.append(cur)
    return out


def forward(model, tok, batch, letter_ids):
    """Лог-вероятности 26 букв на позиции ответа."""
    width = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, x in enumerate(batch):
        ids[i, : len(x[0])] = torch.tensor(x[0])
        mask[i, : len(x[0])] = 1
    ids, mask = ids.cuda(), mask.cuda()
    base = model.get_base_model()
    # Логиты всего словаря не нужны: берём последнее скрытое состояние и строки букв из lm_head.
    hidden = base.model(input_ids=ids, attention_mask=mask).last_hidden_state
    last = hidden[torch.arange(len(batch)), mask.sum(1) - 1]
    head = base.get_output_embeddings().weight[letter_ids]
    return torch.log_softmax(last.float() @ head.float().T, dim=-1)


def lora_targets(base) -> str:
    """Все линейные слои языковой части, включая проекции линейного внимания Qwen3.5."""
    names = sorted({n.rsplit(".", 1)[-1] for n, m in base.named_modules()
                    if isinstance(m, torch.nn.Linear) and "visual" not in n and "lm_head" not in n})
    return rf"^(?!.*visual).*\.({'|'.join(names)})$"


def train(model_name, tok, frame, letter_ids, seed: int):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    # Qwen3.5 выложена как мультимодальная модель; use_kernels=False не даёт transformers 5 качать ядра с Hub.
    base = AutoModelForImageTextToText.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False).cuda()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    config = LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, task_type="CAUSAL_LM",
                        target_modules=lora_targets(base))
    model = get_peft_model(base, config)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    rows = list(frame.itertuples())
    plan = []
    for _ in range(EPOCHS):
        epoch = batches([example(tok, r, rng) for r in rows], BATCH_TOKENS)
        rng.shuffle(epoch)
        plan += epoch
    warm = max(1, len(plan) // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / len(plan)))))
    model.train()
    t0 = time.time()
    for step, batch in enumerate(plan):
        logp = forward(model, tok, batch, letter_ids)
        loss = torch.nn.functional.nll_loss(logp, torch.tensor([x[1] for x in batch]).cuda())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f"  step {step}/{len(plan)} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    model.eval()
    return model


@torch.no_grad()
def score(model, tok, frame, letter_ids):
    """Лог-вероятности вариантов в исходном порядке и log P(NONE) для каждого диалога."""
    items = [(*example(tok, r, None), i) for i, r in enumerate(frame.itertuples())]
    out = {}
    for batch in batches(items, SCORE_TOKENS):
        logp = forward(model, tok, [(x[0], x[1]) for x in batch], letter_ids).cpu().numpy()
        for x, lp in zip(batch, logp):
            out[x[2]] = lp
    return [out[i] for i in range(len(frame))]


def to_rows(frame, dialog_logp) -> np.ndarray:
    """Раскладывает оценки диалогов по строкам таблицы кандидатов (порядок build_candidate_table)."""
    rows = []
    for messages, lp in zip(frame["messages"], dialog_logp):
        for j in range(len(extract_candidates(messages))):
            cand = lp[j] if (lp is not None and j < len(LETTERS)) else MISSING
            rows.append((cand, lp[len(LETTERS)] if lp is not None else 0.0))
    return np.array(rows, dtype=np.float32).reshape(-1, 2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    letter_ids = torch.tensor([tok.encode(c, add_special_tokens=False)[0] for c in ALL_LETTERS]).cuda()

    data, test = load_all(), load_dialogs(ROOT / "test.csv")
    has = np.array([len(options_of(m)) > 0 for m in data["messages"]])
    test_has = np.array([len(options_of(m)) > 0 for m in test["messages"]])
    test_sub = test[test_has].reset_index(drop=True)
    part = CACHE / f"llm_{args.tag}_parts"
    part.mkdir(parents=True, exist_ok=True)

    # Каждый фолд сохраняется отдельно, поэтому прерванный запуск продолжается с недостающего.
    for k, (tr, te) in enumerate(folds(data)):
        if (part / f"fold{k}.npz").exists():
            continue
        print(f"fold {k}: train {has[tr].sum()} dialogs", flush=True)
        model = train(args.model, tok, data.iloc[tr][has[tr]], letter_ids, seed=k)
        te_idx = te[has[te]]
        val = score(model, tok, data.iloc[te_idx], letter_ids)
        tst = score(model, tok, test_sub, letter_ids)
        np.savez(part / f"fold{k}.npz", idx=te_idx, val=np.stack(val), test=np.stack(tst))
        del model
        torch.cuda.empty_cache()

    oof: list = [None] * len(data)
    test_sum = 0
    for k in range(5):
        z = np.load(part / f"fold{k}.npz")
        for i, lp in zip(z["idx"], z["val"]):
            oof[i] = lp
        test_sum = test_sum + z["test"]
    test_lp: list = [None] * len(test)
    for i, lp in zip(np.flatnonzero(test_has), test_sum / 5):
        test_lp[i] = lp
    np.save(CACHE / f"llm_{args.tag}_oof.npy", to_rows(data, oof))
    np.save(CACHE / f"llm_{args.tag}_test.npy", to_rows(test, test_lp))
    print("saved", CACHE / f"llm_{args.tag}_oof.npy")


if __name__ == "__main__":
    main()
