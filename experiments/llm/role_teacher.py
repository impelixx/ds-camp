"""Замороженная Qwen2.5-32B (AWQ, vLLM) определяет роль каждого числа-кандидата.

Модель не обучается и меток не видит, поэтому её оценки можно подавать в бустинг
и на train, и на test без out-of-fold. Роль выбирается буквой, вероятности берутся
из logprobs первого токена ответа (генерации нет).

    python experiments/llm/role_teacher.py

Пишет artifacts/cache/llm_role32_oof.npy и llm_role32_test.npy: по строке на кандидата
в порядке extract_candidates, 6 столбцов log P(роль).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from choice import _render_dialog  # noqa: E402
from common import CACHE, ROOT, load_all  # noqa: E402
from price_extractor.candidates import extract_candidates  # noqa: E402
from price_extractor.data import load_dialogs  # noqa: E402

ROLES = "ABCDEF"
SYSTEM = (
    "Ты разбираешь переписку покупателя и продавца на Авито. Тебе показывают одно число из реплики. "
    "Определи его роль и ответь одной буквой.\n"
    "A) покупатель сам предлагает эту сумму или называет её приемлемой (предложение, бюджет, «заберу за»)\n"
    "B) повтор или цитата цены продавца либо цены из объявления\n"
    "C) чужая или прошлая цена (где-то видел дешевле, раньше купил, цена у другого)\n"
    "D) направление сделки обратное: покупатель сам продаёт, выкуп, предлагает свои услуги\n"
    "E) доплата, скидка, доставка, предоплата, часть суммы или отказ от этой суммы («за 4000 не готов»)\n"
    "F) это не цена: количество, год, размер, номер, время и т.п."
)


def prompt(tok, vertical, messages, cand) -> str:
    who = "продавца" if messages[cand.message_index]["side"] else "покупателя"
    user = (
        f"Категория: {vertical}\nДиалог:\n{_render_dialog(messages)}\n\n"
        f"Число «{cand.text}» в реплике [{cand.message_index}] ({who}). Какова его роль? Ответь одной буквой."
    )
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
    )


def main() -> None:
    from vllm import LLM, SamplingParams

    # Квантизацию vLLM определяет по файлам модели сам: явный awq_marlin в 0.6.6 падает на проверке dtype.
    llm = LLM("Qwen/Qwen2.5-32B-Instruct-AWQ", dtype="float16", max_model_len=2048,
              enable_prefix_caching=True, gpu_memory_utilization=0.92)
    tok = llm.get_tokenizer()
    letter_ids = {tok.encode(c, add_special_tokens=False)[0]: c for c in ROLES}

    frames = {"oof": load_all(), "test": load_dialogs(ROOT / "test.csv")}
    for name, frame in frames.items():
        prompts = []
        for vertical, messages in zip(frame["vertical"], frame["messages"]):
            # Кандидаты одного диалога идут подряд: общий префикс с диалогом переиспользуется кэшем vLLM.
            prompts += [prompt(tok, vertical, messages, c) for c in extract_candidates(messages)]
        outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
        scores = np.full((len(prompts), len(ROLES)), -30.0, dtype=np.float32)
        for i, out in enumerate(outs):
            for tid, lp in out.outputs[0].logprobs[0].items():
                if tid in letter_ids:
                    scores[i, ROLES.index(letter_ids[tid])] = lp.logprob
        scores -= np.logaddexp.reduce(scores, axis=1, keepdims=True)  # нормировка по 6 ролям
        np.save(CACHE / f"llm_role32_{name}.npy", scores)
        print("saved", CACHE / f"llm_role32_{name}.npy", scores.shape, flush=True)


if __name__ == "__main__":
    main()
