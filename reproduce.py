"""Воспроизводит answer.csv с нуля: train.csv, val.csv и test.csv лежат рядом с этим файлом.

    VLLM_PYTHON=.venv-vllm/bin/python .venv/bin/python reproduce.py

Каждая модель обучается на одних и тех же 5 фолдах train+val и сохраняет оценки в artifacts/cache/.
Уже посчитанные кэши пропускаются, поэтому прерванный запуск продолжается той же командой.
Шаг с Qwen-32B идёт в отдельном окружении: vLLM 0.6.6 требует torch 2.5 и transformers 4.48,
а Qwen3.5 нужны torch 2.7 и transformers 5.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
CACHE = ROOT / "artifacts" / "cache"
VLLM_PYTHON = os.environ.get("VLLM_PYTHON", sys.executable)

STEPS = {
    "bert_ruBert-large_s0_h600.npy": [sys.executable, "experiments/bert_oof.py", "ai-forever/ruBert-large",
                                      "--lr", "2e-5", "--batch-size", "32"],
    "llm_q35_oof.npy": [sys.executable, "experiments/llm/choice_oof_cuda.py", "Qwen/Qwen3.5-9B", "--tag", "q35"],
    "llm_role32_oof.npy": [VLLM_PYTHON, "experiments/llm/role_teacher.py"],
}

env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'experiments'}", "TOKENIZERS_PARALLELISM": "false"}
for cache, cmd in STEPS.items():
    if not ((CACHE / cache).exists() and (CACHE / cache.replace("_oof", "").replace(".npy", "_test.npy")).exists()):
        print("обучаю", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
subprocess.run([sys.executable, "experiments/final.py", *STEPS], cwd=ROOT, env=env, check=True)
subprocess.run([sys.executable, "check_answer.py"], cwd=ROOT, check=True)
