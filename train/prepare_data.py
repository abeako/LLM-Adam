"""train.csv -> чат-датасет для дообучения (data/sft/train.jsonl, data/sft/val.jsonl).

- system и user строятся тем же кодом, что и в сервисе (app/prompting.py);
- assistant = эталон из ref_* в виде JSON, 2–4 шага;
- примеры, где эталон называет верный ответ, выбрасываются (app/leak.py);
- для проверки откладываются ЦЕЛЫЕ темы (по одной на предмет), чтобы мерить качество на «новых темах»;
- если есть data/synthetic/*.jsonl (те же колонки, что в train.csv), они добавляются в train.

Запуск из корня репозитория: python train/prepare_data.py
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.leak import leaks_answer  # noqa: E402
from app.diagnose import card  # noqa: E402
from app.prompting import build_messages, student_is_correct  # noqa: E402

USE_CARD = os.getenv("TUTOR_CARD", "1") == "1"
SIMILAR_SHARE = 0.3  # v2: в 70% примеров прячем «похожую ошибку», чтобы модель думала сама
_rng = random.Random(7)

SEED = 42
HOLDOUT_TOPICS = {  # по одной теме на предмет; не попадают в обучение
    "math": "формула Байеса",
    "physics": "фотоэффект",
    "chemistry": "закон Гесса",
    "informatics": "двоичный поиск",
}


def hints_of(row: dict) -> list[str]:
    hints = row["ref_hints"]
    steps = hints if isinstance(hints, list) else [h.strip() for h in str(hints).split("|")]
    steps = [s for s in steps if s]
    if len(steps) > 4:  # ТЗ: 2–4 шага; сохраняем начало и последний шаг
        steps = steps[:3] + [steps[-1]]
    return steps


def to_example(row: dict) -> dict | None:
    steps = hints_of(row)
    if len(steps) < 2 or not row.get("ref_diagnosis") or not row.get("ref_check"):
        return None
    answer = {"diagnosis": row["ref_diagnosis"].strip(), "hint_steps": steps,
              "check_question": row["ref_check"].strip()}
    text = " ".join([answer["diagnosis"], *steps, answer["check_question"]])
    if not student_is_correct(row) and leaks_answer(text, row["correct_answer"], row["task"]):
        return None
    c = ""
    if USE_CARD:
        holdout = row.get("topic") in HOLDOUT_TOPICS.values()
        c = card(row, use_similar=holdout or _rng.random() < SIMILAR_SHARE,
                 skip_topic=row.get("topic") if holdout else None)
    msgs = build_messages(row, c)
    msgs.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
    return {"messages": msgs, "language": row["language"], "subject": row["subject"],
            "topic": row.get("topic", ""), "id": row.get("id", "")}


def load_rows() -> list[dict]:
    with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for p in sorted((ROOT / "data" / "synthetic").glob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    r.setdefault("topic", "synthetic")
                    rows.append(r)
    return rows


def main() -> None:
    rows = load_rows()
    train, val, dropped = [], [], 0
    for row in rows:
        ex = to_example(row)
        if ex is None:
            dropped += 1
            continue
        (val if ex["topic"] in HOLDOUT_TOPICS.values() else train).append(ex)
    random.Random(SEED).shuffle(train)
    out = ROOT / "data" / "sft"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("val", val)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    kk = sum(e["language"] == "kk" for e in train)
    print(f"train={len(train)} (kk={kk}) val={len(val)} dropped={dropped}")


if __name__ == "__main__":
    main()
