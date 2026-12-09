"""Карточка диагноза: что можно понять кодом до того, как заговорит модель.

1. Сравнение чисел: во сколько раз / на сколько ответ ученика отличается
   от верного (знак, ×10, ×1000, обратная величина, ±1 и т.п.).
2. Похожая задача из train.csv (TF-IDF по символьным 3-граммам, без внешних
   библиотек): если задача очень похожа, подсказываем типичную ошибку этой темы.
   Для новых тем похожесть низкая, и этот пункт просто не попадает в карточку.

Карточка никогда не содержит верный ответ: только отношения и описание ошибки.
"""

from __future__ import annotations

import csv
import math
import os
import re
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from app.leak import _as_number, is_same_answer

TRAIN_CSV = Path(os.getenv("TRAIN_CSV", Path(__file__).resolve().parent.parent / "data" / "train.csv"))
SIM_THRESHOLD = float(os.getenv("CARD_SIM_THRESHOLD", "0.68"))

REL = {
    "ru": {
        "sign": "ответ ученика отличается от верного только знаком",
        "x": "ответ ученика примерно в {k} {r} больше верного",
        "div": "ответ ученика примерно в {k} {r} меньше верного",
        "recip": "ответ ученика похож на обратную величину",
        "off1": "ответ ученика отличается от верного на единицу",
        "off2": "ответ ученика отличается от верного на два",
        "close": "ответ ученика близок к верному, ошибка может быть в округлении",
        "bigger": "ответ ученика больше верного",
        "smaller": "ответ ученика меньше верного",
        "similar": "типичная ошибка в похожих задачах: {d}",
    },
    "kk": {
        "sign": "оқушының жауабы дұрыс жауаптан тек таңбасымен ерекшеленеді",
        "x": "оқушының жауабы дұрыс жауаптан шамамен {k} есе үлкен",
        "div": "оқушының жауабы дұрыс жауаптан шамамен {k} есе кіші",
        "recip": "оқушының жауабы кері шамаға ұқсайды",
        "off1": "оқушының жауабы дұрыс жауаптан бірге ерекшеленеді",
        "off2": "оқушының жауабы дұрыс жауаптан екіге ерекшеленеді",
        "close": "оқушының жауабы дұрыс жауапқа жақын, қате дөңгелектеуде болуы мүмкін",
        "bigger": "оқушының жауабы дұрыс жауаптан үлкен",
        "smaller": "оқушының жауабы дұрыс жауаптан кіші",
        "similar": "ұқсас есептердегі жиі қате: {d}",
    },
}

NICE = [2, 3, 4, 5, 8, 10, 100, 1000, 1024]


def _near(a: float, b: float, tol: float = 0.02) -> bool:
    return abs(a - b) <= tol * max(abs(b), 1e-9)


def number_relation(correct: str, student: str) -> str | None:
    """Ключ отношения из REL или None. Работает только для одиночных чисел."""
    c, s = _as_number(correct), _as_number(student)
    if c is None or s is None or c == s:
        return None
    cf, sf = float(c), float(s)
    if cf == 0 or sf == 0:
        return "bigger" if sf > cf else "smaller"
    if _near(sf, -cf):
        return "sign"
    ratio = sf / cf
    for k in NICE:
        if _near(ratio, k):
            return f"x:{k}"
        if _near(ratio, 1 / k):
            return f"div:{k}"
    if _near(sf * cf, 1.0, 0.03):
        return "recip"
    if c.denominator == 1 and s.denominator == 1:
        d = abs(s - c)
        if d == 1:
            return "off1"
        if d == 2:
            return "off2"
    if _near(sf, cf, 0.03):
        return "close"
    return "bigger" if sf > cf else "smaller"


# ---------- похожие задачи ----------

def _grams(text: str) -> Counter:
    t = re.sub(r"\d+([.,]\d+)?", "0", str(text).lower())
    t = re.sub(r"\s+", " ", t)
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


class _Index:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        grams = [_grams(r["task"]) for r in rows]
        df = Counter(g for gs in grams for g in gs)
        n = len(rows)
        self.idf = {g: math.log((n + 1) / (c + 1)) + 1 for g, c in df.items()}
        self.vecs = [self._vec(gs) for gs in grams]

    def _vec(self, gs: Counter) -> dict:
        v = {g: (1 + math.log(c)) * self.idf.get(g, 0.0) for g, c in gs.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    def nearest(self, task: str, lang: str, skip_id: str | None = None,
                skip_topic: str | None = None):
        q = self._vec(_grams(task))
        best, best_sim = None, 0.0
        for r, v in zip(self.rows, self.vecs):
            if (r.get("id") == skip_id or (r.get("language") or "ru") != lang
                    or (skip_topic and r.get("topic") == skip_topic)):
                continue
            sim = sum(x * v.get(g, 0.0) for g, x in q.items())
            if sim > best_sim:
                best, best_sim = r, sim
        return best, best_sim


@lru_cache(maxsize=1)
def _index() -> _Index | None:
    if not TRAIN_CSV.exists():
        return None
    with open(TRAIN_CSV, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("error_type") and r.get("ref_diagnosis")]
    return _Index(rows) if rows else None


def similar_error(row: dict, lang: str, skip_topic: str | None = None
                  ) -> tuple[str | None, float, str | None]:
    idx = _index()
    if idx is None:
        return None, 0.0, None
    nb, sim = idx.nearest(row.get("task", ""), lang, skip_id=row.get("id"), skip_topic=skip_topic)
    if nb is None:
        return None, 0.0, None
    return nb["ref_diagnosis"].strip(), sim, nb.get("error_type")


def card(row: dict, lang: str | None = None, use_similar: bool = True,
         skip_topic: str | None = None) -> str:
    """Короткая строка для промпта. Пустая, если сказать нечего."""
    from app.prompting import lang as _lang
    lg = lang or _lang(row)
    t = REL[lg]
    if is_same_answer(row.get("student_answer", ""), row.get("correct_answer", "")):
        return ""
    parts = []
    rel = number_relation(row.get("correct_answer", ""), row.get("student_answer", ""))
    if rel:
        key, _, k = rel.partition(":")
        parts.append(t[key].format(k=k, r="раза" if k in ("2", "3", "4") else "раз"))
    d, sim = (similar_error(row, lg, skip_topic)[:2]) if use_similar else (None, 0.0)
    if d and sim >= SIM_THRESHOLD and not _contains_answer(d, row):
        parts.append(t["similar"].format(d=d.rstrip(".")))
    return "; ".join(parts)


def _contains_answer(text: str, row: dict) -> bool:
    from app.leak import leaks_answer
    return leaks_answer(text, row.get("correct_answer", ""), row.get("task", ""))
