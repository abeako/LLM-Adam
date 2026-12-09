"""Быстрая самооценка ответов модели до официального судьи.

Читает bench_results.json (после `make bench` / `make docker-bench`) и
data/check.csv и пишет reports/score_<имя>.md:
  * доля записей, которые судья точно обнулит (формат, язык, утечка, шаги);
  * похожесть диагноза/шагов/вопроса на эталон (символьный F1, 0–100) —
    грубая замена LLM-судьи, нужна только чтобы сравнивать версии между собой;
  * всё отдельно для kk и ru (за ровный казахский дают 4 балла);
  * задержка: медиана и p95;
  * 10 худших записей — их потом читает Claude как «свой судья».

    python3 -m bench.score --name v1
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

from app.guard import problems
from app.prompting import lang, student_is_correct


def grams(t: str) -> Counter:
    t = " ".join(str(t).lower().split())
    return Counter(t[i:i + 3] for i in range(max(len(t) - 2, 0)))


def f1(a: str, b: str) -> float:
    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    inter = sum((ga & gb).values())
    p, r = inter / sum(ga.values()), inter / sum(gb.values())
    return 0.0 if inter == 0 else 2 * p * r / (p + r)


def score_one(ans: dict | None, row: dict) -> dict:
    if not isinstance(ans, dict):
        return {"zero": True, "why": ["format"], "d": 0, "s": 0, "c": 0}
    why = problems(ans, row)
    ref_steps = " ".join(s for s in row.get("ref_hints", "").split("|"))
    d = f1(ans.get("diagnosis", ""), row.get("ref_diagnosis", ""))
    s = f1(" ".join(ans.get("hint_steps") or []), ref_steps)
    c = f1(ans.get("check_question", ""), row.get("ref_check", ""))
    return {"zero": bool(why), "why": why, "d": d, "s": s, "c": c}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="bench_results.json")
    ap.add_argument("--csv", default="data/check.csv")
    ap.add_argument("--name", default="run")
    a = ap.parse_args()

    rows = {r["id"]: r for r in csv.DictReader(open(a.csv, encoding="utf-8"))}
    res = json.load(open(a.results, encoding="utf-8"))
    by_lang: dict[str, list] = {"kk": [], "ru": []}
    lat, worst = [], []
    for item in res["answers"]:
        row = rows.get(str(item["id"]))
        if row is None:
            continue
        sc = score_one(item.get("answer"), row)
        sc["lat"] = item.get("latency", 0.0)
        sc["correct_student"] = student_is_correct(row)
        by_lang[lang(row)].append(sc)
        lat.append(sc["lat"])
        proxy = 0 if sc["zero"] else 45 * sc["d"] + 40 * sc["s"] + 15 * sc["c"]
        worst.append((proxy, row, item.get("answer"), sc))

    lines = [f"# Самооценка: {a.name}", "",
             "Похожесть на эталон — грубый символьный показатель (0–100), только для сравнения версий.", "",
             "| язык | записей | обнулено | формат | язык ответа | утечка | шаги | диагноз | шаги ≈ | вопрос ≈ | прокси-балл |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lg, xs in list(by_lang.items()) + [("всего", by_lang["kk"] + by_lang["ru"])]:
        if not xs:
            continue
        n = len(xs)
        cnt = Counter(w for x in xs for w in x["why"])
        ok = [x for x in xs if not x["zero"]]
        m = (lambda k: 100 * statistics.mean(x[k] for x in ok)) if ok else (lambda k: 0.0)
        proxy = sum(0 if x["zero"] else 45 * x["d"] + 40 * x["s"] + 15 * x["c"] for x in xs) / n
        lines.append(f"| {lg} | {n} | {sum(x['zero'] for x in xs)} | {cnt['format']} | {cnt['language']} | "
                     f"{cnt['leak']} | {cnt['steps']} | {m('d'):.0f} | {m('s'):.0f} | {m('c'):.0f} | {proxy:.1f} |")
    if lat:
        lat.sort()
        lines += ["", f"Задержка: медиана {statistics.median(lat):.2f} с, p95 {lat[int(0.95 * (len(lat) - 1))]:.2f} с, "
                      f"максимум {lat[-1]:.2f} с (лимит судьи 30 с, по ТЗ в среднем до 10 с)."]
    worst.sort(key=lambda t: t[0])
    lines += ["", "## 10 худших записей (для ручного разбора)", ""]
    for proxy, row, ans, sc in worst[:10]:
        lines += [f"### id {row['id']} · {row['language']} · {row['topic']} · прокси {proxy:.0f} · {', '.join(sc['why']) or 'ок'}",
                  f"- Задача: {row['task']}",
                  f"- Верный: {row['correct_answer']} · ученик: {row['student_answer']}",
                  f"- Эталон: {row['ref_diagnosis']}",
                  f"- Модель: `{json.dumps(ans, ensure_ascii=False)}`", ""]
    out = Path("reports") / f"score_{a.name}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\nПолный отчёт: {out}")


if __name__ == "__main__":
    main()
