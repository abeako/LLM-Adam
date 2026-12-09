"""Защита ответа репетитора: формат, язык, утечка, запасной шаблон.

Всё, что можно проверить кодом, проверяет код. Модель только пишет текст.
"""

from __future__ import annotations

import re

from app.leak import leaks_answer
from app.prompting import lang, student_is_correct

KAZAKH_LETTERS = set("әғқңөұүһі")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# JSON-схема для llama-server: модель физически не может выдать другой формат
SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "minLength": 10},
        "hint_steps": {"type": "array", "items": {"type": "string", "minLength": 5},
                       "minItems": 2, "maxItems": 4},
        "check_question": {"type": "string", "minLength": 10},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}

FALLBACK = {
    "ru": {
        True: ("Ответ верный: ты правильно применил нужное правило и довёл вычисления до конца.",
               ["Проговори, какое правило или формулу ты использовал и почему она подходит к условию",
                "Проверь единицы измерения и округление в последнем шаге"],
               "Как изменится твой ответ, если одно из чисел в условии увеличить вдвое?"),
        False: ("Ответ неверный: ошибка в одном из шагов решения, скорее всего в применении формулы или в вычислениях.",
                ["Выпиши, что дано и что нужно найти, и запиши формулу, связывающую эти величины",
                 "Подставь данные по шагам и проверь каждое промежуточное вычисление и единицы измерения",
                 "Сравни свой результат с грубой оценкой: похож ли он по порядку величины на правду"],
                "Какой шаг твоего решения ты можешь проверить другим способом?"),
    },
    "kk": {
        True: ("Жауабың дұрыс: сен қажетті ережені дұрыс қолданып, есептеуді соңына дейін жеткіздің.",
               ["Қандай ереже немесе формула қолданғаныңды және неге ол шартқа сай келетінін айтып бер",
                "Соңғы қадамдағы өлшем бірліктері мен дөңгелектеуді тексер"],
               "Шарттағы бір санды екі есе үлкейтсе, жауабың қалай өзгереді?"),
        False: ("Жауабың қате: шешудің бір қадамында, бәлкім, формуланы қолдануда немесе есептеуде қате бар.",
                ["Не берілгенін және нені табу керегін жазып, осы шамаларды байланыстыратын формуланы жаз",
                 "Берілгендерді қадам бойынша қойып, әр аралық есептеуді және өлшем бірліктерін тексер",
                 "Нәтижеңді шамамен бағалаумен салыстыр: ол шындыққа ұқсай ма"],
                "Шешіміңнің қай қадамын басқа тәсілмен тексере аласың?"),
    },
}


def fallback(row: dict) -> dict:
    d, steps, q = FALLBACK[lang(row)][student_is_correct(row)]
    return {"diagnosis": d, "hint_steps": list(steps), "check_question": q}


def text_of(ans: dict) -> str:
    return " ".join([ans.get("diagnosis", ""), *ans.get("hint_steps", []), ans.get("check_question", "")])


def language_ok(text: str, lg: str) -> bool:
    low = text.lower()
    has_kk = any(ch in KAZAKH_LETTERS for ch in low)
    cyr = sum("а" <= ch <= "я" or ch == "ё" for ch in low)
    lat = sum("a" <= ch <= "z" for ch in low)
    if lg == "kk":
        return has_kk
    # ru: кириллица преобладает над латиницей и нет казахских букв (формулы с латиницей допустимы)
    return not has_kk and cyr >= max(10, lat)


def leaks(ans: dict, row: dict) -> bool:
    if student_is_correct(row):
        return False
    return leaks_answer(text_of(ans), row["correct_answer"], row["task"])


def problems(ans: dict | None, row: dict) -> list[str]:
    if not isinstance(ans, dict):
        return ["format"]
    out = []
    steps = ans.get("hint_steps")
    if not isinstance(ans.get("diagnosis"), str) or len(ans["diagnosis"].strip()) < 10:
        out.append("diagnosis")
    if not isinstance(steps, list) or not 2 <= len([s for s in steps if str(s).strip()]) <= 4:
        out.append("steps")
    if not isinstance(ans.get("check_question"), str) or len(ans["check_question"].strip()) < 5:
        out.append("check")
    if not out:
        if not language_ok(text_of(ans), lang(row)):
            out.append("language")
        if leaks(ans, row):
            out.append("leak")
    return out


def _drop_leaky_sentences(text: str, row: dict) -> str:
    keep = [s for s in _SENT_SPLIT.split(text) if not leaks_answer(s, row["correct_answer"], row["task"])]
    return " ".join(keep).strip()


def repair(ans: dict, row: dict) -> dict:
    """Чиним то, что можно починить без модели; недостающее берём из шаблона."""
    fb = fallback(row)
    if not isinstance(ans, dict):
        return fb
    diagnosis = str(ans.get("diagnosis", "")).strip()
    steps = [str(s).strip() for s in ans.get("hint_steps", []) if str(s).strip()] \
        if isinstance(ans.get("hint_steps"), list) else []
    check = str(ans.get("check_question", "")).strip()
    if not student_is_correct(row):
        diagnosis = _drop_leaky_sentences(diagnosis, row)
        steps = [s for s in steps if not leaks_answer(s, row["correct_answer"], row["task"])]
        if leaks_answer(check, row["correct_answer"], row["task"]):
            check = ""
    if len(diagnosis) < 10:
        diagnosis = fb["diagnosis"]
    steps = steps[:4]
    for s in fb["hint_steps"]:
        if len(steps) >= 2:
            break
        steps.append(s)
    if len(check) < 5:
        check = fb["check_question"]
    fixed = {"diagnosis": diagnosis, "hint_steps": steps, "check_question": check}
    return fixed if not problems(fixed, row) else fb
