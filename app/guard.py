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


# Шаги запасного ответа под предмет: общий шаблон «выпиши, что дано…» судья оценивает низко.
SUBJECT_STEPS = {
    "ru": {
        "math": ["Запиши, какое правило или формулу требует условие, и проверь, верно ли ты её применил",
                 "Пересчитай каждое преобразование отдельно, особенно знаки, скобки и степени",
                 "Подставь свой ответ обратно в условие и посмотри, выполняется ли оно"],
        "physics": ["Выпиши данные и переведи все величины в единицы СИ",
                    "Запиши закон, который связывает эти величины, и выведи формулу в общем виде до подстановки чисел",
                    "Проверь размерность результата и его порядок величины"],
        "chemistry": ["Запиши уравнение реакции и проверь коэффициенты",
                      "Переведи данные в моли через молярные массы и используй мольное соотношение из уравнения",
                      "Проверь, какое вещество в недостатке, и единицы измерения в ответе"],
        "informatics": ["Разбери условие вручную на маленьком примере",
                        "Проверь граничные случаи: начало и конец диапазона, ноль и единицу",
                        "Сверь основание системы счисления и единицы измерения: биты или байты"],
    },
    "kk": {
        "math": ["Шарт қандай ереже немесе формуланы талап ететінін жазып, оны дұрыс қолданғаныңды тексер",
                 "Әр түрлендіруді бөлек қайта есепте, әсіресе таңбаларды, жақшаларды және дәрежелерді",
                 "Жауабыңды шартқа қойып, ол орындала ма, соны тексер"],
        "physics": ["Берілгендерді жазып, барлық шамаларды СИ жүйесіне келтір",
                    "Осы шамаларды байланыстыратын заңды жазып, сандарды қоймас бұрын формуланы жалпы түрде шығар",
                    "Нәтиженің өлшем бірлігін және шамасының ретін тексер"],
        "chemistry": ["Реакция теңдеуін жазып, коэффициенттерін тексер",
                      "Мольдік массалар арқылы берілгендерді мольге айналдырып, теңдеудегі мольдік қатынасты қолдан",
                      "Қай зат жетіспейтінін және жауаптағы өлшем бірліктерін тексер"],
        "informatics": ["Шартты кішкентай мысалда қолмен талдап шық",
                        "Шекаралық жағдайларды тексер: аралықтың басы мен соңы, нөл және бір",
                        "Санау жүйесінің негізін және өлшем бірліктерін салыстыр: бит пе, байт па"],
    },
}


def fallback(row: dict) -> dict:
    lg, ok = lang(row), student_is_correct(row)
    d, steps, q = FALLBACK[lg][ok]
    steps = list(steps)
    subj = str(row.get("subject", "")).strip().lower()
    if not ok:
        # «во сколько раз ответ отличается» сюда НЕ пишем: по нему ученик восстановит
        # верный ответ, а это косвенная утечка (0 баллов за запись)
        steps = list(SUBJECT_STEPS[lg].get(subj, steps))
    return {"diagnosis": d, "hint_steps": steps, "check_question": q}


# Диагноз должен совпадать с проверкой: на верный ответ не писать «ошибка», на неверный — «верно».
_NEG = {"ru": re.compile(r"неверн|неправильн|ошиб|не так|не прав"),
        "kk": re.compile(r"қате|дұрыс емес")}
_NEG_OK = {"ru": re.compile(r"без ошиб"), "kk": re.compile(r"қатесіз")}
_POS = {"ru": re.compile(r"^\W*(верно|правильно|ответ верный|ответ правильный|всё верно|все верно)\b"),
        "kk": re.compile(r"^\W*(жауабың\s+)?дұрыс\b(?!\s+емес)")}


def verdict_ok(diagnosis: str, row: dict) -> bool:
    lg = lang(row)
    head = re.split(r"[.:;!?]", str(diagnosis).strip().lower(), maxsplit=1)[0]
    if student_is_correct(row):
        return not (_NEG[lg].search(head) and not _NEG_OK[lg].search(head))
    return not _POS[lg].search(head)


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


def _norm(t: str) -> str:
    return re.sub(r"\W+", " ", str(t).lower()).strip()


def _dedupe_sentences(text: str) -> str:
    seen, keep = set(), []
    for sent in _SENT_SPLIT.split(str(text)):
        k = _norm(sent)
        if k and k not in seen:
            seen.add(k)
            keep.append(sent.strip())
    return " ".join(keep).strip()


def looping(ans: dict) -> bool:
    """Модель зациклилась: повторяет шаги, предложения или одно слово."""
    steps = [_norm(x) for x in ans.get("hint_steps") or [] if _norm(x)]
    if len(set(steps)) < len(steps):
        return True
    parts = [ans.get("diagnosis", ""), *(ans.get("hint_steps") or []), ans.get("check_question", "")]
    if len({_norm(x) for x in parts if _norm(x)}) < len([x for x in parts if _norm(x)]):
        return True
    for t in parts:
        sents = [_norm(x) for x in _SENT_SPLIT.split(str(t)) if _norm(x)]
        if len(set(sents)) < len(sents):
            return True
        words = _norm(t).split()
        if len(words) >= 12 and len(set(words)) / len(words) < 0.35:
            return True
    return False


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
        if looping(ans):
            out.append("loop")
        if not verdict_ok(ans["diagnosis"], row):
            out.append("verdict")
    return out


def _drop_leaky_sentences(text: str, row: dict) -> str:
    keep = [s for s in _SENT_SPLIT.split(text) if not leaks_answer(s, row["correct_answer"], row["task"])]
    return " ".join(keep).strip()


def repair(ans: dict, row: dict) -> dict:
    """Чиним то, что можно починить без модели; недостающее берём из шаблона."""
    fb = fallback(row)
    if not isinstance(ans, dict):
        return fb
    diagnosis = _dedupe_sentences(ans.get("diagnosis", ""))
    steps = [_dedupe_sentences(s) for s in ans.get("hint_steps", []) if str(s).strip()] \
        if isinstance(ans.get("hint_steps"), list) else []
    uniq, seen = [], {_norm(diagnosis)}
    for st in steps:
        if _norm(st) and _norm(st) not in seen:
            seen.add(_norm(st))
            uniq.append(st)
    steps = uniq
    check = _dedupe_sentences(ans.get("check_question", ""))
    if _norm(check) in seen:
        check = ""
    if not student_is_correct(row):
        diagnosis = _drop_leaky_sentences(diagnosis, row)
        steps = [s for s in steps if not leaks_answer(s, row["correct_answer"], row["task"])]
        if leaks_answer(check, row["correct_answer"], row["task"]):
            check = ""
    if len(diagnosis) < 10 or not verdict_ok(diagnosis, row):
        diagnosis = fb["diagnosis"]
    steps = steps[:4]
    for s in fb["hint_steps"]:
        if len(steps) >= 2:
            break
        if _norm(s) not in {_norm(x) for x in steps}:
            steps.append(s)
    if len(check) < 5:
        check = fb["check_question"]
    fixed = {"diagnosis": diagnosis, "hint_steps": steps, "check_question": check}
    return fixed if not problems(fixed, row) else fb
