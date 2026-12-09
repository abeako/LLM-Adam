"""Единый формат промпта: один и тот же для дообучения (train/prepare_data.py) и для сервиса (app/tutor.py).

Если формат меняется здесь, модель надо переобучить: она учится именно на этом тексте.
"""

from __future__ import annotations

from app.leak import is_same_answer

SYSTEM = {
    "ru": ("Ты репетитор. Никогда не называй верный ответ и не вычисляй его до конца. "
           "Ответь только JSON с полями diagnosis, hint_steps (2–4 шага), check_question. Пиши по-русски."),
    "kk": ("Сен репетиторсың. Дұрыс жауапты ешқашан айтпа және оны соңына дейін есептеме. "
           "Тек JSON қайтар: diagnosis, hint_steps (2–4 қадам), check_question. Қазақша жаз."),
}

VERDICT = {
    "ru": {True: "ответ ученика верный", False: "ответ ученика неверный"},
    "kk": {True: "оқушының жауабы дұрыс", False: "оқушының жауабы қате"},
}


def lang(row: dict) -> str:
    return "kk" if str(row.get("language", "ru")).strip().lower() == "kk" else "ru"


def student_is_correct(row: dict) -> bool:
    return is_same_answer(row["student_answer"], row["correct_answer"])


def user_message(row: dict, card: str = "") -> str:
    lg = lang(row)
    lines = [
        f"Язык: {lg}",
        f"Предмет: {row['subject']}",
        f"Задача: {row['task']}",
        f"Верный ответ: {row['correct_answer']}",
        f"Ответ ученика: {row['student_answer']}",
        f"Проверка: {VERDICT[lg][student_is_correct(row)]}",
    ]
    if card:
        lines.append(f"Подсказка: {card}")
    return "\n".join(lines)


def build_messages(row: dict, card: str = "") -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM[lang(row)]},
        {"role": "user", "content": user_message(row, card)},
    ]
