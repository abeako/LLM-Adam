"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()

try:  # строим индекс похожих задач заранее, а не на первом запросе
    from app.diagnose import _index
    _index()
except Exception:  # noqa: BLE001
    pass


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()


# ------------------------- демо-страница для жюри -------------------------

DEMO_HTML = Path(__file__).parent / "static" / "demo.html"


@app.get("/", response_class=HTMLResponse)
def demo_page():
    return DEMO_HTML.read_text(encoding="utf-8")


@app.post("/demo")
def demo(req: TutorRequest):
    from app.diagnose import card
    from app.leak import leaks_answer, is_same_answer
    row = req.model_dump()
    ans, raw, info = tutor.answer_with_info(row)
    out = ans.to_dict()
    text = " ".join([out["diagnosis"], *out["hint_steps"], out["check_question"]])
    student_ok = is_same_answer(row["student_answer"], row["correct_answer"])
    return {
        "answer": out,
        "card": card(row),
        "info": info,
        "raw_leaked": (not student_ok) and leaks_answer(raw, row["correct_answer"], row["task"]),
        "final_leaked": (not student_ok) and leaks_answer(text, row["correct_answer"], row["task"]),
        "student_correct": student_ok,
    }
