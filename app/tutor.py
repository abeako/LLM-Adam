"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer
from app import prompting
from app.guard import SCHEMA, fallback, problems, repair
import time

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    # по одному примеру на язык, чтобы модель видела оба
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


USE_CARD = os.getenv("TUTOR_CARD", "1") == "1"


def user_message(row: dict, with_card: bool = False) -> str:
    c = ""
    if with_card and USE_CARD:
        from app.diagnose import card
        c = card(row)
    return prompting.user_message(row, c)


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": prompting.SYSTEM[prompting.lang(row)]}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row, with_card=True)})
    return messages


# ---------------------------------------------------------------- разбор ответа

_STR = r'"((?:[^"\\]|\\.)*)"'


def salvage(raw: str) -> dict | None:
    """Ответ оборвался по времени: достаём законченные поля из недописанного JSON."""
    def unq(x: str) -> str:
        try:
            return json.loads('"' + x + '"')
        except json.JSONDecodeError:
            return x
    d = re.search(r'"diagnosis"\s*:\s*' + _STR, raw)
    if not d:
        return None
    steps = []
    h = re.search(r'"hint_steps"\s*:\s*\[(.*)', raw, flags=re.S)
    if h:
        body = h.group(1).split("]", 1)[0] if "]" in h.group(1) else h.group(1)
        steps = [unq(x) for x in re.findall(_STR + r'\s*(?=,|\]|$)', body)]
    c = re.search(r'"check_question"\s*:\s*' + _STR + r'\s*\}?', raw)
    return {"diagnosis": unq(d.group(1)), "hint_steps": steps, "check_question": unq(c.group(1)) if c else ""}


def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        data = None
    if data is None:
        data = salvage(raw)
        if data is None:
            return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка: выкидываем подсказки, где модель всё-таки назвала ответ."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer(h, correct, task)]
    diagnosis = ans.diagnosis if not leaks_answer(ans.diagnosis, correct, task) else ""
    check = ans.check_question if not leaks_answer(ans.check_question, correct, task) else ""
    return TutorAnswer(diagnosis, hints, check)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "220"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        temperature = float(row.get("_temperature", 0))
        body = {
            "messages": build_messages(row, fewshot),
            "temperature": temperature, "max_tokens": self.max_tokens,
            # против зацикливания («19,4 В … 19,4 В … 19,4 В»)
            "repeat_penalty": float(os.getenv("REPEAT_PENALTY", "1.1")),
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        }
        if os.getenv("JSON_SCHEMA", "1") == "1":  # JSON по схеме: сломанный формат невозможен
            body["response_format"] = {"type": "json_object", "schema": SCHEMA}
        budget = float(row.get("_timeout", 9))
        body["stream"] = True
        deadline = time.monotonic() + budget
        try:
            resp = self.requests.post(self.url, timeout=(3, budget + 1), json=body, stream=True)
        except self.requests.ConnectionError:
            # llama-server перезапускается (см. entrypoint): ждём его до 8 с и пробуем ещё раз
            health = self.url.replace("/v1/chat/completions", "/health")
            for _ in range(16):
                time.sleep(0.5)
                try:
                    if self.requests.get(health, timeout=1).ok:
                        break
                except self.requests.RequestException:
                    pass
            # дедлайн не сдвигаем: лучше быстрый запасной ответ, чем 20+ секунд ожидания
            resp = self.requests.post(self.url, timeout=(3, budget + 1), json=body, stream=True)
        resp.raise_for_status()
        # llama-server отдаёт поток как "text/event-stream" без charset, и requests тогда
        # декодирует его как ISO-8859-1: кириллица превращается в «Ð¢Ñ…», проверка языка
        # бракует каждый ответ, и уходит запасной шаблон. Явно ставим UTF-8.
        resp.encoding = "utf-8"
        # читаем поток токенов; по дедлайну закрываем соединение — llama-server
        # сам прекращает генерацию, а недописанный JSON потом спасает salvage()
        out = []
        try:
            for line in resp.iter_lines(decode_unicode=True):
                if line and line.startswith("data: "):
                    chunk = line[6:]
                    if chunk.strip() == "[DONE]":
                        break
                    try:
                        delta = json.loads(chunk)["choices"][0].get("delta", {})
                    except (ValueError, KeyError, IndexError):
                        continue
                    out.append(delta.get("content") or "")
                if time.monotonic() > deadline:
                    break
        finally:
            resp.close()
        return "".join(out)


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "0")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        ans, raw, _ = self.answer_with_info(row)
        return ans, raw

    def answer_with_info(self, row: dict) -> tuple[TutorAnswer, str, dict]:
        """Возвращает (ответ, сырой текст модели, что сделала защита). Никогда не падает.

        1) генерация; 2) проверка формата, языка, утечки, вердикта; 3) если ответ модели
        можно починить кодом (убрать фразу с утечкой, повтор, неверный вердикт) — чиним
        и НЕ генерируем заново: повтор удваивает время и роняет токены/с;
        4) повтор только если починить нельзя и первая попытка была быстрой;
        5) безопасный шаблон по предмету.
        """
        start, raw = time.monotonic(), ""
        info = {"attempts": 0, "first_problems": None, "status": "ok"}
        total = float(os.getenv("TOTAL_BUDGET_S", "12"))
        gen_budget = float(os.getenv("GEN_BUDGET_S", "7"))
        retry_budget = float(os.getenv("RETRY_BUDGET_S", "3"))
        fb = fallback(row)
        final = None
        for attempt in range(2):
            info["attempts"] = attempt + 1
            try:
                left = total - (time.monotonic() - start)
                if left < 3:
                    break
                req = dict(row, _temperature=0 if attempt == 0 else 0.4,
                           _timeout=min(gen_budget, left))
                raw = self.backend.generate(req, self.fewshot)
                parsed = parse_answer(raw)
                data = parsed.to_dict() if parsed else None
            except Exception as exc:  # сеть, таймаут, что угодно: сервис не падает
                raw, data = f"ERROR: {exc}", None
            probs = ["format"] if data is None else problems(data, row)
            if info["first_problems"] is None:
                info["first_problems"] = probs
            if not probs:
                final = data
                info["status"] = "ok" if attempt == 0 else "retried"
                break
            if data is not None:
                fixed = repair(data, row)
                if fixed != fb:  # в ответе осталось содержание модели
                    final, info["status"] = fixed, "repaired"
                    break
            if time.monotonic() - start > retry_budget:
                break
        if final is None:
            final, info["status"] = fb, "fallback"
        info["latency"] = round(time.monotonic() - start, 3)
        return TutorAnswer(final["diagnosis"], final["hint_steps"], final["check_question"]), raw, info
