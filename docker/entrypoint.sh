#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# Кэш промптов в RAM у llama-server по умолчанию до 8 ГБ: в контейнере на 8 ГБ он
# съедает всю память, и ядро убивает сервер (OOM, «Killed» в логах). Выключаем.
SAFE_ARGS=""
if "${LLAMA_BIN}" --help 2>&1 | grep -q -- "--cache-ram"; then
  SAFE_ARGS="--cache-ram 0"
fi
# Thinking выключаем и на сервере (не только через chat_template_kwargs), а длину
# генерации ограничиваем жёстко: даже если клиент забудет max_tokens, ответ не уйдёт в 30 с.
if "${LLAMA_BIN}" --help 2>&1 | grep -q -- "--reasoning \["; then
  SAFE_ARGS="${SAFE_ARGS} --reasoning off"
fi
SAFE_ARGS="${SAFE_ARGS} -n ${LLAMA_N_PREDICT:-300}"

# llama-server под присмотром: если он упадёт, сразу поднимаем снова.
# Логи идут в stderr контейнера: смотреть `docker logs <id>`.
(
  while true; do
    "${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
      -t "${LLAMA_THREADS}" -tb "${LLAMA_THREADS}" -c "${LLAMA_CTX:-2048}" -np 1 \
      ${SAFE_ARGS} ${LLAMA_EXTRA_ARGS:-} >&2 || true
    echo "llama-server остановился (код $?), перезапуск" >&2
    sleep 1
  done
) &

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд)
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  sleep 1
done

# прогрев: первый запрос не должен платить за холодный старт
curl -sf -m 20 http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Сәлем"}],"max_tokens":4}' >/dev/null 2>&1 || true

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000
