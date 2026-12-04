"""Прогон проверочного набора через API приложения.

1. Загружает набор данных (CSV со столбцом «запрос»).
2. Для каждого примера отправляет запрос в API (POST /analyze).
3. Формирует сводную таблицу со столбцами «запрос» и «результат»
   и сохраняет её в файл results_<дата_время>.csv.

Сервер должен быть запущен: uvicorn main:app
Запуск: python run_eval.py [путь_к_набору_данных]
"""
import csv
import json
import os
import sys
import time
from datetime import datetime

import httpx

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/analyze")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
DATASET_PATH = sys.argv[1] if len(sys.argv) > 1 else "eval_dataset.csv"


def load_dataset(path: str) -> list[str]:
    """Читает столбец «запрос» из CSV-файла."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [row["запрос"] for row in csv.DictReader(f) if row["запрос"].strip()]


def ask_api(client: httpx.Client, text: str) -> str:
    """Отправляет один запрос в API и возвращает результат строкой."""
    try:
        response = client.post(API_URL, json={"text": text, "temperature": TEMPERATURE})
    except Exception as e:
        return f"ОШИБКА: {e}"
    if response.status_code == 200:
        return json.dumps(response.json(), ensure_ascii=False)
    return f"ОШИБКА {response.status_code}: {response.text}"


def main() -> None:
    queries = load_dataset(DATASET_PATH)
    print(f"Загружено примеров: {len(queries)}")

    table = []
    # trust_env=False: не использовать системный прокси для обращения к локальному серверу
    with httpx.Client(timeout=120, trust_env=False) as client:
        for i, query in enumerate(queries, start=1):
            print(f"[{i}/{len(queries)}] {query[:60]}", flush=True)
            started = time.time()
            result = ask_api(client, query)
            status = "ошибка" if result.startswith("ОШИБКА") else "ок"
            print(f"    {status}, {time.time() - started:.1f} с", flush=True)
            table.append({"запрос": query, "результат": result})

    out_path = f"results_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["запрос", "результат"])
        writer.writeheader()
        writer.writerows(table)
    print(f"Сводная таблица сохранена: {out_path}")


if __name__ == "__main__":
    main()
