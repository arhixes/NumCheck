"""Эксперимент: как практики проектирования промпта влияют на скорость, стоимость и качество.

Берём исходный (минимальный) промпт и последовательно добавляем практики из алгоритма:
цель и задачи, чёткие инструкции, роль, контекст, структурированный ввод,
явный формат выхода, разделители, декомпозиция задачи.
Каждую версию прогоняем через модель на одном и том же проверочном наборе
и считаем время ответа, токены, стоимость и качество.

Запуск (в терминале, где заданы GIGACHAT_AUTH_KEY и GIGACHAT_SCOPE):
    python prompt_experiment.py

Настройки через переменные окружения:
    REPEATS      сколько раз повторить каждый пример (по умолчанию 2)
    TEMPERATURE  температура (по умолчанию 0.2)
    PRICE_PER_M  цена за 1 млн токенов в рублях (по умолчанию 650)
    DATASET      путь к набору данных (по умолчанию prompt_dataset.csv)
"""
import csv
import os
import time
from datetime import datetime

from openai import OpenAI
from pydantic import ValidationError

from main import BASE_URL, MODEL, SCHEMA, AnalysisResult, get_token, http_client

DATASET_PATH = os.getenv("DATASET", "prompt_dataset.csv")
REPEATS = int(os.getenv("REPEATS", "2"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
PRICE_PER_MILLION = float(os.getenv("PRICE_PER_M", "650"))

# ---------- Блоки промпта ----------
BASELINE = "Проверь числа в тексте."

ROLE = "Ты финансовый аналитик, который проверяет расчёты в отчётах."

GOAL = (
    "Цель: найти арифметические ошибки в финансовом тексте.\n"
    "Задачи: найти в тексте числа и расчётные утверждения; пересчитать каждое "
    "утверждение самостоятельно; сравнить пересчёт с заявленным значением; вынести вердикт."
)

CONTEXT = (
    "Результат читает аналитик перед отправкой отчёта. Ошибка, которую ты пропустишь, "
    "попадёт в итоговый документ. Тексты короткие, на русском языке. Суммы могут быть "
    "в рублях или в тысячах и миллионах рублей, единицы указаны в тексте."
)

INSTRUCTIONS = (
    "1. Считай только по числам из текста, не придумывай новых.\n"
    "2. Каждое расчётное утверждение (сумма, разность, произведение, процент) проверяй отдельно.\n"
    "3. Для каждого утверждения укажи число из текста и результат своего пересчёта.\n"
    "4. Если число совпадает с пересчётом с учётом округления, считай его верным.\n"
    "5. Если в тексте нет расчётных утверждений, не создавай проверок.\n"
    "6. Пиши коротко и по делу."
)

WORK_ORDER = (
    "Шаг 1. Выпиши все числа из текста.\n"
    "Шаг 2. Определи, какие из них исходные данные, а какие результат расчёта.\n"
    "Шаг 3. Для каждого результата расчёта выполни пересчёт по исходным данным.\n"
    "Шаг 4. Сравни пересчёт с заявленным значением.\n"
    "Шаг 5. Заполни ответ по формату."
)

OUTPUT_FORMAT = (
    "Ответ в формате JSON с полями:\n"
    "- summary: одно предложение с общим выводом;\n"
    "- checks: список проверок, в каждой claim (проверяемое утверждение своими словами), "
    "stated_value (число из текста), recalculated_value (твой пересчёт), "
    "is_correct (true или false), comment (одно предложение с расчётом);\n"
    "- all_numbers_correct: true, если все проверки верны или проверок нет, иначе false."
)

# Практики добавляются по порядку, как в алгоритме
PRACTICE_ORDER = ["goal", "instr", "role", "context", "input", "format", "delims", "steps"]
STEP_NAMES = [
    "0. Исходный промпт",
    "1. + цель и задачи",
    "2. + чёткие инструкции",
    "3. + роль",
    "4. + контекст",
    "5. + структурированный ввод",
    "6. + явный формат выхода",
    "7. + разделители",
    "8. + декомпозиция задачи",
]
VERSIONS = [(name, set(PRACTICE_ORDER[:i])) for i, name in enumerate(STEP_NAMES)]


def build_messages(features: set, text: str) -> list[dict]:
    """Собирает промпт для версии с заданным набором практик."""
    if not features:
        system = BASELINE
    else:
        blocks = []
        if "role" in features:
            blocks.append(("РОЛЬ", ROLE))
        if "goal" in features:
            blocks.append(("ЦЕЛЬ И ЗАДАЧИ", GOAL))
        if "context" in features:
            blocks.append(("КОНТЕКСТ", CONTEXT))
        if "instr" in features:
            blocks.append(("ИНСТРУКЦИИ", INSTRUCTIONS))
        if "steps" in features:
            blocks.append(("ПОРЯДОК РАБОТЫ", WORK_ORDER))
        if "format" in features:
            blocks.append(("ФОРМАТ ОТВЕТА", OUTPUT_FORMAT))
        if "delims" in features:
            system = "\n\n".join(f"### {title}\n{body}" for title, body in blocks)
        else:
            system = "\n\n".join(body for _, body in blocks)

    if "delims" in features:
        user = f"Текст отчёта для проверки:\n<текст>\n{text}\n</текст>"
    elif "input" in features:
        user = f"Текст отчёта для проверки: {text}"
    else:
        user = text
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------- Данные и оценка качества ----------
def load_dataset(path: str) -> list[dict]:
    items = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row["запрос"].strip():
                continue
            value = row["верное_значение"].strip().replace(",", ".")
            items.append({
                "text": row["запрос"],
                "expected_ok": row["все_числа_верны"].strip().lower() in ("да", "true", "1"),
                "expected_value": float(value) if value else None,
            })
    return items


def values_match(got: float, expected: float) -> bool:
    """Совпадение с допуском 1% и с учётом разных единиц (руб., тыс., млн)."""
    return any(abs(got * k - expected) <= 0.01 * abs(expected) + 1e-9
               for k in (1, 1e3, 1e6, 1e-3, 1e-6))


def evaluate(parsed, expected_ok: bool, expected_value) -> dict:
    """Оценивает один ответ. None означает, что метрика к примеру не применяется."""
    if parsed is None:
        return {"format": False, "verdict": False, "recalc": False if expected_value else None,
                "false_alarm": None, "overall": False}
    verdict = parsed.all_numbers_correct == expected_ok
    recalc = None
    if expected_value is not None:
        recalc = any((not c.is_correct) and values_match(c.recalculated_value, expected_value)
                     for c in parsed.checks)
    false_alarm = None
    if expected_ok:
        false_alarm = any(not c.is_correct for c in parsed.checks)
    overall = verdict and recalc is not False
    return {"format": True, "verdict": verdict, "recalc": recalc,
            "false_alarm": false_alarm, "overall": overall}


# ---------- Прогон ----------
def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 3)


def run_once(client: OpenAI, features: set, item: dict) -> dict:
    messages = build_messages(features, item["text"])
    started = time.perf_counter()
    content, error, usage = "", None, None
    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=TEMPERATURE,
            messages=messages,
            response_format={"type": "json_schema", "schema": SCHEMA, "strict": True},
        )
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
    except Exception as e:
        error = str(e)[:200]
    elapsed = time.perf_counter() - started

    parsed = None
    if error is None:
        try:
            parsed = AnalysisResult.model_validate_json(content)
        except ValidationError:
            parsed = None

    estimated = not (usage and getattr(usage, "prompt_tokens", None))
    if estimated:
        tokens_in = estimate_tokens("".join(m["content"] for m in messages))
        tokens_out = estimate_tokens(content)
    else:
        tokens_in, tokens_out = usage.prompt_tokens, usage.completion_tokens

    metrics = evaluate(parsed, item["expected_ok"], item["expected_value"])
    return {"elapsed": elapsed, "tokens_in": tokens_in, "tokens_out": tokens_out,
            "estimated": estimated, "raw": error and f"ОШИБКА: {error}" or content, **metrics}


def percent(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{100 * sum(values) / len(values):.0f}%" if values else "-"


def summarize(runs: list[dict]) -> dict:
    times = sorted(r["elapsed"] for r in runs)
    avg_in = sum(r["tokens_in"] for r in runs) / len(runs)
    avg_out = sum(r["tokens_out"] for r in runs) / len(runs)
    cost = (avg_in + avg_out) * PRICE_PER_MILLION / 1_000_000
    return {
        "формат": percent([r["format"] for r in runs]),
        "вердикт": percent([r["verdict"] for r in runs]),
        "пересчёт": percent([r["recalc"] for r in runs]),
        "ложные_тревоги": percent([r["false_alarm"] for r in runs]),
        "полностью_верно": percent([r["overall"] for r in runs]),
        "время_среднее_с": round(sum(times) / len(times), 2),
        "время_p95_с": round(times[int(0.95 * (len(times) - 1))], 2),
        "токены_вход": round(avg_in),
        "токены_выход": round(avg_out),
        "стоимость_запроса_₽": round(cost, 3),
        "стоимость_1000_запросов_₽": round(cost * 1000, 1),
    }


def main() -> None:
    dataset = load_dataset(DATASET_PATH)
    total = len(dataset) * len(VERSIONS) * REPEATS
    print(f"Примеров: {len(dataset)}, версий промпта: {len(VERSIONS)}, повторов: {REPEATS}")
    print(f"Всего запросов к модели: {total}. Модель: {MODEL}, температура: {TEMPERATURE}\n")

    results = {name: [] for name, _ in VERSIONS}
    raw_rows = []
    done = 0
    for repeat in range(1, REPEATS + 1):
        client = OpenAI(base_url=BASE_URL, api_key=get_token(), http_client=http_client,
                        timeout=60, max_retries=0)
        for item in dataset:
            # версии идут внутри каждого примера, чтобы нагрузка на сервер влияла на все одинаково
            for name, features in VERSIONS:
                run = run_once(client, features, item)
                results[name].append(run)
                raw_rows.append([name, item["text"], repeat, run["raw"], round(run["elapsed"], 2),
                                 run["tokens_in"], run["tokens_out"]])
                done += 1
            print(f"  прогон {repeat}/{REPEATS}, выполнено {done}/{total}", flush=True)

    summary = {name: summarize(runs) for name, runs in results.items()}
    columns = list(next(iter(summary.values())).keys())

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    summary_path = f"prompt_experiment_{stamp}.csv"
    with open(summary_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["версия_промпта"] + columns)
        for name, values in summary.items():
            writer.writerow([name] + [values[c] for c in columns])

    raw_path = f"prompt_experiment_raw_{stamp}.csv"
    with open(raw_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["версия_промпта", "запрос", "прогон", "результат", "время_с",
                         "токены_вход", "токены_выход"])
        writer.writerows(raw_rows)

    print("\nСводная таблица:")
    print(" | ".join(["версия_промпта"] + columns))
    for name, values in summary.items():
        print(" | ".join([name] + [str(values[c]) for c in columns]))
    if any(r["estimated"] for runs in results.values() for r in runs):
        print("\nВнимание: API не вернул число токенов, токены оценены по длине текста (примерно).")
    print(f"\nСводка сохранена: {summary_path}\nВсе ответы сохранены: {raw_path}")


if __name__ == "__main__":
    main()
