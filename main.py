import os
import time
import uuid

import httpx
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from knowledge import context_block, retrieve
from sgr import PROVIDER_SCHEMA, SGRFailure, SGRResponse, analyze as sgr_analyze

AUTH_KEY = os.environ["GIGACHAT_AUTH_KEY"]
SCOPE = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
MODEL = os.getenv("LLM_MODEL", "GigaChat-2-Max")
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.giga.chat/v1")
OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CA_BUNDLE = os.getenv("GIGACHAT_CA_BUNDLE")
VERIFY = CA_BUNDLE if CA_BUNDLE else False

http_client = httpx.Client(verify=VERIFY, timeout=60)
_token = {"value": None, "expires_at": 0.0}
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

SYSTEM_PROMPT = "\n\n".join(
    f"### {title}\n{body}"
    for title, body in [
        ("РОЛЬ", ROLE),
        ("ЦЕЛЬ И ЗАДАЧИ", GOAL),
        ("КОНТЕКСТ", CONTEXT),
        ("ИНСТРУКЦИИ", INSTRUCTIONS),
        ("ПОРЯДОК РАБОТЫ", WORK_ORDER),
        ("ФОРМАТ ОТВЕТА", OUTPUT_FORMAT),
    ]
)

USER_PROMPT_TEMPLATE = "Текст отчёта для проверки:\n<текст>\n{text}\n</текст>"

app = FastAPI(title="Financial Analyst with Number Verification")


def get_token() -> str:
    if _token["value"] and time.time() < _token["expires_at"] - 60:
        return _token["value"]
    r = http_client.post(
        OAUTH_URL,
        headers={
            "Authorization": f"Basic {AUTH_KEY}",
            "RqUID": str(uuid.uuid4()),
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        data={"scope": SCOPE},
    )
    r.raise_for_status()
    data = r.json()
    _token["value"] = data["access_token"]
    _token["expires_at"] = data["expires_at"] / 1000  # в ответе миллисекунды
    return _token["value"]

class AnalyzeRequest(BaseModel):
    text: str = Field(..., description="Финансовый текст или данные для анализа")
    temperature: float = Field(0.2, ge=0.0, le=2.0, description="Температура генерации")


class NumberCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    stated_value: float
    recalculated_value: float
    is_correct: bool
    comment: str


class AnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str
    checks: list[NumberCheck]
    all_numbers_correct: bool


def inline_refs(schema: dict) -> dict:
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(i) for i in node]
        return node

    return walk(schema)


def strip_keys(node, keys):
    if isinstance(node, dict):
        return {k: strip_keys(v, keys) for k, v in node.items() if k not in keys}
    if isinstance(node, list):
        return [strip_keys(i, keys) for i in node]
    return node


SCHEMA = strip_keys(inline_refs(AnalysisResult.model_json_schema()), {"title", "additionalProperties"})


# Эндпоинт
@app.post("/analyze", response_model=AnalysisResult)
def analyze(req: AnalyzeRequest) -> AnalysisResult:
    try:
        client = OpenAI(
            base_url=BASE_URL,
            api_key=get_token(),
            http_client=http_client,
            timeout=45,
            max_retries=0,
        )
        response = client.chat.completions.create(
            model=MODEL,
            temperature=req.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": USER_PROMPT_TEMPLATE.format(text=req.text) + context_block(retrieve(req.text))},
            ],
            response_format={"type": "json_schema", "schema": SCHEMA, "strict": True},
        )
        return AnalysisResult.model_validate_json(response.choices[0].message.content)
    except ValidationError as e:
        raise HTTPException(status_code=502, detail=f"Модель вернула невалидный JSON: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ошибка обращения к LLM: {e}")


@app.post("/analyze_sgr", response_model=SGRResponse)
def analyze_sgr(req: AnalyzeRequest) -> SGRResponse:
    client = OpenAI(base_url=BASE_URL, api_key=get_token(), http_client=http_client,
                    timeout=45, max_retries=0)

    def call_model(messages: list[dict]) -> str:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=req.temperature,
            messages=messages,
            response_format={"type": "json_schema", "schema": PROVIDER_SCHEMA, "strict": True},
        )
        return response.choices[0].message.content or ""

    try:
        return sgr_analyze(req.text, call_model)
    except SGRFailure as e:
        raise HTTPException(status_code=502, detail=f"Ответ модели не прошёл проверку схемы: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ошибка обращения к LLM: {e}")