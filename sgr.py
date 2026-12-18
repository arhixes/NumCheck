import ast
import json
import operator
from datetime import datetime
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from knowledge import context_block, retrieve

AUDIT_LOG_PATH = "sgr_audit.jsonl"
MAX_ATTEMPTS = 2 

Unit = Literal["rub", "thousand_rub", "million_rub", "percent", "pieces", "none"]
ClaimType = Literal["sum", "difference", "product", "percent_of", "percent_change", "other"]
TextKind = Literal["has_calculations", "no_calculations"]


def numbers_close(a: float, b: float) -> bool:
    return abs(a - b) <= 0.01 * abs(b) + 0.005

class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quote: str = Field(description="Точная цитата из текста, где встречается число")
    meaning: str = Field(description="Что обозначает число, например «выручка» или «рост расходов»")
    value: float = Field(description="Число без единиц измерения")
    unit: Unit = Field(description="Единица измерения числа")


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(description="Проверяемое утверждение своими словами")
    claim_type: ClaimType = Field(description="Тип расчёта")
    source: str = Field(
        description="id записи справки, на которую опирается пересчёт (например, percent_change), "
                    "или none, если справка не использовалась"
    )
    stated_value: float = Field(description="Результат, который заявлен в тексте")
    expression: str = Field(
        description="Выражение для пересчёта только из чисел текста и знаков + - * / и скобок, "
                    "например 1200 - 900. Для процента от числа пиши 500 * 20 / 100"
    )
    recalculated_value: float = Field(description="Результат выражения, посчитанный тобой")
    is_correct: bool = Field(
        description="true, если заявленный результат совпадает с пересчитанным с учётом округления"
    )
    comment: str = Field(description="Одно предложение: что проверено и что получилось")

    @model_validator(mode="after")
    def verdict_matches_values(self):
        expected = numbers_close(self.stated_value, self.recalculated_value)
        if self.is_correct != expected:
            raise ValueError(
                f"is_correct={self.is_correct} противоречит значениям: заявлено "
                f"{self.stated_value}, пересчитано {self.recalculated_value}"
            )
        return self


class SGRReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text_kind: TextKind = Field(
        description="Шаг 0. Маршрут: has_calculations, если в тексте есть расчётные утверждения "
                    "(суммы, разности, проценты, произведения), иначе no_calculations"
    )
    facts: list[Fact] = Field(max_length=30, description="Шаг 1. Все числа из текста по порядку")
    claims: list[Claim] = Field(
        max_length=20,
        description="Шаг 2. Только расчётные утверждения, по одному на каждый расчёт. "
                    "Исходные данные без расчёта сюда не входят",
    )
    all_numbers_correct: bool = Field(
        description="Шаг 3. true, если все утверждения верны или утверждений нет, иначе false"
    )
    summary: str = Field(description="Шаг 4. Общий вывод одним предложением")

    @model_validator(mode="after")
    def check_route_and_total(self):
        if self.text_kind == "no_calculations" and self.claims:
            raise ValueError("маршрут no_calculations, но список claims не пуст")
        if self.text_kind == "has_calculations" and not self.claims:
            raise ValueError("маршрут has_calculations, но список claims пуст")
        if self.all_numbers_correct != all(c.is_correct for c in self.claims):
            raise ValueError("all_numbers_correct не согласуется с is_correct в claims")
        return self

_DROP_FOR_PROVIDER = {"title", "additionalProperties", "minItems", "maxItems"}


def _flatten(schema: dict) -> dict:
    """Разворачивает $ref и убирает ключи, которые провайдеру не нужны.
    Ограничения по длине списков остаются в Pydantic и проверяются у нас."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                base = walk(defs[node["$ref"].split("/")[-1]])
                extra = {k: walk(v) for k, v in node.items()
                         if k != "$ref" and k not in _DROP_FOR_PROVIDER}
                return {**base, **extra}
            return {k: walk(v) for k, v in node.items() if k not in _DROP_FOR_PROVIDER}
        if isinstance(node, list):
            return [walk(i) for i in node]
        return node

    return walk(schema)


PROVIDER_SCHEMA = _flatten(SGRReport.model_json_schema())

SYSTEM_PROMPT = (
    "Ты финансовый аналитик. Проверь расчёты в тексте отчёта.\n"
    "Заполняй поля схемы строго по порядку: сначала выбери маршрут, затем выпиши все числа, "
    "затем проверь каждое расчётное утверждение, затем дай итог. "
    "Пересчитывай только по числам из текста, ничего не придумывай."
)


def build_messages(text: str, context: str = "") -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Текст отчёта для проверки:\n<текст>\n{text}\n</текст>{context}"},
    ]


# ---------- Аудит: повторный пересчёт кодом ----------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_eval(expression: str) -> float | None:
    cleaned = expression.replace("−", "-").replace("×", "*").replace("÷", "/").replace(",", ".")
    try:
        tree = ast.parse(cleaned.strip(), mode="eval")
    except SyntaxError:
        return None

    def walk(node) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("недопустимое выражение")

    try:
        return walk(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


class ClaimAudit(BaseModel):
    statement: str
    expression: str
    model_recalculated: float
    code_recalculated: float | None
    matches_model: bool | None
    verdict_by_code: bool | None


class AuditInfo(BaseModel):
    attempts: int
    claims: list[ClaimAudit]
    discrepancies: list[str]
    final_all_numbers_correct: bool


class RetrievedItem(BaseModel):
    id: str
    title: str
    score: float
    valid_from: str | None
    valid_to: str | None
    source: str | None


class SGRResponse(BaseModel):
    report: SGRReport
    audit: AuditInfo
    retrieved: list[RetrievedItem]


def build_audit(report: SGRReport, attempts: int, retrieved_ids: set[str] | None = None) -> AuditInfo:
    claim_audits, discrepancies, final_flags = [], [], []
    allowed_sources = {"none"} | (retrieved_ids or set())
    for claim in report.claims:
        if claim.source not in allowed_sources:
            discrepancies.append(
                f"Утверждение «{claim.statement}» ссылается на «{claim.source}», такой записи нет среди найденных"
            )
        code_value = safe_eval(claim.expression)
        matches = None if code_value is None else numbers_close(code_value, claim.recalculated_value)
        verdict_by_code = None if code_value is None else numbers_close(claim.stated_value, code_value)
        if code_value is None:
            discrepancies.append(f"Выражение «{claim.expression}» не удалось пересчитать кодом")
        elif not matches:
            discrepancies.append(
                f"Выражение «{claim.expression}» даёт {code_value:g}, а модель указала "
                f"{claim.recalculated_value:g}"
            )
        claim_audits.append(ClaimAudit(
            statement=claim.statement, expression=claim.expression,
            model_recalculated=claim.recalculated_value, code_recalculated=code_value,
            matches_model=matches, verdict_by_code=verdict_by_code,
        ))
        # где код смог пересчитать, итоговый вердикт берём у него
        final_flags.append(claim.is_correct if verdict_by_code is None else verdict_by_code)
    return AuditInfo(attempts=attempts, claims=claim_audits, discrepancies=discrepancies,
                     final_all_numbers_correct=all(final_flags))

class SGRFailure(Exception):
    """Модель не вернула ответ, который проходит проверку схемы."""


def _log(record: dict, path: str) -> None:
    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def analyze(text: str, call_model: Callable[[list[dict]], str],
            log_path: str = AUDIT_LOG_PATH, use_retrieval: bool = True) -> SGRResponse:
    hits = retrieve(text) if use_retrieval else []
    retrieved = [RetrievedItem(id=h.id, title=h.title, score=h.score, valid_from=h.valid_from,
                               valid_to=h.valid_to, source=h.source) for h in hits]
    messages = build_messages(text, context_block(hits))
    attempts, report, problems = [], None, ""
    for number in range(1, MAX_ATTEMPTS + 1):
        raw = call_model(messages)
        try:
            report = SGRReport.model_validate_json(raw)
            attempts.append({"attempt": number, "raw": raw, "error": None})
            break
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'ответ'}: {err['msg']}"
                for err in e.errors()[:5]
            )
            attempts.append({"attempt": number, "raw": raw, "error": problems})
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Ответ не прошёл проверку: {problems}. "
                                            "Исправь ошибки и верни JSON заново."},
            ]

    if report is None:
        _log({"input": text, "retrieved": [r.id for r in retrieved], "attempts": attempts, "result": None},
             log_path)
        raise SGRFailure(problems)

    audit = build_audit(report, attempts=len(attempts), retrieved_ids={r.id for r in retrieved})
    response = SGRResponse(report=report, audit=audit, retrieved=retrieved)
    _log({"input": text, "retrieved": [r.id for r in retrieved], "attempts": attempts,
          "result": response.model_dump()}, log_path)
    return response