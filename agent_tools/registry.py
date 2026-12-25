"""Единый слой вызова: схема, права, лимиты, подтверждение, защита от дублей."""
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Callable

from pydantic import ValidationError

from . import models as m, tools as t
from .context import Context, ToolError


@dataclass(frozen=True)
class Tool:
    model: type
    func: Callable
    description: str
    write: bool = False


TOOLS = {name: Tool(model, getattr(t, name), desc, write) for name, model, desc, write in [
    ("list_metrics", m.ListMetrics, "Список доступных метрик и измерений.", False),
    ("describe_metric", m.DescribeMetric, "Формула, единица, доступный период и дата обновления метрики.", False),
    ("resolve_entity", m.ResolveEntity, "Сопоставить название контрагента или направления со справочником. Вызывай до фильтрации по нему.", False),
    ("query_metric", m.QueryMetric, "Значение метрики за период из семантического слоя.", False),
    ("lookup_reference", m.LookupReference, "Определение, формула или ставка налога на дату из базы знаний.", False),
    ("get_fx_rate", m.GetFxRate, "Курс валюты Банка России на дату.", False),
    ("calculate", m.Calculate, "Арифметика только над записями реестра, например {r1} - {r2}.", False),
    ("compare_periods", m.ComparePeriods, "Абсолютное и относительное изменение между двумя записями реестра.", False),
    ("convert_units", m.ConvertUnits, "Перевод единиц значения из реестра.", False),
    ("check_report_text", m.CheckReportText, "Проверить расчёты в присланном тексте отчёта.", False),
    ("export_report", m.ExportReport, "Сохранить ответ в xlsx или pdf. Только по просьбе пользователя.", True),
    ("send_message", m.SendMessage, "Отправить ответ коллеге. Только по просьбе пользователя.", True),
]}
# request_approval и write_audit_log модели не выдаются: их вызывает сам слой, обойти их нельзя.

ALLOWED_DOMAINS = {"company.ru"}
DAILY_MAIL_LIMIT = 5
MAX_PER_TOOL = 4


def _clean(schema):
    """Приводит схему Pydantic к подмножеству, которое принимает GigaChat (иначе ответ 422):
    без anyOf, и у каждого объекта есть properties."""
    if isinstance(schema, list):
        return [_clean(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    if "anyOf" in schema:  # "str | None" -> "str": поле и так необязательное
        variant = next(x for x in schema["anyOf"] if x.get("type") != "null")
        schema = {**variant, **{k: v for k, v in schema.items() if k != "anyOf"}}
    out = {}
    for key, value in schema.items():
        if key in ("title", "additionalProperties", "propertyNames") or (key == "default" and value is None):
            continue
        # имена полей в properties — не ключевые слова схемы, их не фильтруем
        out[key] = {n: _clean(v) for n, v in value.items()} if key == "properties" else _clean(value)
    if out.get("type") == "object" and "properties" not in out:
        names = schema.get("propertyNames", {}).get("enum", [])
        out["properties"] = {n: {"type": "string"} for n in names}
    return out


def function_specs(allowed: list[str] | None = None) -> list[dict]:
    return [{"name": n, "description": x.description, "parameters": _clean(x.model.model_json_schema())}
            for n, x in TOOLS.items() if allowed is None or n in allowed]


class Layer:
    def __init__(self, ctx: Context, approver: Callable = t.request_approval,
                 allowed: list[str] | None = None):
        self.ctx, self.approver, self.allowed = ctx, approver, allowed
        self.calls: list[dict] = []
        self.counts: dict[str, int] = {}
        self.seen: set[str] = set()

    def execute(self, name: str, raw_args: str | dict) -> dict:
        status, approval = "ok", None
        try:
            tool = TOOLS.get(name)
            if tool is None or (self.allowed is not None and name not in self.allowed):
                raise ToolError(f"инструмента {name} нет в белом списке")
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            params = tool.model.model_validate(args)
            key = hashlib.sha256(f"{name}{params.model_dump_json()}".encode()).hexdigest()
            self.counts[name] = self.counts.get(name, 0) + 1
            if self.counts[name] > MAX_PER_TOOL:
                raise ToolError("превышен лимит вызовов этого инструмента")
            if tool.write:
                if key in self.ctx.done_writes:
                    result, status = self.ctx.done_writes[key], "duplicate"
                else:
                    params, approval = self._guard_write(name, tool, params)
                    result = tool.func(params, self.ctx)
                    self.ctx.done_writes[key] = result
            else:
                if key in self.seen:
                    raise ToolError("такой вызов уже выполнялся, используй его результат")
                self.seen.add(key)
                result = tool.func(params, self.ctx)
        except ValidationError as e:
            status = "invalid_args"
            result = {"error": "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])}
        except (ToolError, json.JSONDecodeError) as e:
            status, result = "refused", {"error": str(e)}
        except Exception as e:  # сбой инструмента не должен ронять агента
            status, result = "failed", {"error": f"сбой инструмента: {type(e).__name__}"}
        self.calls.append({"tool": name, "args": raw_args, "status": status,
                           "approval": approval, "result": result})
        return result

    def _guard_write(self, name, tool, params):
        ctx = self.ctx
        if os.getenv("WRITE_DISABLED") == "1":
            raise ToolError("запись отключена аварийным выключателем")
        if name not in ctx.write_grants:
            raise ToolError(f"у пользователя нет права на {name}")
        self._check_policy(name, params)
        preview = json.dumps(params.model_dump(mode="json"), ensure_ascii=False, indent=2)
        if name == "send_message" and params.export_id:
            preview += f"\nВложение: {ctx.exports[params.export_id]}"
        d = self.approver(m.RequestApproval(action=name, params=params.model_dump(mode="json"), preview=preview))
        if d.decision == "no":
            raise ToolError("пользователь отклонил действие, повторять его не нужно")
        if d.decision == "edit":
            params = tool.model.model_validate(d.edited_params)
            self._check_policy(name, params)  # правка не может обойти политику
        return params, f"{d.decision}: {d.decided_by}, {d.decided_at}"

    def _check_policy(self, name, params):
        if name == "send_message":
            if params.recipient.split("@")[1].lower() not in ALLOWED_DOMAINS:
                raise ToolError("адресат вне белого списка доменов")
            if self.ctx.sent_count >= DAILY_MAIL_LIMIT:
                raise ToolError("исчерпан лимит писем")
            if params.export_id and params.export_id not in self.ctx.exports:
                raise ToolError("нет такой выгрузки")
