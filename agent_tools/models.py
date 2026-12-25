"""Pydantic-модели входа всех инструментов. Из них же строятся JSON Schema для Function Calling."""
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Metric = Literal["revenue", "cogs", "gross_margin", "income_tax"]
Dimension = Literal["direction", "contractor"]
Unit = Literal["rub", "thousand_rub", "million_rub", "billion_rub", "percent", "share"]
Month = Field(pattern=r"^20\d{2}-(0[1-9]|1[0-2])$", description="Месяц в формате ГГГГ-ММ")
RecordId = Field(pattern=r"^r\d+$", description="id записи реестра, например r1")


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ListMetrics(ToolInput):
    topic: str | None = Field(None, description="Необязательный фильтр по теме")


class DescribeMetric(ToolInput):
    metric: Metric


class ResolveEntity(ToolInput):
    mention: str = Field(min_length=2, max_length=100, description="Упоминание из вопроса")
    entity_type: Dimension


class QueryMetric(ToolInput):
    metric: Metric
    start: str = Month
    end: str = Month
    group_by: Dimension | None = None
    filters: dict[Dimension, str] = Field(default_factory=dict, description="Измерение -> id из справочника")

    @model_validator(mode="after")
    def check_period(self):
        if self.start > self.end:
            raise ValueError("начало периода позже конца")
        return self


class LookupReference(ToolInput):
    query: str = Field(min_length=3, max_length=300)
    year: int | None = Field(None, ge=2000, le=2100)


class GetFxRate(ToolInput):
    currency: str = Field(pattern=r"^[A-Z]{3}$", description="Код валюты, например USD")
    on_date: date


class Calculate(ToolInput):
    expression: str = Field(max_length=200, description="Выражение со ссылками на реестр: {r1} - {r2}")


class ComparePeriods(ToolInput):
    old_record: str = RecordId
    new_record: str = RecordId


class ConvertUnits(ToolInput):
    value: float = Field(allow_inf_nan=False)
    from_unit: Unit
    to_unit: Unit


class CheckReportText(ToolInput):
    text: str = Field(min_length=10, max_length=5000)
    year: int | None = Field(None, ge=2000, le=2100)


class ExportReport(ToolInput):
    content: str = Field(min_length=1, max_length=10_000, description="Ответ с источниками")
    format: Literal["xlsx", "pdf"]
    filename: str = Field(pattern=r"^[\w\-]{1,60}$", description="Имя без расширения и пути")


class SendMessage(ToolInput):
    recipient: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    subject: str = Field(min_length=1, max_length=150)
    text: str = Field(min_length=1, max_length=3000)
    export_id: str | None = None


class WriteAuditLog(ToolInput):
    question: str
    calls: list[dict]
    verdict: str


class RequestApproval(ToolInput):
    action: str
    params: dict
    preview: str


class ApprovalDecision(ToolInput):
    decision: Literal["yes", "no", "edit"]
    decided_by: str
    decided_at: str
    edited_params: dict | None = None
