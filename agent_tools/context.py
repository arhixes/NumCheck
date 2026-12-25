"""Состояние одного запуска: права пользователя и реестр результатов (происхождение чисел)."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


class ToolError(Exception):
    """Ожидаемая ошибка инструмента: текст возвращается модели."""


@dataclass
class Record:
    id: str
    tool: str
    params: dict
    value: float
    unit: str
    period: str | None = None
    sources: list[str] = field(default_factory=list)


@dataclass
class Context:
    user: str = "analyst"
    allowed_metrics: set[str] = field(default_factory=lambda: {"revenue", "cogs", "gross_margin", "income_tax"})
    write_grants: set[str] = field(default_factory=set)  # по умолчанию только чтение
    out_dir: Path = Path("runs")
    registry: dict[str, Record] = field(default_factory=dict)
    exports: dict[str, str] = field(default_factory=dict)  # id выгрузки -> путь
    done_writes: dict[str, dict] = field(default_factory=dict)  # защита от дублей
    sent_count: int = 0  # лимит писем в пределах одной сессии
    call_model: Callable[[list[dict]], str] | None = None  # для check_report_text
    fetch_url: Callable[[str], bytes] | None = None  # для get_fx_rate

    def add(self, tool, params, value, unit, period=None, sources=()) -> Record:
        rec = Record(f"r{len(self.registry) + 1}", tool, params, round(value, 6), unit, period, list(sources))
        self.registry[rec.id] = rec
        return rec

    def get(self, rid: str) -> Record:
        if rid not in self.registry:
            raise ToolError(f"записи {rid} нет в реестре")
        return self.registry[rid]
