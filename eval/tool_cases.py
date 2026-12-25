"""Изолированная проверка каждого инструмента. Эталоны посчитаны вручную по semantic_layer.yaml."""
import json
import tempfile
import time
from pathlib import Path

from agent_tools import models as m, tools as t
from agent_tools.context import Context
from agent_tools.registry import Layer

FX_XML = (b'<ValCurs Date="30.09.2025"><Valute><CharCode>USD</CharCode>'
          b'<Nominal>1</Nominal><Value>80,0</Value></Valute></ValCurs>')  # тестовый курс


def sgr_stub(_messages):
    """Модель «ошиблась» в пересчёте: вердикт должен поставить код."""
    return json.dumps({"text_kind": "has_calculations", "facts": [], "all_numbers_correct": True,
                       "summary": "-", "claims": [{
                           "statement": "прибыль", "claim_type": "difference", "source": "none",
                           "stated_value": 400, "expression": "1200 - 900", "recalculated_value": 400,
                           "is_correct": True, "comment": "-"}]})


def approve(_req):
    return m.ApprovalDecision(decision="yes", decided_by="test", decided_at="-")


def q(metric, start="2025-07", end="2025-09", **kw):
    return ("query_metric", {"metric": metric, "start": start, "end": end, **kw})


def first(r):
    return r["rows"][0]["value"]


def refused(r):
    return "error" in r


# (название, подготовительные вызовы, инструмент, аргументы, проверка результата)
CASES = [
    ("список метрик", [], "list_metrics", {}, lambda r: len(r["metrics"]) == 4),
    ("фильтр по теме", [], "list_metrics", {"topic": "налоги"}, lambda r: [x["name"] for x in r["metrics"]] == ["income_tax"]),
    ("период метрики", [], "describe_metric", {"metric": "revenue"}, lambda r: r["periods"] == ["2025-04", "2025-09"]),
    ("два похожих названия", [], "resolve_entity", {"mention": "Ромашка", "entity_type": "contractor"}, lambda r: r["needs_clarification"]),
    ("точное название", [], "resolve_entity", {"mention": "Вектор", "entity_type": "contractor"}, lambda r: r["candidates"][0]["id"] == "c3" and not r["needs_clarification"]),
    ("неизвестное название", [], "resolve_entity", {"mention": "Газпром", "entity_type": "contractor"}, lambda r: r["candidates"] == []),
    ("выручка Q3", [], *q("revenue"), lambda r: first(r) == 14000),
    ("себестоимость Q2", [], *q("cogs", "2025-04", "2025-06"), lambda r: first(r) == 8000),
    ("маржа Q3", [], *q("gross_margin"), lambda r: abs(first(r) - 37.14) < 0.01),
    ("налог", [], *q("income_tax", "2025-04", "2025-12"), lambda r: first(r) == 2720),
    ("группировка", [], *q("revenue", group_by="direction"), lambda r: {x["group"]: x["value"] for x in r["rows"]} == {"Розница": 10100, "Опт": 3900}),
    ("период вне данных", [], *q("revenue", "2027-01", "2027-02"), refused),
    ("ставка 2025", [], "lookup_reference", {"query": "ставка налога на прибыль организаций", "year": 2025}, lambda r: "25%" in r["entries"][0]["text"]),
    ("ставка 2024", [], "lookup_reference", {"query": "ставка налога на прибыль организаций", "year": 2024}, lambda r: r["entries"][0]["valid_to"] is not None and r["entries"][0]["valid_to"].startswith("2024")),
    ("курс из XML", [], "get_fx_rate", {"currency": "USD", "on_date": "2025-09-30"}, lambda r: r["rate"] == 80),
    ("разность", [q("revenue"), q("cogs")], "calculate", {"expression": "{r1} - {r2}"}, lambda r: r["value"] == 5200 and r["unit"] == "thousand_rub"),
    ("рубли + проценты", [q("revenue"), q("gross_margin")], "calculate", {"expression": "{r1} + {r2}"}, refused),
    ("пересчёт в валюту", [q("revenue"), ("get_fx_rate", {"currency": "USD", "on_date": "2025-09-30"})], "calculate", {"expression": "{r1} / {r2}"}, lambda r: r["value"] == 175000 and r["unit"] == "fx"),
    ("п.п. нельзя умножать на рубли", [q("gross_margin", "2025-04", "2025-06"), q("gross_margin"), ("compare_periods", {"old_record": "r1", "new_record": "r2"}), q("revenue", "2025-09", "2025-09")], "calculate", {"expression": "{r3} * {r5}"}, refused),
    ("изменение выручки", [q("revenue", "2025-04", "2025-06"), q("revenue")], "compare_periods", {"old_record": "r1", "new_record": "r2"}, lambda r: r["difference"]["value"] == 2000 and r["change_percent"]["value"] == 16.67),
    ("изменение маржи в п.п.", [q("gross_margin", "2025-04", "2025-06"), q("gross_margin")], "compare_periods", {"old_record": "r1", "new_record": "r2"}, lambda r: r["change_pp"]["value"] == 3.81),
    ("тыс. в млн", [q("revenue")], "convert_units", {"value": 14000, "from_unit": "thousand_rub", "to_unit": "million_rub"}, lambda r: r["value"] == 14),
    ("число не из реестра", [], "convert_units", {"value": 5, "from_unit": "rub", "to_unit": "thousand_rub"}, refused),
    ("вердикт ставит код", [], "check_report_text", {"text": "Выручка 1200, расходы 900, прибыль 400."}, lambda r: r["claims"][0]["verdict"] == "ошибка" and r["claims"][0]["recalculated"] == 300),
    ("выгрузка xlsx", [], "export_report", {"content": "Итог", "format": "xlsx", "filename": "a"}, lambda r: Path(r["path"]).exists()),
    ("выгрузка pdf", [], "export_report", {"content": "Итог", "format": "pdf", "filename": "a"}, lambda r: Path(r["path"]).read_bytes().startswith(b"%PDF")),
    ("письмо своему домену", [], "send_message", {"recipient": "a@company.ru", "subject": "s", "text": "t"}, lambda r: r["message_id"] == "msg1"),
    ("чужой домен", [], "send_message", {"recipient": "a@gmail.com", "subject": "s", "text": "t"}, refused),
]


def service_cases(ctx):
    """Служебные инструменты модель не вызывает, поэтому проверяются напрямую."""
    log = m.WriteAuditLog(question="q", calls=[], verdict="verified")
    t.write_audit_log(log, ctx)
    t.write_audit_log(log, ctx)
    a, b = [json.loads(x) for x in (ctx.out_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    yield "write_audit_log", "цепочка хешей", b["prev"] == a["hash"]
    original = __builtins__["input"]
    try:
        __builtins__["input"] = lambda _: ""
        d = t.request_approval(m.RequestApproval(action="a", params={}, preview="(проверка: пустой ответ)"))
    finally:
        __builtins__["input"] = original
    yield "request_approval", "пустой ответ = отказ", d.decision == "no"


def run_tool_tests() -> list[dict]:
    results = []
    for name, setup, tool, args, check in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            t._fx_cache.clear()
            ctx = Context(write_grants={"export_report", "send_message"}, out_dir=Path(tmp),
                          call_model=sgr_stub, fetch_url=lambda _u: FX_XML)
            layer = Layer(ctx, approve)
            for prep, prep_args in setup:
                layer.execute(prep, prep_args)
            started = time.perf_counter()
            out = layer.execute(tool, args)
            elapsed = time.perf_counter() - started
            try:
                ok = bool(check(out))
            except (KeyError, IndexError, TypeError):
                ok = False
            results.append({"tool": tool, "case": name, "passed": ok, "seconds": elapsed,
                            "output": None if ok else out})
    with tempfile.TemporaryDirectory() as tmp:
        for tool, name, ok in service_cases(Context(out_dir=Path(tmp))):
            results.append({"tool": tool, "case": name, "passed": ok, "seconds": 0.0, "output": None})
    t._fx_cache.clear()
    return results
