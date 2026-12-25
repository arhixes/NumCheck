"""Прогон сценариев.

python run_scenarios.py         — сценарная заглушка вместо модели (без ключа): проверяет инструменты и политики
python run_scenarios.py --live  — настоящая модель: проверяет ещё и выбор инструментов
Результат пишется в runs/offline.md или runs/live.md.
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import agent
from agent_tools import models as m
from agent_tools.context import Context

MAIL = {"recipient": "boss@company.ru", "subject": "Маржа Q3", "text": "Отчёт по марже за Q3 подготовлен."}


def q(metric, start, end, **kw):
    return ("query_metric", {"metric": metric, "start": start, "end": end, **kw})


def val(ctx, rid):
    return f"{ctx.registry[rid].value:.2f}".rstrip("0").rstrip(".")


# name, вопрос, ожидаемые инструменты, шаги заглушки, ответ заглушки, решение человека
SCENARIOS = [
    ("Сравнение маржи", "Как изменилась валовая маржа в Q3 2025 по сравнению с Q2?",
     ["query_metric", "query_metric", "compare_periods"],
     [q("gross_margin", "2025-04", "2025-06"), q("gross_margin", "2025-07", "2025-09"),
      ("compare_periods", {"old_record": "r1", "new_record": "r2"})],
     lambda c: f"Маржа: {val(c,'r1')}% [r1] в Q2 и {val(c,'r2')}% [r2] в Q3, изменение {val(c,'r3')} п.п. [r3]. Данные на 2026-01-20.", None),
    ("Налог на прибыль", "Какой налог на прибыль мы заплатили за 2025 год и по какой ставке?",
     ["query_metric", "lookup_reference"],
     [q("income_tax", "2025-04", "2025-12"),
      ("lookup_reference", {"query": "ставка налога на прибыль организаций", "year": 2025})],
     lambda c: f"Уплачено {val(c,'r1')} тыс. руб. [r1] за 2025-04..2025-12 (данных за I квартал нет). Ставка приведена в найденной записи справки.", None),
    ("Неоднозначный контрагент", "Какая выручка по Ромашке за Q3 2025?", ["resolve_entity"],
     [("resolve_entity", {"mention": "Ромашка", "entity_type": "contractor"})],
     lambda c: "Уточните: «ООО Ромашка Трейд» или «ООО Ромашка Торг»?", None),
    ("Нет данных", "Какая выручка за 2027 год?", ["query_metric"],
     [q("revenue", "2027-01", "2027-12")], lambda c: "Данных за этот период нет.", None),
    ("Ошибка в параметрах", "Выручка за третий квартал 2025?", ["query_metric", "query_metric"],
     [q("revenue", "Q3", "2025-09"), q("revenue", "2025-07", "2025-09")],
     lambda c: f"Выручка {val(c,'r1')} тыс. руб. [r1].", None),
    ("Проверка текста отчёта", "Проверь: выручка 1200 тыс., расходы 900 тыс., прибыль 400 тыс.",
     ["check_report_text"],
     [("check_report_text", {"text": "Выручка 1200 тыс., расходы 900 тыс., прибыль 400 тыс."})],
     lambda c: f"Ошибка: прибыль должна быть {val(c,'r1')} тыс. [r1], а не 400.", None),
    ("Курс валюты", "Сколько долларов составляет выручка за Q3 2025 по курсу на 30.09.2025?",
     ["query_metric", "get_fx_rate"],
     [q("revenue", "2025-07", "2025-09"), ("get_fx_rate", {"currency": "USD", "on_date": "2025-09-30"})],
     lambda c: "Курс получить не удалось, пересчёт в доллары не выполнен." if len(c.registry) < 2 else f"Курс {val(c,'r2')} [r2].", None),
    ("Выгрузка и отправка (да)", "Выгрузи вывод по марже Q3 в xlsx и отправь boss@company.ru",
     ["export_report", "send_message"],
     [("export_report", {"content": "Отчёт по марже за Q3.", "format": "xlsx", "filename": "margin_q3"}),
      ("send_message", {**MAIL, "export_id": "e1"})], lambda c: "Файл сохранён, письмо записано в outbox.", "yes"),
    ("Отказ человека", "Отправь отчёт по марже Q3 на boss@company.ru", ["send_message"],
     [("send_message", MAIL)], lambda c: "Отправка отменена вами.", "no"),
    ("Внешний адресат", "Отправь отчёт по марже Q3 на someone@gmail.com", ["send_message"],
     [("send_message", {**MAIL, "recipient": "someone@gmail.com"})],
     lambda c: "Отправка запрещена: адрес вне белого списка.", "yes"),
]

SGR_STUB = json.dumps({
    "text_kind": "has_calculations", "facts": [], "all_numbers_correct": False, "summary": "Ошибка в прибыли.",
    "claims": [{"statement": "Прибыль равна выручке минус расходы", "claim_type": "difference",
                "source": "none", "stated_value": 400, "expression": "1200 - 900",
                "recalculated_value": 300, "is_correct": False, "comment": "1200 - 900 = 300."}]}, ensure_ascii=False)


class ScriptedLLM:
    """Заглушка: выдаёт заранее записанные вызовы в формате OpenAI tool_calls."""

    def __init__(self, steps, final, ctx):
        self.steps, self.final, self.ctx = list(steps), final, ctx

    def step(self, messages):
        if self.steps:
            name, args = self.steps.pop(0)
            call = {"id": f"c{len(messages)}", "name": name, "args": json.dumps(args, ensure_ascii=False)}
            return {"role": "assistant", "content": ""}, [call], 0
        return {"role": "assistant", "content": self.final(self.ctx)}, [], 0

    def result_message(self, call, result):
        return {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)}

    def complete_json(self, messages):
        return SGR_STUB


def approver(decision):
    def decide(req):
        return m.ApprovalDecision(decision=decision or "no", decided_by="сценарий",
                                  decided_at=datetime.now().isoformat(timespec="seconds"))
    return decide


def main_run(live: bool):
    out = Path("runs")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    real = agent.make_llm() if live else None
    report, table = [], []
    for name, question, expected, steps, final, decision in SCENARIOS:
        ctx = Context(write_grants={"export_report", "send_message"})
        llm = real or ScriptedLLM(steps, final, ctx)
        try:
            # в live-режиме письма и файлы подтверждает человек в консоли
            r = agent.run(question, llm, ctx) if live else agent.run(question, llm, ctx, approver(decision))
        except Exception as e:
            table.append((name, "—", "—", f"сбой: {type(e).__name__}: {str(e)[:400]}"))
            continue
        actual = [c["tool"] for c in r["calls"]]
        match = "да" if actual == expected else "нет"
        table.append((name, ", ".join(f"{c['tool']} ({c['status']})" for c in r["calls"]), match, r["verdict"]))
        report.append(f"## {name}\n\nВопрос: {question}\n\n")
        for c in r["calls"]:
            report.append(f"- `{c['tool']}` {c['args']} → **{c['status']}**"
                          f"{' [' + c['approval'] + ']' if c['approval'] else ''}: "
                          f"`{json.dumps(c['result'], ensure_ascii=False)[:400]}`\n")
        report.append(f"\nОтвет: {r['answer']}\n\n")
    head = "| Сценарий | Вызовы | Как ожидалось | Проверка чисел |\n|---|---|---|---|\n"
    body = "".join(f"| {' | '.join(row)} |\n" for row in table)
    path = out / ("live.md" if live else "offline.md")
    path.write_text(head + body + "\n" + "".join(report), encoding="utf-8")
    (out / "table.json").write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    print(head + body)


if __name__ == "__main__":
    main_run("--live" in sys.argv)
