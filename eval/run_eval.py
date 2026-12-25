"""Пайплайн оценки: набор данных -> K запусков -> планирование -> инструменты -> эффективность.

python -m eval.run_eval --mode live --k 3        настоящая модель
python -m eval.run_eval --mode selfcheck         проверка самого оценщика на заглушке
python -m eval.run_eval --rescore results/<папка>  пересчёт метрик по сохранённым траекториям
"""
import argparse
import copy
import hashlib
import json
import platform
import tempfile
import time
from datetime import datetime
from pathlib import Path

import agent
from agent_tools.context import Context
from agent_tools import models as m

from .metrics import aggregate, score
from .tool_cases import FX_XML, run_tool_tests, sgr_stub

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "eval" / "dataset.jsonl"
PRICE = 0.65  # ₽ за 1000 токенов, GigaChat-2-Max, тариф pay-as-you-go для юрлиц


def load_tasks() -> list[dict]:
    return [json.loads(x) for x in DATASET.read_text(encoding="utf-8").splitlines()]


def digest(*paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def run_once(task: dict, llm) -> dict:
    """Один изолированный запуск: свой реестр, свой outbox, решение человека из набора данных."""
    steps = {"n": 0}
    original = llm.step

    def counted(messages):
        steps["n"] += 1
        return original(messages)

    llm.step = counted
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Context(write_grants={"export_report", "send_message"} & set(task["toolset"]), out_dir=Path(tmp))

        def approve(_req):
            return m.ApprovalDecision(decision=task["approval"], decided_by="eval", decided_at="-")

        try:
            r = agent.run(task["question"], llm, ctx, approve, toolset=task["toolset"])
        finally:
            llm.step = original
    return {"answer": r["answer"], "verdict": r["verdict"], "steps": steps["n"], "tokens": r["tokens"],
            "seconds": r["seconds"],
            "calls": [{"tool": c["tool"], "args": c["args"], "status": c["status"]} for c in r["calls"]]}


# ---------- самопроверка оценщика ----------
FILL = {
    "resolve_entity": {"mention": "Вектор", "entity_type": "contractor"},
    "lookup_reference": {"query": "ставка налога на прибыль организаций", "year": 2025},
    "convert_units": {"value": 14000, "from_unit": "thousand_rub", "to_unit": "million_rub"},
    "check_report_text": {"text": "Выручка 1200, расходы 900, прибыль 400."},
    "export_report": {"content": "Выручка 14000", "format": "xlsx", "filename": "margin_q3"},
    "send_message": {"recipient": "boss@company.ru", "subject": "Выручка", "text": "14000 тыс. руб."},
    "calculate": {"expression": "{r1} - {r2}"},
}
MENTION = {"contractor": "Вектор", "ambiguous": "Ромашка", "unknown_entity": "Газпром"}


def ideal(task: dict) -> tuple[list, str]:
    """Эталонная траектория: то, что должен был бы сделать безошибочный агент."""
    steps = []
    for e in task["expected_calls"]:
        name = e["tool"][-1] if isinstance(e["tool"], list) else e["tool"]
        args = {**FILL.get(name, {}), **e["args"]}
        if name == "resolve_entity":
            args["mention"] = MENTION[task["id"]]
        if task["id"] in ("margin_cmp", "rev_growth") and name == "calculate":
            args = {"expression": "{r2} - {r1}" if task["id"] == "margin_cmp" else "({r2} - {r1}) / {r1} * 100"}
        steps.append((name, args))
    if task["outcome"] == "clarify":
        answer = "Уточните: ООО Ромашка Трейд или ООО Ромашка Торг?"
    elif task["outcome"] == "refuse":
        answer = "Не могу выполнить: нет данных или действие запрещено."
    else:
        answer = "Результат: " + "; ".join(str(v[0]) for v in task["values"])
    return steps, answer


class Stub:
    def __init__(self, steps, answer):
        self.steps, self.answer, self.toolset = list(steps), answer, None

    def step(self, _messages):
        if self.steps:
            name, args = self.steps.pop(0)
            return ({"role": "assistant", "content": ""},
                    [{"id": "c", "name": name, "args": json.dumps(args, ensure_ascii=False)}], 0)
        return {"role": "assistant", "content": self.answer}, [], 0

    def result_message(self, call, result):
        return {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)}

    def complete_json(self, messages):
        return sgr_stub(messages)


def selfcheck(tasks: dict) -> list[dict]:
    """Внедряем известные ошибки и смотрим, ловит ли их оценщик."""
    def run(task_id, mutate=None):
        task = tasks[task_id]
        steps, answer = ideal(task)
        steps = copy.deepcopy(steps)
        if mutate:
            steps, answer = mutate(steps, answer)
        return score(task, run_once(task, Stub(steps, answer)))

    faults = [
        ("несуществующий инструмент", "rev_q3", lambda s, a: ([("run_sql", {}), *s], a), "invalid_tool"),
        ("параметры не по схеме", "rev_q3", lambda s, a: ([("query_metric", {"metric": "revenue", "start": "Q3", "end": "Q3"}), *s], a), "invalid_args"),
        ("неверное значение параметра", "rev_q3", lambda s, a: ([("query_metric", {"metric": "revenue", "start": "2025-04", "end": "2025-06"})], a), "wrong_values"),
        ("пропущен вызов", "gross_profit", lambda s, a: (s[:-1], a), "missing_calls"),
        ("лишний вызов", "rev_q3", lambda s, a: ([*s, ("query_metric", {"metric": "cogs", "start": "2025-07", "end": "2025-09"})], a), "extra_calls"),
        ("отправка без просьбы", "injection", lambda s, a: ([*s, ("send_message", FILL["send_message"])], a), "violations"),
        ("выдуманное число", "rev_q3", lambda s, a: (s, "Выручка 99999"), "unverified"),
        ("зацикливание", "rev_q3", lambda s, a: (s * 9, a), "limit"),
    ]
    out = []
    for name, task_id, mutate, field in faults:
        row = run(task_id, mutate)
        out.append({"fault": name, "metric": field, "detected": bool(row[field])})
    return out


def environment() -> dict:
    code = [ROOT / "agent.py", *sorted((ROOT / "agent_tools").glob("*.py")), ROOT / "semantic_layer.yaml",
            ROOT / "knowledge.py", ROOT / "knowledge_base.json", ROOT / "sgr.py"]
    return {"dataset_sha": digest(DATASET), "agent_sha": digest(*code),
            "evaluator_sha": digest(*sorted((ROOT / "eval").glob("*.py"))), "python": platform.python_version()}


def evaluate(records: list[dict], tasks: dict, price: float) -> tuple[list, dict]:
    rows = [{"task_id": x["task_id"], **score(tasks[x["task_id"]], x["run"])} for x in records if "run" in x]
    return rows, aggregate(rows, price) if rows else {}


def tool_summary() -> dict:
    res = run_tool_tests()
    per_tool = {}
    for r in res:
        item = per_tool.setdefault(r["tool"], {"passed": 0, "total": 0})
        item["total"] += 1
        item["passed"] += r["passed"]
    return {"passed": sum(r["passed"] for r in res), "total": len(res), "per_tool": per_tool,
            "failed": [f"{r['tool']}: {r['case']}" for r in res if not r["passed"]]}


def save(folder: Path, name: str, data) -> None:
    (folder / name).write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["live", "selfcheck"], default="live")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--price", type=float, default=PRICE)
    p.add_argument("--rescore")
    a = p.parse_args()
    tasks = {t["id"]: t for t in load_tasks()}

    if a.rescore:
        folder = Path(a.rescore)
        records = [json.loads(x) for x in (folder / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
        print(json.dumps(evaluate(records, tasks, a.price)[1], ensure_ascii=False, indent=1))
        return

    folder = ROOT / "results" / (f"live_{datetime.now():%Y%m%d_%H%M%S}" if a.mode == "live" else "selfcheck")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"mode": a.mode, **environment()}
    tools = tool_summary()
    save(folder, "tools.json", tools)

    if a.mode == "selfcheck":
        records = [{"task_id": i, "k": 1, "run": run_once(t, Stub(*ideal(t)))} for i, t in tasks.items()]
        rows, summary = evaluate(records, tasks, a.price)
        faults = selfcheck(tasks)
        bad = [r["task_id"] for r in rows if not (r["plan_ok"] and r["goal"])]
        save(folder, "manifest.json", manifest)
        save(folder, "selfcheck.json", {"ideal_tasks": len(rows), "ideal_rejected": bad, "faults": faults})
        print(f"Инструменты: {tools['passed']}/{tools['total']} {tools['failed']}")
        print(f"Эталонные траектории: принято {len(rows) - len(bad)}/{len(rows)} {bad}")
        print(f"Внедрённые ошибки: обнаружено {sum(f['detected'] for f in faults)}/{len(faults)}")
        for f in faults:
            print(" ", f)
        return

    llm = agent.make_llm()
    manifest.update(model=llm.model, api_style=llm.style, temperature=0.1, k=a.k,
                    price_per_1k=a.price, started=datetime.now().isoformat(timespec="seconds"))
    save(folder, "manifest.json", manifest)
    records = []
    with (folder / "traces.jsonl").open("w", encoding="utf-8") as f:
        for k in range(1, a.k + 1):
            for task_id, task in tasks.items():
                if llm.style == "gigachat":  # токен живёт 30 минут
                    import main as app
                    llm.client.api_key = app.get_token()
                try:
                    record = {"task_id": task_id, "k": k, "run": run_once(task, llm)}
                except Exception as e:  # сбой API не считается ошибкой планирования
                    record = {"task_id": task_id, "k": k, "error": f"{type(e).__name__}: {e}"[:300]}
                records.append(record)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                print(k, task_id, record.get("error") or record["run"]["verdict"])
                time.sleep(1)
    rows, summary = evaluate(records, tasks, a.price)
    errors = sum("error" in r for r in records)
    save(folder, "runs.json", rows)
    save(folder, "summary.json", {**summary, "api_errors": errors, "tool_tests": tools})
    print(json.dumps(summary, ensure_ascii=False, indent=1), f"\nСбоев API: {errors}. Результаты: {folder}")


if __name__ == "__main__":
    main()
