"""Повторная проверка чисел в сохранённых ответах без обращения к модели.
Реестр восстанавливается повторным выполнением записанных вызовов.

python -m eval.reverify results/live_real
"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from agent import unverified_numbers
from agent_tools import models as m
from agent_tools.context import Context
from agent_tools.registry import Layer

from .metrics import aggregate, score
from .run_eval import PRICE, environment, load_tasks
from .tool_cases import sgr_stub

MARK = "\n\nВнимание: не подтверждены числа:"


def reverify(task: dict, run: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Context(write_grants={"export_report", "send_message"}, out_dir=Path(tmp), call_model=sgr_stub)
        layer = Layer(ctx, lambda _r: m.ApprovalDecision(decision=task["approval"], decided_by="replay",
                                                         decided_at="-"), task["toolset"])
        refs = []
        for c in [c for c in run["calls"] if c["status"] == "ok"]:  # сбойные вызовы чисел не давали
            refs += [e["text"] for e in layer.execute(c["tool"], c["args"]).get("entries", [])]
        answer = run["answer"].split(MARK)[0]
        bad = unverified_numbers(answer, ctx, task["question"] + " " + " ".join(refs))
    return {**run, "answer": answer, "verdict": "unverified_numbers" if bad else "verified", "bad": bad}


def main(folder: str):
    tasks = {t["id"]: t for t in load_tasks()}
    records = [json.loads(x) for x in (Path(folder) / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    rows, left = [], []
    for x in records:
        if "run" not in x:
            continue
        run = reverify(tasks[x["task_id"]], x["run"])
        rows.append({"task_id": x["task_id"], **score(tasks[x["task_id"]], run)})
        if run["bad"]:
            left.append((x["task_id"], x["k"], run["bad"]))
    summary = aggregate(rows, PRICE)
    by_task = Counter()
    for r in rows:
        by_task[r["task_id"]] += r["goal"]
    out = {"environment": environment(), "summary": summary, "goal_by_task": {t: by_task[t] for t in tasks},
           "plan_by_task": {t: sum(r["plan_ok"] for r in rows if r["task_id"] == t) for t in tasks},
           "unverified": left}
    (Path(folder) / "reverified.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
