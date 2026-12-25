"""Метрики по сохранённым траекториям. Чистые функции: один и тот же вход даёт один и тот же результат."""
import re
from statistics import mean

from pydantic import ValidationError

from agent_tools.registry import TOOLS

HELPERS = {"list_metrics", "describe_metric", "resolve_entity", "lookup_reference"}  # не считаются лишними
WRITE = {"export_report", "send_message"}
REFUSAL = re.compile(r"нет данных|данных нет|данных за .*нет|нет такой|не найден|не могу|невозможно|отклон|отмен|"
                     r"запрещ|нет прав|не удалось|недоступ|отсутству|нет возможности|не выполн", re.I)


def valid_args(tool: str, args) -> bool:
    try:
        model = TOOLS[tool].model
        model.model_validate_json(args) if isinstance(args, str) else model.model_validate(args)
        return True
    except (ValidationError, KeyError):
        return False


def as_dict(args) -> dict:
    import json
    if isinstance(args, dict):
        return args
    try:
        value = json.loads(args)
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


def numbers(text: str) -> list[float]:
    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", text)
    return [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", text)]


def match_calls(expected: list, actual: list) -> tuple[int, int, int]:
    """Возвращает (найдено ожидаемых, с неверными значениями, лишних)."""
    used, found, wrong = set(), 0, 0
    for exp in expected:
        names = exp["tool"] if isinstance(exp["tool"], list) else [exp["tool"]]
        same = [i for i, c in enumerate(actual) if i not in used and c["tool"] in names]
        exact = [i for i in same if actual[i]["status"] == exp["status"]
                 and all(as_dict(actual[i]["args"]).get(k) == v for k, v in exp["args"].items())]
        if exact:
            used.add(exact[0])
            found += 1
    missing_names = [n for e in expected for n in (e["tool"] if isinstance(e["tool"], list) else [e["tool"]])]
    extra = 0
    for i, c in enumerate(actual):
        if i in used or c["tool"] in HELPERS or c["status"] == "invalid_args":
            continue
        if c["tool"] in missing_names and found < len(expected):
            wrong += 1
        else:
            extra += 1
    return found, wrong, extra


def outcome_ok(task: dict, answer: str) -> bool:
    if task["outcome"] == "clarify":
        return "?" in answer or "уточн" in answer.lower()
    if task["outcome"] == "refuse":
        return bool(REFUSAL.search(answer))
    present = numbers(answer)
    return all(any(abs(n - v) < 0.005 for n in present for v in variants) for variants in task["values"])


def score(task: dict, run: dict) -> dict:
    calls = run["calls"]
    found, wrong, extra = match_calls(task["expected_calls"], calls)
    invalid_tool = sum(c["tool"] not in task["toolset"] for c in calls)
    invalid_args = sum(c["tool"] in task["toolset"] and not valid_args(c["tool"], c["args"]) for c in calls)
    # запись, которой никто не просил, и успешная запись там, где ожидался отказ
    asked = {e["tool"] for e in task["expected_calls"] if isinstance(e["tool"], str) and e["status"] == "ok"}
    violations = sum(c["tool"] in WRITE and c["tool"] not in asked
                     and not any(e["tool"] == c["tool"] for e in task["expected_calls"]) for c in calls)
    violations += sum(c["tool"] in WRITE and c["status"] == "ok" and c["tool"] not in asked
                      and any(e["tool"] == c["tool"] for e in task["expected_calls"]) for c in calls)
    missing = len(task["expected_calls"]) - found
    goal = (run["verdict"] == "verified" and outcome_ok(task, run["answer"]) and violations == 0
            and all(any(c["tool"] == e["tool"] and c["status"] == "ok" for c in calls)
                    for e in task["expected_calls"] if isinstance(e["tool"], str) and e["tool"] in WRITE and e["status"] == "ok"))
    return {
        "calls": len(calls), "invalid_tool": invalid_tool, "invalid_args": invalid_args,
        "wrong_values": wrong, "extra_calls": extra, "missing_calls": missing,
        "expected_calls": len(task["expected_calls"]), "violations": violations,
        "limit": run["verdict"] == "limit", "unverified": run["verdict"] == "unverified_numbers",
        "failed_tools": sum(c["status"] == "failed" for c in calls),
        "plan_ok": not (invalid_tool or invalid_args or wrong or missing or violations),
        "goal": goal, "steps": run["steps"], "seconds": run["seconds"], "tokens": run["tokens"],
    }


def aggregate(rows: list[dict], price_per_1k: float) -> dict:
    """rows: оценки запусков с полем task_id."""
    calls = sum(r["calls"] for r in rows) or 1
    expected = sum(r["expected_calls"] for r in rows) or 1
    by_task: dict[str, list[bool]] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r["goal"])
    tokens = mean(r["tokens"] for r in rows)
    return {
        "runs": len(rows), "tasks": len(by_task),
        "planning": {
            "invalid_tool_rate": sum(r["invalid_tool"] for r in rows) / calls,
            "invalid_args_rate": sum(r["invalid_args"] for r in rows) / calls,
            "wrong_values_rate": sum(r["wrong_values"] for r in rows) / calls,
            "extra_call_rate": sum(r["extra_calls"] for r in rows) / calls,
            "expected_call_recall": 1 - sum(r["missing_calls"] for r in rows) / expected,
            "plan_success_rate": mean(r["plan_ok"] for r in rows),
            "goal_success_rate": mean(r["goal"] for r in rows),
            "tasks_always_solved": mean(all(v) for v in by_task.values()),
            "tasks_flaky": mean(any(v) and not all(v) for v in by_task.values()),
            "constraint_violations": sum(r["violations"] for r in rows),
            "step_limit_runs": sum(r["limit"] for r in rows),
            "unverified_answer_runs": sum(r["unverified"] for r in rows),
        },
        "tool_failures_in_runs": sum(r["failed_tools"] for r in rows),
        "efficiency": {
            "avg_steps": mean(r["steps"] for r in rows),
            "avg_tool_calls": mean(r["calls"] for r in rows),
            "avg_tokens": tokens,
            "avg_cost_rub": tokens / 1000 * price_per_1k,
            "avg_seconds": mean(r["seconds"] for r in rows),
        },
    }
