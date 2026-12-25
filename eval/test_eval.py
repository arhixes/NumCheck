from eval.run_eval import Stub, ideal, load_tasks, run_once, selfcheck
from eval.metrics import score
from eval.tool_cases import run_tool_tests


def test_tools():
    assert [r for r in run_tool_tests() if not r["passed"]] == []


def test_evaluator():
    tasks = {t["id"]: t for t in load_tasks()}
    for t in tasks.values():
        row = score(t, run_once(t, Stub(*ideal(t))))
        assert row["plan_ok"] and row["goal"], (t["id"], row)
    assert all(f["detected"] for f in selfcheck(tasks))


def test_schemas_fit_gigachat():
    from agent_tools.registry import function_specs

    def walk(node):
        if isinstance(node, dict):
            assert "anyOf" not in node
            if node.get("type") == "object":
                assert "properties" in node
        for child in (node.values() if isinstance(node, dict) else node if isinstance(node, list) else []):
            walk(child)

    walk(function_specs())
