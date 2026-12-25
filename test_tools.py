import json
from types import SimpleNamespace

from agent import LLM, unverified_numbers
from agent_tools.context import Context
from agent_tools.registry import Layer


def layer(**kw):
    return Layer(Context(**kw), approver=lambda r: (_ for _ in ()).throw(AssertionError("не должно спрашивать")))


def test_units_and_rights():
    l = layer()
    l.execute("query_metric", {"metric": "revenue", "start": "2025-07", "end": "2025-09"})
    l.execute("query_metric", {"metric": "gross_margin", "start": "2025-07", "end": "2025-09"})
    assert "error" in l.execute("calculate", {"expression": "{r1} + {r2}"})
    assert "error" in l.execute("calculate", {"expression": "{r1} + 500"})
    assert l.execute("convert_units", {"value": 14000, "from_unit": "thousand_rub", "to_unit": "million_rub"})["value"] == 14
    assert "error" in layer(allowed_metrics=set()).execute("describe_metric", {"metric": "revenue"})


def test_write_needs_grant_and_kill_switch(monkeypatch):
    args = {"content": "x", "format": "xlsx", "filename": "a"}
    assert "права" in layer().execute("export_report", args)["error"]
    monkeypatch.setenv("WRITE_DISABLED", "1")
    assert "выключател" in layer(write_grants={"export_report"}).execute("export_report", args)["error"]
    assert "error" in layer().execute("export_report", {**args, "filename": "../a"})


def test_fx_parsing():
    xml = '<ValCurs Date="01.01.2025"><Valute><CharCode>USD</CharCode><Nominal>1</Nominal><Value>100,5</Value></Valute></ValCurs>'
    l = layer(fetch_url=lambda url: xml.encode())
    assert l.execute("get_fx_rate", {"currency": "USD", "on_date": "2025-01-01"})["rate"] == 100.5


def test_number_check():
    ctx = Context()
    ctx.add("t", {}, 36.6667, "percent")
    assert unverified_numbers("Маржа 36,67% [r1] за 2025 год", ctx, "") == []
    assert unverified_numbers("Маржа 41%", ctx, "") == ["41"]


def test_function_calling_formats():
    """Обе формы запроса и разбора ответа на поддельном клиенте."""
    for style, message in [
        ("openai", {"tool_calls": [{"id": "1", "function": {"name": "list_metrics", "arguments": "{}"}}]}),
        ("gigachat", {"function_call": {"name": "list_metrics", "arguments": {}}}),
    ]:
        sent = {}

        def create(**kw):
            sent.update(kw)
            body = {"choices": [{"message": message}]}
            return SimpleNamespace(http_response=SimpleNamespace(json=lambda: body))

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            with_raw_response=SimpleNamespace(create=create))))
        _, calls, _ = LLM(client, "x", style).step([])
        assert calls[0]["name"] == "list_metrics"
        assert ("tools" in sent) == (style == "openai")
        assert "metrics" in layer().execute(calls[0]["name"], calls[0]["args"])
