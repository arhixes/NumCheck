"""Логика инструментов. Каждая функция получает проверенную модель и контекст."""
import ast
import difflib
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import httpx
import yaml

import knowledge
from sgr import analyze as sgr_analyze
from . import models as m
from .context import Context, ToolError

ROOT = Path(__file__).resolve().parent.parent
LAYER = yaml.safe_load((ROOT / "semantic_layer.yaml").read_text(encoding="utf-8"))
MAX_ROWS = 20
MONEY = {"rub": 1, "thousand_rub": 1e3, "million_rub": 1e6, "billion_rub": 1e9}
RATIO = {"share": 1.0, "percent": 0.01}


def _metric(ctx: Context, name: str) -> dict:
    if name not in ctx.allowed_metrics:
        raise ToolError(f"нет прав на метрику {name}")
    return LAYER["metrics"][name]


def _months(metric: str) -> list[str]:
    rows = LAYER["income_tax"] if metric == "income_tax" else LAYER["sales"]
    return sorted({r[0] for r in rows})


# ---------- чтение ----------
def list_metrics(a: m.ListMetrics, ctx: Context) -> dict:
    return {"metrics": [
        {"name": n, "title": d["title"], "unit": d["unit"], "dimensions": d["dimensions"]}
        for n, d in LAYER["metrics"].items()
        if n in ctx.allowed_metrics and (not a.topic or a.topic.lower() in d["topic"])
    ]}


def describe_metric(a: m.DescribeMetric, ctx: Context) -> dict:
    d, months = _metric(ctx, a.metric), _months(a.metric)
    return {"name": a.metric, "title": d["title"], "formula": d["formula"], "unit": d["unit"],
            "periods": [months[0], months[-1]], "data_updated": LAYER["data_updated"]}


def resolve_entity(a: m.ResolveEntity, ctx: Context) -> dict:
    def norm(s):
        return re.sub(r"\b(ооо|ао|пао|ип)\b|[«»\"]", "", s.lower()).strip()

    query, found = norm(a.mention), []
    for eid, title in LAYER["dimensions"][a.entity_type].items():
        name = norm(title)
        score = 0.9 if query in name else difflib.SequenceMatcher(None, query, name).ratio()
        if query == name:
            score = 1.0
        if score >= 0.6:
            found.append({"id": eid, "title": title, "score": round(score, 2)})
    found = sorted(found, key=lambda x: -x["score"])[:3]
    ambiguous = len(found) > 1 and found[0]["score"] - found[1]["score"] < 0.1
    return {"candidates": found, "needs_clarification": ambiguous or not found}


def query_metric(a: m.QueryMetric, ctx: Context) -> dict:
    d = _metric(ctx, a.metric)
    for dim in [*a.filters, *([a.group_by] if a.group_by else [])]:
        if dim not in d["dimensions"]:
            raise ToolError(f"измерение {dim} недоступно для {a.metric}")
    for dim, value in a.filters.items():
        if value not in LAYER["dimensions"][dim]:
            raise ToolError(f"нет значения {value} в измерении {dim}: вызови resolve_entity")
    months = _months(a.metric)
    if a.start < months[0] or a.end > months[-1]:
        raise ToolError(f"нет данных: доступен период {months[0]}..{months[-1]}")

    if a.metric == "income_tax":
        groups = {"все": [[x[1]] for x in LAYER["income_tax"] if a.start <= x[0] <= a.end]}
    else:
        index, groups = {"direction": 1, "contractor": 2}, {}
        for row in LAYER["sales"]:
            if a.start <= row[0] <= a.end and all(row[index[k]] == v for k, v in a.filters.items()):
                key = LAYER["dimensions"][a.group_by][row[index[a.group_by]]] if a.group_by else "все"
                groups.setdefault(key, []).append(row[3:5])

    rows = []
    for key, values in list(groups.items())[:MAX_ROWS]:
        if not values:
            continue
        if a.metric == "gross_margin":
            rev, cost = sum(v[0] for v in values), sum(v[1] for v in values)
            value = (rev - cost) / rev * 100
        else:
            value = sum(v[1 if a.metric == "cogs" else 0] for v in values)
        rec = ctx.add("query_metric", a.model_dump(mode="json"), value, d["unit"], f"{a.start}..{a.end}")
        rows.append({"record": rec.id, "group": key, "value": round(value, 2)})
    if not rows:
        raise ToolError("по заданным фильтрам данных нет")
    return {"metric": a.metric, "unit": d["unit"], "period": f"{a.start}..{a.end}",
            "rows": rows, "data_updated": LAYER["data_updated"]}


def lookup_reference(a: m.LookupReference, ctx: Context) -> dict:
    query = f"{a.query} {a.year}" if a.year else a.query
    return {"entries": [
        {"id": h.id, "title": h.title, "text": h.text, "valid_from": h.valid_from,
         "valid_to": h.valid_to, "source": h.source, "score": h.score}
        for h in knowledge.retrieve(query)
    ]}


_fx_cache: dict[tuple, dict] = {}


def _http_get(url: str) -> bytes:
    r = httpx.get(url, timeout=5, follow_redirects=True)
    r.raise_for_status()
    return r.content


def get_fx_rate(a: m.GetFxRate, ctx: Context) -> dict:
    key = (a.currency, a.on_date)
    if key not in _fx_cache:
        url = f"https://www.cbr.ru/scripts/XML_daily.asp?date_req={a.on_date:%d/%m/%Y}"
        try:
            root = ET.fromstring((ctx.fetch_url or _http_get)(url))
            node = next(v for v in root.findall("Valute") if v.findtext("CharCode") == a.currency)
            rate = float(node.findtext("Value").replace(",", ".")) / int(node.findtext("Nominal"))
        except StopIteration:
            raise ToolError(f"Банк России не публикует курс {a.currency}")
        except Exception as e:
            raise ToolError(f"курс недоступен, пересчёт не выполняется ({type(e).__name__})")
        _fx_cache[key] = {"rate": rate, "rate_date": root.get("Date"), "source": "Банк России"}
    data = _fx_cache[key]
    rec = ctx.add("get_fx_rate", a.model_dump(mode="json"), data["rate"], "rub_per_fx", data["rate_date"])
    return {**data, "record": rec.id}


# ---------- расширение возможностей ----------
def _norm(value: float, unit: str) -> tuple[float, str]:
    if unit in MONEY:
        return value * MONEY[unit], "money"
    if unit in ("percent", "pp", "fx"):
        return value, unit
    if unit == "rub_per_fx":
        return value, "rate"
    return value, "number"


def calculate(a: m.Calculate, ctx: Context) -> dict:
    refs = re.findall(r"\{(r\d+)\}", a.expression)
    if not refs:
        raise ToolError("в выражении нет ссылок на реестр")
    try:
        tree = ast.parse(re.sub(r"\{(r\d+)\}", r"\1", a.expression), mode="eval").body
    except SyntaxError:
        raise ToolError("выражение не разобрано")

    def walk(n):
        if isinstance(n, ast.Name):
            r = ctx.get(n.id)
            return _norm(r.value, r.unit)
        if isinstance(n, ast.Constant) and n.value in (1, 12, 100, 1000):
            return float(n.value), "number"
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            v, k = walk(n.operand)
            return -v, k
        if isinstance(n, ast.BinOp):
            (x, kx), (y, ky) = walk(n.left), walk(n.right)
            if isinstance(n.op, (ast.Add, ast.Sub)):
                if kx != ky and {kx, ky} != {"percent", "pp"}:
                    raise ToolError(f"нельзя складывать и вычитать разные единицы: {kx} и {ky}")
                kind = "pp" if kx in ("percent", "pp") else kx
                return (x + y if isinstance(n.op, ast.Add) else x - y), kind
            if isinstance(n.op, ast.Mult) and {kx, ky} == {"fx", "rate"}:
                return x * y, "money"
            if isinstance(n.op, ast.Mult) and "number" in (kx, ky):
                return x * y, ky if kx == "number" else kx
            if isinstance(n.op, ast.Div):
                if y == 0:
                    raise ToolError("деление на ноль")
                if kx == ky:
                    return x / y, "number"
                if (kx, ky) == ("money", "rate"):
                    return x / y, "fx"
                if ky == "number":
                    return x / y, kx
        raise ToolError("недопустимая операция или константа")

    value, kind = walk(tree)
    unit = {"money": "rub", "number": "share", "percent": "percent", "pp": "pp",
            "fx": "fx", "rate": "rub_per_fx"}[kind]
    # деньги возвращаем в единице первой записи, чтобы не путать рубли и тысячи
    first = ctx.get(refs[0]).unit
    if unit == "rub" and first in MONEY:
        value, unit = value / MONEY[first], first
    rec = ctx.add("calculate", a.model_dump(), value, unit, sources=refs)
    return {"record": rec.id, "value": round(value, 4), "unit": unit, "sources": refs}


def compare_periods(a: m.ComparePeriods, ctx: Context) -> dict:
    old, new = ctx.get(a.old_record), ctx.get(a.new_record)
    (x, kx), (y, ky) = _norm(old.value, old.unit), _norm(new.value, new.unit)
    if kx != ky:
        raise ToolError("у записей разные единицы")
    src, params, out = [old.id, new.id], a.model_dump(), {}
    if kx == "percent":
        rec = ctx.add("compare_periods", params, new.value - old.value, "pp", sources=src)
        out["change_pp"] = {"record": rec.id, "value": round(rec.value, 2)}
    else:
        rec = ctx.add("compare_periods", params, (y - x) / (MONEY.get(old.unit, 1)), old.unit, sources=src)
        out["difference"] = {"record": rec.id, "value": round(rec.value, 2), "unit": old.unit}
    if x == 0:
        out["change_percent"] = None  # деление на ноль: процент не считается
    else:
        rec = ctx.add("compare_periods", params, (y - x) / abs(x) * 100, "percent", sources=src)
        out["change_percent"] = {"record": rec.id, "value": round(rec.value, 2)}
    return out


def convert_units(a: m.ConvertUnits, ctx: Context) -> dict:
    table = MONEY if a.from_unit in MONEY else RATIO
    if a.to_unit not in table:
        raise ToolError(f"несовместимые единицы: {a.from_unit} и {a.to_unit}")
    factor = table[a.from_unit] / table[a.to_unit]
    # значение должно уже быть в реестре, иначе у результата нет происхождения
    source = next((r.id for r in ctx.registry.values()
                   if r.unit == a.from_unit and abs(r.value - a.value) < 0.01), None)
    if source is None:
        raise ToolError("такого значения с этой единицей нет в реестре")
    rec = ctx.add("convert_units", a.model_dump(), a.value * factor, a.to_unit, sources=[source])
    return {"record": rec.id, "value": rec.value, "unit": a.to_unit, "factor": factor}


def check_report_text(a: m.CheckReportText, ctx: Context) -> dict:
    if ctx.call_model is None:
        raise ToolError("модель для проверки текста не подключена")
    text = f"{a.text}\nОтчётный год: {a.year}." if a.year else a.text
    res = sgr_analyze(text, ctx.call_model, log_path=str(ctx.out_dir / "sgr_audit.jsonl"))
    claims = []
    for c in res.audit.claims:
        verdict = {True: "верно", False: "ошибка", None: "не проверено"}[c.verdict_by_code]
        item = {"statement": c.statement, "verdict": verdict, "recalculated": c.code_recalculated}
        if c.code_recalculated is not None:
            item["record"] = ctx.add("check_report_text", {"expression": c.expression},
                                     c.code_recalculated, "share").id
        claims.append(item)
    return {"claims": claims, "references": [r.id for r in res.retrieved],
            "audit_notes": res.audit.discrepancies}


# ---------- запись (вызываются только через слой политик) ----------
def _font() -> str:
    for p in [os.getenv("PDF_FONT", ""), "C:/Windows/Fonts/arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]:
        if p and Path(p).exists():
            return p
    raise ToolError("не найден шрифт с кириллицей, задайте PDF_FONT")


def export_report(a: m.ExportReport, ctx: Context) -> dict:
    folder = ctx.out_dir / "exports" / ctx.user
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{a.filename}_{datetime.now():%Y%m%d_%H%M%S_%f}.{a.format}"
    if path.exists():
        raise ToolError("перезапись запрещена")
    if a.format == "xlsx":
        from openpyxl import Workbook
        wb = Workbook()
        for i, line in enumerate(a.content.splitlines(), 1):
            cell = wb.active.cell(i, 1, line)
            cell.data_type = "s"  # текст не должен превратиться в формулу
        wb.active.column_dimensions["A"].width = 100
        wb.save(path)
    else:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.lib.utils import simpleSplit
        from reportlab.pdfgen.canvas import Canvas
        pdfmetrics.registerFont(TTFont("cyr", _font()))
        canvas, y = Canvas(str(path)), 800
        canvas.setFont("cyr", 11)
        for line in a.content.splitlines():
            for part in simpleSplit(line, "cyr", 11, 500) or [""]:
                if y < 50:
                    canvas.showPage()
                    canvas.setFont("cyr", 11)
                    y = 800
                canvas.drawString(50, y, part)
                y -= 16
        canvas.save()
    export_id = f"e{len(ctx.exports) + 1}"
    ctx.exports[export_id] = str(path)
    return {"export_id": export_id, "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def send_message(a: m.SendMessage, ctx: Context) -> dict:
    """Демо-отправка: письмо кладётся в локальный outbox, настоящая почта не подключена."""
    outbox = ctx.out_dir / "outbox.jsonl"
    outbox.parent.mkdir(parents=True, exist_ok=True)
    body = f"Здравствуйте!\n\n{a.text}\n\nСообщение подготовлено агентом, отправку подтвердил {ctx.user}."
    message_id = f"msg{ctx.sent_count + 1}"
    with outbox.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": message_id, "to": a.recipient, "subject": a.subject, "body": body,
                            "attachment": ctx.exports.get(a.export_id)}, ensure_ascii=False) + "\n")
    ctx.sent_count += 1
    return {"message_id": message_id, "status": "записано в outbox (демо)"}


# ---------- служебные ----------
def write_audit_log(a: m.WriteAuditLog, ctx: Context) -> dict:
    """Только дозапись; каждая запись содержит хеш предыдущей."""
    path = ctx.out_dir / "audit.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    record = {"id": f"a{len(lines) + 1}", "time": datetime.now().isoformat(timespec="seconds"),
              "user": ctx.user, "question_sha256": hashlib.sha256(a.question.encode()).hexdigest(),
              "question_fragment": a.question[:80], "calls": a.calls, "verdict": a.verdict,
              "prev": json.loads(lines[-1])["hash"] if lines else ""}
    record["hash"] = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"id": record["id"]}


def request_approval(a: m.RequestApproval) -> m.ApprovalDecision:
    """Консольный канал участия человека. Всё, кроме явного «да», считается отказом."""
    print(f"\n=== Подтверждение: {a.action} ===\n{a.preview}")
    answer = input("Выполнить? [y — да / n — нет / e — изменить параметры]: ").strip().lower()
    decision, edited = "no", None
    if answer in ("y", "да"):
        decision = "yes"
    elif answer == "e":
        try:
            edited = {**a.params, **json.loads(input('Новые значения в JSON, например {"subject": "Итоги"}: '))}
            decision = "edit"
        except (ValueError, TypeError):
            print("Некорректный JSON, действие отклонено.")
    return m.ApprovalDecision(decision=decision, decided_by=os.getenv("USERNAME", "user"),
                              decided_at=datetime.now().isoformat(timespec="seconds"), edited_params=edited)
