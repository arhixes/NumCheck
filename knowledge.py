"""Лексический ретривер (BM25) по небольшой базе знаний: формулы и ставки.

Как работает:
1. Тексты записей и запрос приводятся к основам слов (первые 5 букв), числа и
   служебные слова отбрасываются.
2. Записи ранжируются по BM25.
3. Если в запросе есть год (например, 2025), записи со сроком действия, который
   не покрывает этот год, отбрасываются.
4. В ответ попадают не больше TOP_K записей, у которых оценка выше порога.
   Если ничего не подошло, возвращается пустой список и в промпт ничего не добавляется.

Отключить ретривер можно переменной окружения USE_RETRIEVAL=0.
"""
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

KB_PATH = os.getenv("KB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.json"))
ENABLED = os.getenv("USE_RETRIEVAL", "1") != "0"

TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "3"))
MIN_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "3.0"))   # абсолютный порог оценки BM25
RELATIVE = float(os.getenv("RETRIEVAL_RELATIVE", "0.5"))     # доля от оценки лучшей записи
STEM_LEN = int(os.getenv("RETRIEVAL_STEM_LEN", "5"))             # сколько первых букв слова оставлять
K1, B = 1.5, 0.75

STOPWORDS = {
    "и", "в", "во", "на", "по", "с", "со", "к", "у", "о", "об", "от", "до", "за", "из", "не", "а", "но",
    "как", "что", "это", "то", "же", "или", "при", "для", "был", "была", "было", "были", "стал", "стала",
    "стало", "составил", "составила", "составило", "составили", "составляет", "составляют", "равна", "равно",
    "тыс", "млн", "руб", "год", "года", "году", "итого",
}


def stem(word: str, length: int = STEM_LEN) -> str:
    """Грубая основа слова: первые несколько букв (по умолчанию 5). Для русского языка этого
    хватает, чтобы «прибыль», «прибыли» и «прибылью» совпали."""
    return word[:length]


def tokenize(text: str, stem_len: int = STEM_LEN) -> list[str]:
    text = text.lower().replace("ё", "е").replace("%", " процент ")
    words = re.findall(r"[а-яa-z]+", text)  # числа не берём
    return [stem(w, stem_len) for w in words if w not in STOPWORDS and len(w) > 1]


@dataclass
class Hit:
    id: str
    group: str
    title: str
    text: str
    score: float
    valid_from: str | None
    valid_to: str | None
    source: str | None


class Retriever:
    def __init__(self, entries: list[dict], stem_len: int = STEM_LEN):
        self.entries = entries
        self.stem_len = stem_len
        self.docs = []
        for e in entries:
            title = tokenize(e["title"], stem_len)
            keywords = tokenize(" ".join(e.get("keywords", [])), stem_len)
            body = tokenize(e["text"], stem_len)
            # заголовок и ключевые слова весят больше, поэтому повторяются
            self.docs.append(Counter(title * 2 + keywords * 2 + body))
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(entries)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = set(tokenize(query, self.stem_len))
        result = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in q:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / self.avg_len))
            result.append(s)
        return result

    def search(self, query: str, top_k: int = TOP_K, min_score: float = MIN_SCORE,
               relative: float = RELATIVE) -> list[Hit]:
        years = {int(y) for y in re.findall(r"(?<!\d)(20\d{2})(?!\d)", query)}
        ranked = sorted(zip(self.scores(query), self.entries), key=lambda x: -x[0])
        hits = []
        for score, e in ranked:
            if score < min_score:
                break
            if years and not _covers(e, years):
                continue
            if hits and score < relative * hits[0].score:
                break
            hits.append(Hit(e["id"], e.get("group", e["id"]), e["title"], e["text"], round(score, 2),
                            e.get("valid_from"), e.get("valid_to"), e.get("source")))
            if len(hits) == top_k:
                break
        return hits


def _covers(entry: dict, years: set[int]) -> bool:
    """Запись без срока действия подходит всегда. Иначе нужен хотя бы один год внутри срока."""
    start, end = entry.get("valid_from"), entry.get("valid_to")
    if not start and not end:
        return True
    lo = date.fromisoformat(start).year if start else 0
    hi = date.fromisoformat(end).year if end else 9999
    return any(lo <= y <= hi for y in years)


_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        with open(KB_PATH, encoding="utf-8") as f:
            _retriever = Retriever(json.load(f))
    return _retriever


def retrieve(text: str) -> list[Hit]:
    """Главная функция: найти записи базы знаний, полезные для текста отчёта."""
    if not ENABLED:
        return []
    return get_retriever().search(text)


def format_context(hits: list[Hit]) -> str:
    """Текст справки для промпта. Пустая строка, если ничего не найдено."""
    if not hits:
        return ""
    lines = []
    for h in hits:
        period = ""
        if h.valid_from or h.valid_to:
            period = f" (действует: с {h.valid_from or 'давних пор'} по {h.valid_to or 'настоящее время'})"
        lines.append(f"[{h.id}] {h.title}{period}: {h.text}")
    return "\n".join(lines)


CONTEXT_HEADER = (
    "Справка из базы знаний. Формулы, определения и ставки бери отсюда, а числа только из текста "
    "отчёта. Если справка не относится к тексту, не используй её."
)


def context_block(hits: list[Hit]) -> str:
    """Готовый блок для добавления в запрос к модели. Пустая строка, если справка не нужна."""
    if not hits:
        return ""
    return f"\n\n{CONTEXT_HEADER}\n<справка>\n{format_context(hits)}\n</справка>"
