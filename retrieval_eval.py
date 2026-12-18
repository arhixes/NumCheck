"""Проверка ретривера без обращения к модели.

Для каждого текста из retrieval_dataset.csv смотрим, нашлась ли хотя бы одна нужная
группа записей на первом месте и среди найденных. 
для текстов, где справка не нужна, проверяем, что ретривер ничего не вернул.
Отдельно проверяется выбор записи по году."""
import csv

from knowledge import format_context, get_retriever

DATASET = "retrieval_dataset.csv"

# запрос и id записи, которая должна оказаться среди найденных
DATE_CASES = [
    ("Налог на прибыль за 2024 год: 20% от 500 тыс. составил 100 тыс.", "profit_tax_to_2024", "profit_tax_from_2025"),
    ("Налог на прибыль за 2025 год: 25% от 500 тыс. составил 125 тыс.", "profit_tax_from_2025", "profit_tax_to_2024"),
    ("НДС за 2024 год: 20% от 1000 тыс. составил 200 тыс.", "vat_to_2025", "vat_from_2026"),
    ("НДС за 2026 год: 22% от 1000 тыс. составил 220 тыс.", "vat_from_2026", "vat_to_2025"),
]


def main() -> None:
    retriever = get_retriever()
    rows = list(csv.DictReader(open(DATASET, encoding="utf-8-sig", newline="")))
    need = [r for r in rows if r["нужные_группы"].strip()]
    no_need = [r for r in rows if not r["нужные_группы"].strip()]

    hit1 = hitk = 0
    relevant = returned = 0
    lengths, shown = [], []
    for r in rows:
        hits = retriever.search(r["запрос"])
        lengths.append(len(format_context(hits)))
        groups = [h.group for h in hits]
        expected = set(r["нужные_группы"].split(";")) - {""}
        if expected:
            ok1 = bool(groups) and groups[0] in expected
            okk = any(g in expected for g in groups)
            hit1 += ok1
            hitk += okk
            returned += len(groups)
            relevant += sum(g in expected for g in groups)
            shown.append((r["запрос"][:55], "+" if ok1 else ("~" if okk else "-"), [f"{h.id}:{h.score}" for h in hits]))
        else:
            shown.append((r["запрос"][:55], "пусто" if not hits else "лишнее", [f"{h.id}:{h.score}" for h in hits]))

    print("Тексты, где справка нужна:", len(need))
    print(f"  нужная запись на 1 месте: {hit1}/{len(need)}")
    print(f"  нужная запись среди найденных: {hitk}/{len(need)}")
    print(f"  точность: {relevant}/{returned} найденных записей действительно нужны")
    empty_ok = sum(1 for r in no_need if not retriever.search(r["запрос"]))
    print(f"Тексты, где справка не нужна: {empty_ok}/{len(no_need)} без лишней справки")
    print(f"Средний размер справки: {sum(lengths) / len(lengths):.0f} символов "
          f"(вся база целиком: {sum(len(e['text']) + len(e['title']) for e in retriever.entries)} символов)")
    print()
    for text, mark, items in shown:
        print(f"[{mark}] {text:55} -> {', '.join(items) or 'ничего'}")

    print("\nВыбор записи по году:")
    for text, want, avoid in DATE_CASES:
        ids = [h.id for h in retriever.search(text)]
        status = "ок" if want in ids and avoid not in ids else "ОШИБКА"
        print(f"[{status}] {text[:60]} -> {', '.join(ids)}")


if __name__ == "__main__":
    main()
