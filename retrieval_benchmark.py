import csv
import json
import math
import os
import sys
import time
from collections import defaultdict

from knowledge import Retriever

DATASET = sys.argv[1] if len(sys.argv) > 1 else "retrieval_dataset.csv"
KB = os.getenv("KB_PATH", "knowledge_base.json")
K = int(os.getenv("EVAL_K", "3"))


def dcg(relevances):
    return sum((2 ** rel - 1) / math.log2(i + 2)
               for i, rel in enumerate(relevances))


def main():
    with open(KB, encoding="utf-8") as f:
        entries = json.load(f)
    with open(DATASET, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("запрос", "").strip()]

    start = time.perf_counter()
    retriever = Retriever(entries)
    build_seconds = time.perf_counter() - start

    query_results = []
    positive = []
    negative = []
    for row in rows:
        expected = set(filter(None, row.get("нужные_группы", "").split(";")))
        hits = retriever.search(row["запрос"], top_k=K)
        actual = []
        for hit in hits:
            if hit.group not in actual:
                actual.append(hit.group)
        rel = [int(group in expected) for group in actual]
        if expected:
            precision = sum(rel) / K
            recall = len(set(actual) & expected) / len(expected)
            first = next((i + 1 for i, value in enumerate(rel) if value), None)
            reciprocal_rank = 1 / first if first else 0.0
            ideal = [1] * min(len(expected), K)
            ndcg = dcg(rel) / dcg(ideal) if ideal else 0.0
            positive.append((precision, recall, reciprocal_rank, ndcg))
        else:
            empty_ok = not actual
            negative.append(empty_ok)
            precision = 1.0 if empty_ok else 0.0
            recall = precision
            reciprocal_rank = precision
            ndcg = precision
        query_results.append({
            "query": row["запрос"],
            "expected_groups": sorted(expected),
            "retrieved_groups": actual,
            "precision_at_k": precision,
            "recall_at_k": recall,
        })

    repeats = 100
    start = time.perf_counter()
    for _ in range(repeats):
        for row in rows:
            retriever.search(row["запрос"], top_k=K)
    elapsed = time.perf_counter() - start
    qps = repeats * len(rows) / elapsed if elapsed else 0.0

    def mean_at(index):
        return sum(item[index] for item in positive) / len(positive) if positive else 0.0

    metrics = {
        "dataset_size": len(rows),
        "positive_queries": len(positive),
        "queries_without_relevant_context": len(negative),
        "precision_at_k": mean_at(0),
        "recall_at_k": mean_at(1),
        "mrr_at_k": mean_at(2),
        "ndcg_at_k": mean_at(3),
        "empty_result_rate_on_negative_queries": (
            sum(negative) / len(negative) if negative else None
        ),
        "k": K,
        "build_time_ms": build_seconds * 1000,
        "qps_in_process": qps,
        "knowledge_base_size_bytes": os.path.getsize(KB),
        "note": "QPS измерен без API, сети и конкурентной нагрузки; размер относится к JSON-базе, а не к RAM-индексу."
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    with open("retrieval_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "queries": query_results}, f,
                  ensure_ascii=False, indent=2)
    print("Результат сохранен в retrieval_benchmark_results.json")


if __name__ == "__main__":
    main()
