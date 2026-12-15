#!/usr/bin/env python3
"""Run 30-question eval against RAGService directly (no server needed)."""
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from app.services.rag_service import RAGService

rag = RAGService(BASE / "data")
items = [json.loads(l) for l in (BASE / "evals" / "rrsp_tfsa_30.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def normalize(t):
    return re.sub(r"[$,%\s]", "", t.lower())


def hit(text, keywords):
    n = normalize(text)
    return any(normalize(k) in n for k in keywords)


rows, latencies = [], []
by_cat = defaultdict(lambda: {"total": 0, "retrieval": 0, "answer": 0})
for item in items:
    start = time.time()
    result = rag.answer(item["question"])
    latencies.append((time.time() - start) * 1000)
    retrieved = " ".join(result["retrieved"])
    r_hit = hit(retrieved, item.get("keywords", []))
    a_hit = hit(result["answer"], item.get("keywords", []))
    cat = item.get("category", "other")
    by_cat[cat]["total"] += 1
    by_cat[cat]["retrieval"] += int(r_hit)
    by_cat[cat]["answer"] += int(a_hit)
    rows.append({**item, "retrieval_hit": r_hit, "answer_hit": a_hit})

total = len(rows)
r_acc = sum(r["retrieval_hit"] for r in rows) / total
a_acc = sum(r["answer_hit"] for r in rows) / total
latencies.sort()
p50 = latencies[len(latencies) // 2]
p95 = latencies[int(len(latencies) * 0.95)]

print(f"检索准确率 {r_acc:.1%} ({sum(r['retrieval_hit'] for r in rows)}/{total})")
print(f"回答准确率 {a_acc:.1%} ({sum(r['answer_hit'] for r in rows)}/{total})")
print(f"延迟 p50 {p50:.1f}ms p95 {p95:.1f}ms")

out = [
    "# RRSP / TFSA RAG Eval Results\n",
    f"总题数：{total} | 方法：TF-IDF Top-20 + rerank Top-5 + 抽取式合成回答 | 无 API Key 基线\n",
    f"- 检索准确率：{r_acc:.1%} ({sum(r['retrieval_hit'] for r in rows)}/{total})",
    f"- 回答准确率：{a_acc:.1%} ({sum(r['answer_hit'] for r in rows)}/{total})",
    f"- 延迟 p50 {p50:.1f}ms / p95 {p95:.1f}ms\n",
    "## 按类别\n",
    "| 类别 | 题数 | 检索 | 回答 |",
    "|---|---|---|---|",
]
for cat, s in sorted(by_cat.items()):
    out.append(f"| {cat} | {s['total']} | {s['retrieval']/s['total']:.1%} | {s['answer']/s['total']:.1%} |")
out.append("\n## 回答没命中的题\n")
for r in rows:
    if not r["answer_hit"]:
        out.append(f"- {r['id']} [{r['category']}] {r['question']}")
(BASE / "results.md").write_text("\n".join(out), encoding="utf-8")
print(f"结果已写到 {BASE / 'results.md'}")
