#!/usr/bin/env python3
"""Run 30-question eval with OpenAI generation via Muse custom connector.
Retrieval is local TF-IDF Top-20 -> rerank Top-5, generation is gpt-4o-mini.
"""
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(Path.home() / "workspace/custom-connectors/custom.openai/bin"))
from app.services.rag_service import RAGService
from openai_chat import call

rag = RAGService(BASE / "data")
items = [json.loads(l) for l in (BASE / "evals" / "rrsp_tfsa_30.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def normalize(t):
    return re.sub(r"[$,%\s]", "", t.lower())


def hit(text, keywords):
    n = normalize(text)
    return any(normalize(k) in n for k in keywords)


rows, latencies, total_usage = [], [], {"prompt_tokens": 0, "completion_tokens": 0}
by_cat = defaultdict(lambda: {"total": 0, "retrieval": 0, "answer": 0})

for item in items:
    candidates = rag.search(item["question"], top_k=20)
    top = rag.rerank(item["question"], candidates, top_k=5)
    docs = [c for c, _, _ in top]
    retrieved = " ".join(docs)
    context = "\n\n---\n\n".join(docs)
    prompt = f"""你是一个加拿大税务顾问助手，只根据下面提供的文档回答。
规则：
- 只根据文档回答，不要编造数字。数字要和文档完全一致，带 $ 和逗号。
- 必须带引用来源，例如 [来源：northstar-rrsp-tfsa-guide.md]。
- 如果文档里没有答案，就说“文档中没有找到相关信息”。
- 回答用中文，简洁，先给结论再给依据。

文档：
{context}

问题：{item["question"]}

答案："""
    start = time.time()
    data = call("POST", "/v1/chat/completions", {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    })
    latencies.append((time.time() - start) * 1000)
    usage = data.get("usage", {})
    total_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
    total_usage["completion_tokens"] += usage.get("completion_tokens", 0)
    ans = data["choices"][0]["message"]["content"].strip()
    r_hit = hit(retrieved, item.get("keywords", []))
    a_hit = hit(ans, item.get("keywords", []))
    cat = item.get("category", "other")
    by_cat[cat]["total"] += 1
    by_cat[cat]["retrieval"] += int(r_hit)
    by_cat[cat]["answer"] += int(a_hit)
    rows.append({**item, "retrieval_hit": r_hit, "answer_hit": a_hit, "answer": ans})
    print(item["id"], "R", int(r_hit), "A", int(a_hit))

total = len(rows)
r_acc = sum(r["retrieval_hit"] for r in rows) / total
a_acc = sum(r["answer_hit"] for r in rows) / total
latencies.sort()
p50 = latencies[len(latencies) // 2]
p95 = latencies[int(len(latencies) * 0.95)]
print(f"检索准确率 {r_acc:.1%} 回答准确率 {a_acc:.1%} p50 {p50:.0f}ms p95 {p95:.0f}ms usage {total_usage}")

out = [
    "# RRSP / TFSA RAG Eval Results — OpenAI generation\n",
    f"总题数：{total} | 检索：TF-IDF Top-20 + rerank Top-5 | 生成：gpt-4o-mini, temperature 0\n",
    f"- 检索准确率：{r_acc:.1%} ({sum(r['retrieval_hit'] for r in rows)}/{total})",
    f"- 回答准确率：{a_acc:.1%} ({sum(r['answer_hit'] for r in rows)}/{total})",
    f"- 延迟 p50 {p50:.0f}ms / p95 {p95:.0f}ms（含 OpenAI API 调用）",
    f"- Token 用量：prompt {total_usage['prompt_tokens']}, completion {total_usage['completion_tokens']}\n",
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
        out.append(f"  - 回答：{r['answer'][:300]}")
(BASE / "results_openai.md").write_text("\n".join(out), encoding="utf-8")
print(f"结果已写到 {BASE / 'results_openai.md'}")
