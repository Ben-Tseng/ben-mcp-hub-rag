"""RAG Service — TF-IDF baseline + reranker, upgradeable to pgvector + embeddings.
No API key needed for baseline; swap embed() for OpenAI when you have a key.
"""
import math
import re
from collections import Counter
from pathlib import Path


def tokenize(text: str):
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text)
    cn = [t for t in tokens if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
    bigrams = [cn[i] + cn[i + 1] for i in range(len(cn) - 1)]
    # numbers with commas: 33,810 -> 33810 also
    nums = re.findall(r"\d{1,3}(?:,\d{3})+", text)
    return tokens + bigrams + [n.replace(",", "") for n in nums]


def chunk_text(text: str, size: int = 500):
    """Paragraph-aware chunking, keep heading with following paragraph."""
    lines = [l.rstrip() for l in text.splitlines()]
    chunks, cur, heading = [], "", ""
    for line in lines:
        if line.startswith("#"):
            heading = line.strip("# ").strip()
            if cur:
                chunks.append(cur)
                cur = ""
            continue
        if not line.strip():
            continue
        piece = f"[{heading}] {line.strip()}" if heading else line.strip()
        if len(cur) + len(piece) + 1 <= size:
            cur = (cur + "\n" + piece).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = piece
    if cur:
        chunks.append(cur)
    return chunks


class RAGService:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.chunks: list[str] = []
        self.sources: list[str] = []
        for f in sorted(self.data_dir.glob("*.md")):
            text = f.read_text(encoding="utf-8")
            for ch in chunk_text(text):
                self.chunks.append(ch)
                self.sources.append(f.name)
        self._build_index()

    def _build_index(self):
        self.doc_tokens = [tokenize(d) for d in self.chunks]
        self.doc_tf = [Counter(t) for t in self.doc_tokens]
        df = Counter()
        for t in self.doc_tokens:
            for w in set(t):
                df[w] += 1
        n = len(self.chunks)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        self.doc_vecs = []
        for tf in self.doc_tf:
            vec = {w: (1 + math.log(c)) * self.idf.get(w, 1) for w, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1
            self.doc_vecs.append({w: v / norm for w, v in vec.items()})

    def search(self, question: str, top_k: int = 20):
        q_tokens = tokenize(question)
        q_tf = Counter(q_tokens)
        q_vec = {w: (1 + math.log(c)) * self.idf.get(w, 1) for w, c in q_tf.items()}
        norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1
        q_vec = {w: v / norm for w, v in q_vec.items()}
        scores = []
        for i, dvec in enumerate(self.doc_vecs):
            s = sum(q_vec.get(w, 0) * v for w, v in dvec.items())
            # bonus: exact number match (e.g. 2026, 71, 15)
            q_nums = set(re.findall(r"\d+", question))
            d_nums = set(re.findall(r"\d+", self.chunks[i]))
            if q_nums & d_nums:
                s += 0.05 * len(q_nums & d_nums)
            scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.chunks[i], self.sources[i], s) for s, i in scores[:top_k] if s > 0]

    def rerank(self, question: str, candidates, top_k: int = 5):
        """Cross-encoder style rerank, lightweight version: TF-IDF score + keyword overlap."""
        q_tokens = set(tokenize(question))
        rescored = []
        for chunk, source, base in candidates:
            overlap = len(q_tokens & set(tokenize(chunk)))
            rescored.append((base + overlap * 0.02, chunk, source))
        rescored.sort(reverse=True)
        return [(chunk, source, score) for score, chunk, source in rescored[:top_k]]

    def answer(self, question: str) -> dict:
        candidates = self.search(question, top_k=20)
        top = self.rerank(question, candidates, top_k=5)
        if not top:
            return {"answer": "文档中没有找到相关信息。", "citations": [], "retrieved": []}
        # OpenAI generation when OPENAI_API_KEY is set; extractive fallback otherwise.
        try:
            from app.services.llm_service import generate_answer
        except ImportError:
            from llm_service import generate_answer  # type: ignore
        llm_text = generate_answer(
            question, [c for c, _, _ in top], [s for _, s, _ in top]
        )
        if llm_text:
            return {
                "answer": llm_text,
                "citations": sorted(set(s for _, s, _ in top)),
                "retrieved": [c for c, _, _ in top],
                "generation": "openai",
            }
        # Extractive synthesis: score sentences by token overlap + number presence,
        # pick top 6. Baseline; swap for LLM generation with a key.
        q_tokens = set(tokenize(question))
        scored = []
        for rank, (chunk, source, base) in enumerate(top):
            for sent in re.split(r"[。\n;；]", chunk):
                sent = sent.strip()
                if len(sent) < 8:
                    continue
                overlap = len(q_tokens & set(tokenize(sent)))
                has_number = 1 if re.search(r"\d", sent) else 0
                score = overlap + has_number * 2 + (5 - rank) * 0.5
                scored.append((score, sent, source))
        scored.sort(reverse=True)
        seen, picked = set(), []
        for _, sent, src in scored:
            if sent not in seen:
                seen.add(sent)
                picked.append((sent, src))
            if len(picked) >= 8:
                break
        if not picked:
            picked = [(top[0][0][:300], top[0][1])]
        answer_text = "。".join(s for s, _ in picked) + "。"
        citations = sorted(set(src for _, src in picked))
        label = "Source" if not re.search(r"[\u4e00-\u9fff]", question) else "来源"
        sep = ": " if label == "Source" else "："
        return {
            "answer": answer_text + f" [{label}{sep}{', '.join(citations)}]",
            "citations": citations,
            "retrieved": [c for c, _, _ in top],
            "generation": "extractive",
        }
