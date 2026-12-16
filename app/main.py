"""MCP Hub Gateway — FastAPI, one endpoint federating 3 services.
Run: uvicorn app.main:app --host 0.0.0.0 --port 8000
Then: curl localhost:8000/health
      curl -X POST localhost:8000/tools/rag_answer -H 'Content-Type: application/json' -d '{"question":"What is the maximum RRSP contribution for 2026?"}'
"""
import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.services.rag_service import RAGService
from app.services.memory_service import MemoryService
from app.services.decision_service import DecisionService

BASE = Path(__file__).resolve().parent.parent
rag = RAGService(BASE / "data")
# Serverless filesystems are read-only except /tmp
_db_path = Path(os.environ.get("MEMORY_DB", "/tmp/memory.db" if os.environ.get("VERCEL") else str(BASE / "memory.db")))
memory = MemoryService(_db_path)
decision = DecisionService()

app = FastAPI(title="MCP Hub — RAG / Decision / Memory", version="1.0.0")

DEMO_HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MCP Hub + RRSP/TFSA RAG Demo — Ben Zeng</title>
<style>body{font-family:system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;line-height:1.6}
input{width:100%;padding:12px;font-size:16px;box-sizing:border-box}button{padding:10px 18px;margin-top:10px;cursor:pointer}
#out{white-space:pre-wrap;background:#f6f6f6;padding:16px;border-radius:8px;margin-top:16px}
small{color:#666}</style></head><body>
<h1>MCP Hub + RRSP/TFSA RAG Demo</h1>
<p>One gateway federating RAG / Decision / Memory services. Demo data is public + fictional NorthStar Wealth documents, not tax advice.</p>
<p><small>Measured 2026-12-16: gpt-4o-mini, 30-question eval, retrieval 100%, answer 100% bilingual any-keyword (loose demo scoring, see README), p50 1152ms.</small></p>
<input id="q" value="What is the maximum RRSP contribution for 2026?">
<button onclick="ask()">Ask</button>
<div id="out">Ready.</div>
<p><small>API: <a href="/health">/health</a> · <a href="/tools/list">/tools/list</a> · <a href="/docs">/docs</a></small></p>
<script>
async function ask(){
  const out=document.getElementById('out'); out.textContent='Thinking...';
  const r=await fetch('/tools/rag_answer',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question:document.getElementById('q').value})});
  const d=await r.json(); out.textContent=d.answer+'\\n\\nGeneration: '+(d.generation||'');
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return DEMO_HTML


class Question(BaseModel):
    question: str
    user_id: str = "demo-user"
    project_id: str = "northstar-demo"


class MemorySave(BaseModel):
    user_id: str
    project_id: str
    fact: str


class DecisionReq(BaseModel):
    option: str
    context: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "services": ["rag", "decision", "memory"], "chunks": len(rag.chunks)}


@app.get("/tools/list")
def tools_list():
    return {
        "tools": [
            {"name": "rag_search", "description": "Search knowledge base with citations"},
            {"name": "rag_answer", "description": "Answer question grounded in documents"},
            {"name": "evaluate_option", "description": "Evaluate decision option with guardrails"},
            {"name": "check_guardrail", "description": "Check text against guardrails"},
            {"name": "memory_save", "description": "Save user fact"},
            {"name": "memory_recall", "description": "Recall user facts, cross-project if project_id omitted"},
        ]
    }


@app.post("/tools/rag_answer")
def rag_answer(req: Question):
    result = rag.answer(req.question)
    memory.save(req.user_id, req.project_id, f"Q: {req.question}")
    return result


@app.post("/tools/rag_search")
def rag_search(req: Question):
    candidates = rag.search(req.question, top_k=20)
    top = rag.rerank(req.question, candidates, top_k=5)
    return {"results": [{"chunk": c, "source": s, "score": round(score, 4)} for c, s, score in top]}


@app.post("/tools/evaluate_option")
def evaluate_option(req: DecisionReq):
    return decision.evaluate_option(req.option, req.context)


@app.post("/tools/memory_save")
def memory_save(req: MemorySave):
    return memory.save(req.user_id, req.project_id, req.fact)


@app.get("/tools/memory_recall")
def memory_recall(user_id: str, project_id: str | None = None):
    return {"facts": memory.recall(user_id, project_id)}


@app.get("/summary", response_class=HTMLResponse)
def summary():
    return (BASE / "app" / "summary.html").read_text(encoding="utf-8")
