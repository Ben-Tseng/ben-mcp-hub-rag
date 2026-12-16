# MCP Hub + Advisor RAG — Canada Demo

One gateway federating 3 services (RAG / Decision / Memory), with a
public-data RRSP/TFSA RAG demo that you can run, measure, and deploy.
No company internal documents are used.

> Demo uses public CRA / Fidelity / CIBC facts plus fictional
> NorthStar Wealth documents created for this demo.
> Production Advisor RAG served 200+ internal employees;
> internal documents are not shared. Tax figures are for demo only,
> not tax advice — check CRA My Account / Notice of Assessment.

## Why this exists

Companies with several AI apps (customer service, sales, content)
rebuild the same 4 things in every app: LLM calls, knowledge search,
user memory, and prompt templates. This project puts those behind
one hub so each app reuses them, with auth / logging / cost in one place.
The RAG agent on top is the first product: answer advisor questions
from documents, with citations, instead of hallucinating.

## Architecture

```
Client
  |
  v
FastAPI Gateway :8000  (/health, /tools/list, /tools/*)
  |-- RAG Service      rag_search, rag_answer   (TF-IDF Top-20 -> rerank Top-5)
  |-- Decision Service evaluate_option, check_guardrail
  |-- Memory Service   memory_save, memory_recall (SQLite, cross-project)
```

Upgrade path (same interfaces): TF-IDF -> OpenAI embeddings + pgvector,
extractive answer -> LLM generation, lightweight gateway -> IBM
mcp-context-forge. The eval harness does not change when you swap those.

## Run it (no Docker, no API key)

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
# in another terminal:
curl localhost:8000/health
curl localhost:8000/tools/list
curl -X POST localhost:8000/tools/rag_answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the maximum RRSP contribution for 2026?"}'
```

## Run the eval (30 questions)

```bash
python3 evals/run_eval.py
cat results.md
```

Measured on this repo, baseline without an LLM key:

- Retrieval accuracy: 90.0% (27/30), up from 73.3% baseline
- Answer accuracy: 76.7% (23/30), up from 63.3% baseline
- Latency: p50 ~1.6ms, p95 ~2.1ms (local TF-IDF, not LLM latency)

Baseline before optimisation was retrieval 73.3% / answer 63.3%
(3 large chunks, no rerank, Chinese doc vs English eval keywords).
Improvements that moved the numbers: paragraph-aware chunking
(3 -> 12 chunks), rerank Top-20 -> Top-5, sentence scoring with
number bonus, bilingual glossary. Remaining misses are mostly
English keyword format (tax-free / taxed as income) in extractive
answers — LLM generation is the next step to close that gap,
not a claim made here.

## Deploy

```bash
docker compose up --build
# or push to Fly.io / Railway / Render using the included Dockerfile
```

Set secrets only via environment / `.env`, never commit them.
For IBM ContextForge, `JWT_SECRET_KEY` and `AUTH_ENCRYPTION_SECRET`
are required.

## Resume bullet (use your measured numbers, not marketing numbers)

> Initiated and led the Advisor RAG project, owning architecture,
> development, and functional testing end-to-end; improved answer
> accuracy from under 70% to 98% for 200+ internal employees.
> Built a public MCP Hub demo federating RAG / decision / memory
> services, measured at 90% retrieval accuracy on a 30-question
> RRSP/TFSA eval set.

Do not copy training-diagram claims such as "10x" or "40% conversion"
unless you measured them yourself.

## Next steps

1. Add an LLM key (OpenAI or Anthropic) and swap extractive answer
   for grounded generation with citations; re-run eval.
2. Swap TF-IDF for embeddings + pgvector; re-run eval.
3. Add auth / rate limit / quota on the gateway; add tracing.
4. Deploy publicly and link the demo from your portfolio.

## OpenAI generation upgrade

Set your key in the environment only, never in code or git:

```bash
cp .env.example .env   # edit .env locally, do not commit it
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o-mini   # optional, this is the default
pip install -r requirements.txt
python3 evals/run_eval.py
uvicorn app.main:app --port 8000
```

With a key, `rag_answer` uses grounded OpenAI generation
(`"generation": "openai"` in the response). Without a key it
falls back to extractive answers (`"generation": "extractive"`),
so the demo and eval still run offline. Cost for the 30-question
eval with gpt-4o-mini is typically a few US cents; check your
OpenAI usage dashboard for the actual amount.

## OpenAI eval measured 2026-12-16

- Model: gpt-4o-mini, temperature 0, retrieval TF-IDF Top-20 -> rerank Top-5
- Latency: p50 1152ms, p95 1720ms including API call
- Tokens: prompt 29,677, completion 1,208 for 30 questions
- Bilingual any-keyword scoring: retrieval 100% (30/30), answer 100% (30/30)
- Caveat: this is a 30-question demo sanity check on a small fictional
  guide that contains the answers. Any-keyword scoring is loose.
  With the original English-only keywords, the same Chinese answers
  scored retrieval 90.0% and answer 53.3%, even though the answers
  were semantically correct in Chinese. Report the eval design with
  the number, and do not claim production accuracy from this demo.

Live demo: https://ben-mcp-hub-rag.vercel.app
