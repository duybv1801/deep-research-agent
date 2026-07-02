# Deep-Research Service

An independent microservice that runs an **agentic, multi-step research loop**
over the shared paper corpus and returns a cited markdown report.

```
plan → search → read/summarize → reflect (loop) → synthesize
```

It is a standalone FastAPI + Celery service. The Django backend only proxies to
it (see `assistant-research-backend/public_api`). See
`../DEEP_RESEARCH_SERVICE_PLAN.md` for the full design rationale.

## Architecture

| Component | Role |
|---|---|
| FastAPI (`app/main.py`, port 8002) | `POST /research`, `GET /research/{id}`, `GET /health` |
| Celery worker (`app/tasks.py`) | runs the long-running agent loop |
| Redis (DB index **1**) | Celery broker + result backend (crawler uses index 0) |
| Postgres (`deep_research_*` tables) | job + report state via SQLAlchemy |
| Qdrant (`research_papers`) | read-only vector search |
| Embedding / Reranker / LLM | reused OpenAI-compatible endpoints |

The agent loop lives in `app/agent/`:
`orchestrator.py` (control flow), `planner.py` (plan + reflect),
`retrievers.py` (embed → Qdrant → rerank), `synthesizer.py` (cited report),
`llm.py` (chat + strict-JSON), `prompts.py` (all templates).

## Run locally (without Docker)

```bash
pip install -r requirements.txt
cp .env.example .env   # edit endpoints as needed

# API
uvicorn app.main:app --host 0.0.0.0 --port 8002 --reload

# Worker (separate shell)
celery -A app.celery_app worker -l info
```

## Run with docker-compose

Two services (`deep-research`, `deep-research-worker`) are wired into
`../docker-compose.local.yml`:

```bash
docker compose -f docker-compose.local.yml up --build deep-research deep-research-worker
```

## API

```http
POST /research
{ "question": "...", "user_id": "optional", "depth": "standard|deep", "max_iters": 2 }
-> 202 { "job_id": "...", "status": "pending" }

GET /research/{job_id}
-> 200 { "job_id", "status", "question", "progress", "report?", "error?" }

GET /health
-> 200 { "status", "llm", "qdrant", "redis" }
```

`depth=standard` runs a single search iteration; `depth=deep` enables the
reflect loop (`max_iters`, default 2). The model is small (Llama-3-8B), so
prompts are deliberately simple and JSON-constrained, with graceful fallbacks at
every step (parse failure, endpoint down) so jobs never hang silently.

### Via the Django gateway

```http
POST /api/deep-research/        -> proxies POST /research
GET  /api/deep-research/<id>/   -> proxies GET  /research/{id}
```

## Tests

```bash
pytest app/tests          # mocked LLM + retriever, no network needed
```
