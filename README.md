# Deep-Research Service

An independent FastAPI + Celery microservice with **two engines**, selected per
request via the `mode` field:

- **`mode="rag"`** (default) — an agentic, multi-step research loop over the
  shared paper corpus that returns a cited markdown report. Fast, cheap, CPU-only.
  ```
  plan → search → read/summarize → reflect (loop) → synthesize
  ```
- **`mode="scientist"`** — the full **AI-Scientist-v2** pipeline: it generates a
  research idea (grounded in our corpus via RAG), runs experiments through a
  best-first tree search, aggregates plots, gathers citations, writes a LaTeX
  paper, and auto-reviews it. Produces a **PDF** plus artifacts. Needs a GPU, a
  strong LLM, and a LaTeX toolchain.
  ```
  ideation (RAG-grounded) → experiments (tree search) → plots → citations → writeup (PDF) → review
  ```

The Django backend only proxies to it (see `assistant-research-backend/public_api`).
See `../DEEP_RESEARCH_SERVICE_PLAN.md` and `../DEEP_RESEARCH_V2_UPGRADE_PLAN.md`
for the design rationale.

## Scientist mode (AI-Scientist-v2)

The pipeline wraps the upstream `../AI-Scientist-v2` checkout — that code is
imported and driven, never modified. Integration lives in:

| File | Role |
|---|---|
| `app/agent/scientist_engine.py` | orchestrates the 6-step pipeline behind the Celery job, reports progress |
| `app/agent/ideation.py` | `question` + Qdrant RAG grounding → AI-Scientist idea JSON |
| `app/agent/llm_router.py` | flexible LLM routing: `vllm/<model>` → vLLM, else hosted providers |

**LLM selection** is per-role via env (`SCI_MODEL_*`). Each value is one of:
`vllm/<served-model>` (routed to `VLLM_BASE_URL`), `gpt-4o`/`o1` (OpenAI),
`claude-3-5-sonnet-*` (Anthropic), `gemini-*` (Gemini). See `.env.example`.

**Prerequisites** (scientist mode only): NVIDIA GPU + CUDA, a capable LLM
(a small local model will fail at code/paper writing), LaTeX (`pdflatex`,
`poppler`, `chktex` — baked into `Dockerfile.scientist`), and optionally
`S2_API_KEY` (Semantic Scholar, for citations/novelty). Jobs run for **hours**;
the Celery time limit is raised accordingly.

Artifacts are written to `EXPERIMENTS_DIR` (a shared volume) and served via
`GET /research/{id}/pdf`, `/tree`, `/artifacts`.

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
# rag mode (default)
POST /research
{ "question": "...", "mode": "rag", "depth": "standard|deep", "max_iters": 2 }
-> 202 { "job_id": "...", "status": "pending" }

# scientist mode (full AI-Scientist-v2 pipeline -> PDF)
POST /research
{ "question": "...", "mode": "scientist",
  "keywords": "...", "tldr": "...", "abstract": "...",
  "writeup_type": "icbinb|normal", "skip_writeup": false, "skip_review": false,
  "model_writeup": "vllm/...", "model_review": "gpt-4o" }
-> 202 { "job_id": "...", "status": "pending" }

GET /research/{job_id}
-> 200 { "job_id", "status", "question", "progress", "report?", "error?" }
   # scientist report adds: pdf_url, tree_url, artifact_dir, review, idea, token_usage

GET /research/{job_id}/pdf         -> the generated paper (application/pdf)
GET /research/{job_id}/tree        -> unified_tree_viz.html (tree search)
GET /research/{job_id}/artifacts   -> { artifact_dir, files: [...] }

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
