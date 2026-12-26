# Warrant

*A claim is only as good as what warrants it.*

Multi-agent research assistant: accepts a research question, plans an investigation, gathers evidence from the web and your own documents, has a critic check it for gaps, and writes a Markdown report in which every citation points to a real source. Evaluated with Ragas.

**Stack:** LangGraph · FastAPI · PostgreSQL + pgvector · OpenAI · Tavily · React + Vite + TypeScript + Tailwind · LangSmith · Ragas · Docker Compose

---

## Measured results

Measured on 2026-12-25 on a [50-question golden dataset](eval/golden.jsonl): half answered from the web, half from documents, and 34 of the 50 outside AI. These are for the production config (critic loop on):

| Metric | Score |
|---|---|
| **Citation accuracy** (every citation points to real evidence) | **100%** |
| **Faithfulness** | **98.2%** |
| **Answer relevancy** | **89.3%** |
| **Context recall** | **98.0%** |
| **Hallucination rate** (1 − faithfulness) | **1.8%** |
| Latency / item | 20.1 s |
| Cost / item (excluding the eval judge) | $0.027 |

Full report: [`eval/results/20261225T224704Z.md`](eval/results/20261225T224704Z.md)

These scores were measured before uncited sentences were marked and the Critic's notes were passed to the Writer. A 16-question check after that change gave the same faithfulness (97.7% before and after on those questions).

### Does the critic loop help?

Not measurably. The same 50 questions were run with the loop on and off:

| | Loop on | Loop off |
|---|---|---|
| Hallucination rate | 1.8% | 2.4% |
| Latency / item | 20.1 s | 19.7 s |
| Cost / item | $0.0273 | $0.0270 |

The 0.6-point gap has a 95% interval of −0.6 to +2.0 points, so it could be chance. The loop fired on only 3 of 50 questions, and hallucination fell on one of those and rose slightly on the other two. The gap comes from the 47 questions where the loop never fired and both runs did the same work, which makes it run-to-run variation. When the loop does fire, it roughly doubles that question's time and cost.

It stays on as a cheap safety net for weak first passes, not as a proven accuracy gain. Comparison: [`critic_on_vs_off_50.md`](eval/results/critic_on_vs_off_50.md). An earlier [16-question experiment](eval/results/critic_three_way.md) showed that the original, looser trigger fired far too often and cost about twice as much; its hallucination differences were also within noise.

---

## Architecture

```mermaid
flowchart TD
    UI["React UI\nVite · TypeScript · Tailwind"]

    subgraph backend["FastAPI Backend · Python 3.11"]
        AUTH["Auth · httpOnly JWT cookies\nPOST /auth/login · /refresh · /logout"]
        API["REST + SSE Endpoints\nJWT-protected"]

        subgraph graph["LangGraph StateGraph · bounded critic loop"]
            direction LR
            PL["Planner\n3–6 sub-questions"]
            RS["Researcher\nweb + RAG tools"]
            CR["Critic\ngroundedness judge"]
            WR["Writer\ncited Markdown"]
            CV["Citation Validator\ndrop · renumber"]

            PL --> RS --> CR
            CR -->|"groundedness < 0.70\nAND gaps ≥ 2"| RS
            CR --> WR --> CV
        end

        AUTH --> API --> PL
    end

    subgraph datalayer["Data Layer"]
        direction LR
        DB[("PostgreSQL\n+ pgvector")]
        WEB["Tavily\nWeb Search"]
        LS["LangSmith\n(optional)"]
    end

    UI <-->|"httpOnly JWT cookies"| AUTH
    UI <-->|"POST /research · GET /stream SSE"| API
    RS -->|"RAG (per-user scoped)"| DB
    RS -->|"live web search"| WEB
    CV -- "reports & evidence" --> DB
    AUTH -. "users · refresh_tokens" .-> DB
    backend -. "traces" .-> LS
```

**Five agents, one graph:**

| Agent | Role |
|---|---|
| **Planner** | Decomposes the question into 3–6 targeted sub-questions |
| **Researcher** | Tool-using loop over `web_search` + `rag_retrieve`; returns structured `Evidence` |
| **Critic** | LLM-as-judge emitting a groundedness score, coverage gaps and contradictions; the last two are passed to the Writer |
| **Writer** | Synthesizes a Markdown report citing evidence by `[ev:i]` markers; reports both sides where evidence conflicts and says where it is missing |
| **Citation Validator** | Drops claims whose citation is not real, marks uncited sentences, assigns final `[1..k]` numbering + sources list (a URL, or the document and passage, e.g. `notes.pdf (passage 3)`); repairs near-miss citation tokens and flags uncited reports (see below) |

**How the Citation Validator handles the Writer's citations** (pure code, no LLM):

| Writer output | What happens |
|---|---|
| Exact `[ev:i]`, index in range | Renumbered to `[1..k]`; `## Sources` built to match |
| Near-miss token: `[ev0]`, `[ev 0]`, `[EV:0]`, `[ev-0]` | Repaired to `[ev:i]`, then handled as above |
| `[ev:i]` pointing past the evidence list | Whole sentence dropped |
| Unreadable `[ev…]` token (e.g. `[ev:0, ev:3]`) or a bare `[n]` | Whole sentence dropped (display numbers are assigned only by the validator) |
| `Claim. [ev:i]` (citation after the full stop) | Counted as part of the sentence before it |
| Sentence with no citation at all | Kept, but marked `[uncited]`; the UI shows the mark and a count. A sentence wrapped over several lines is checked as one, and a bold label line such as `**Running costs**` is not a claim |
| No citations survive | Report flagged `low_confidence`; no `## Sources` |

`citations_valid` is `true` only if the Writer's original output used the exact `[ev:i]` format, every index resolved, and at least one citation was present. `low_confidence` is set when more than half the cited sentences were dropped, or when none remain. Neither changes when a sentence is marked `[uncited]`: such a sentence may be covered by a citation later in its paragraph, or by nothing, and the mark tells the reader to check. The validator confirms that a cited source exists, not that it supports the sentence.

---

## Quick start

Requires Docker and a `.env` file with your keys (copy from `.env.example`):

```bash
git clone https://github.com/Nishaant-Soni/Warrant.git
cd Warrant

cp .env.example .env          # fill in OPENAI_API_KEY, TAVILY_API_KEY, and JWT_SECRET
docker compose up --build
```

`JWT_SECRET` is required — generate one with:

```bash
python -c 'import secrets; print(secrets.token_urlsafe(64))'
```

Three services start:

| Service | URL | Purpose |
|---|---|---|
| **React UI** | http://localhost:5173 | Register/sign in, submit questions, stream progress, read cited reports |
| **API** | http://localhost:8000 | FastAPI backend (Swagger at `/docs`) |
| **DB** | localhost:5432 | PostgreSQL + pgvector (schema applied on first boot) |

The API image has the embedding model (`BAAI/bge-small-en-v1.5`, 384-dim) baked in — no download on first run. The frontend container installs `node_modules` into a named volume on first boot (~30 s one-time cost).

Open `http://localhost:5173`, register an account, and submit a research question. All API endpoints except `/health` require a valid session cookie — use the UI for interactive access, or exercise the API directly via the Swagger docs at `http://localhost:8000/docs`.

---

## What's built

| Phase | Status | Summary |
|---|---|---|
| **Foundation** | ✅ | FastAPI + PostgreSQL/pgvector, one-command Docker bring-up, baked embedding model |
| **Retrieval** | ✅ | Document ingestion (chunk + embed + store), pgvector similarity search, Tavily web search |
| **Agent graph** | ✅ | `ResearchState` contract, 5 agent nodes, LangGraph `StateGraph` with bounded critic loop |
| **Async API** | ✅ | `POST /research` fires background run; SSE streams per-agent progress; full status lifecycle; LangSmith tracing |
| **Reliability** | ✅ | Per-call timeouts + retries, failed searches reported to the agent instead of failing the run, strict-schema Planner/Critic output with one retry, token budgets, clean failure path (the runner's database writes run on their own threads and connections time out after 5 s, so an unreachable database never freezes the API; the failed status is retried if the database is down, and a run that still ended without one is shown and saved as failed by the run list, detail and progress stream), startup zombie sweep, rate limiting on write endpoints, FK data-integrity guard on evidence persistence |
| **Eval harness** | ✅ | 50-question golden dataset (half web, half document corpus; two-thirds outside AI), self-authored seed corpus, run/score/report pipeline; Ragas faithfulness + answer relevancy + context recall; LangSmith cost tracking |
| **Critic tuning** | ✅ | Tightened gate avoids the original's ~2× cost; no measurable effect on hallucination (n=50) |
| **React UI** | ✅ | Ink-on-paper design with light and dark themes (follows the system setting), SSE-driven progress steps, Markdown report under the question it answers, a warning when the citation check fails, a citation highlighter (selecting a citation marks its claim and its source together; a click anywhere clears the claim's mark, and the source stays marked until another citation is picked, the same one is picked again, or Escape), document list with delete, recent-runs sidebar, live per-run quality scores (Ragas faithfulness, answer relevancy, hallucination rate) |
| **Authentication** | ✅ | JWT httpOnly cookies (access + refresh); rotation backed by `refresh_tokens` table; per-user data isolation (sessions, documents, fail-closed RAG scoping); React login/signup UI with transparent auto-refresh |

---

## HTTP endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | public | Liveness check |
| `POST` | `/auth/register` | public | Register a new account |
| `POST` | `/auth/login` | public | Sign in; sets httpOnly access + refresh cookies |
| `POST` | `/auth/refresh` | cookie | Rotate tokens; issues a new cookie pair |
| `POST` | `/auth/logout` | cookie | Clears cookies; revokes refresh token server-side |
| `GET` | `/auth/me` | cookie | Return current user (used for page-refresh rehydration) |
| `POST` | `/documents` | required | Ingest raw text (JSON body) — chunk + embed + store |
| `POST` | `/documents/upload` | required | Ingest a file (`.txt` / `.md` / `.pdf`, ≤ 5 MB) |
| `GET` | `/documents` | required | List your documents, newest first |
| `DELETE` | `/documents/{id}` | required | Delete a document and its embeddings; past reports keep the passages they used (204) |
| `POST` | `/research` | required | Start an async run; returns `session_id` immediately (202) |
| `GET` | `/research?limit=N` | required | List the authenticated user's recent runs |
| `GET` | `/research/{id}` | required | Poll status; returns report + `citations_valid` + `low_confidence` once done, plus live quality scores (`metrics_pending` is `true` while they're still being computed) |
| `GET` | `/research/{id}/evidence` | required | Structured evidence for a session |
| `GET` | `/research/{id}/stream` | required | SSE stream of per-agent progress, read from the saved run status (~1 s granularity; any number of viewers) |

**Live quality scores.** After each run finishes, a background task scores the report with Ragas (faithfulness, answer relevancy, and hallucination rate = 1 − faithfulness) using an LLM judge, and saves the scores on the report. Scores usually arrive within ~5–15 s. The UI re-polls `GET /research/{id}` every 3 s only while `metrics_pending` is `true`. The server ends the wait 90 s after completion, so polling is always capped, and the UI then shows "Quality scores unavailable." Scoring needs the `[eval]` dependencies (installed in the Docker image; locally, `pip install -e ".[eval]"`) and adds a few judge calls of OpenAI cost per run. Context recall needs reference answers, so it exists only in the offline eval harness.

**Rate limiting.** The write endpoints are rate-limited (`slowapi`), keyed per authenticated user when logged in and per IP otherwise; a tripped limit returns `429`. Read-only GETs (status poll, SSE stream, list) are intentionally unlimited so the UI's polling isn't throttled. Limits: `POST /research` 10/min, `POST /documents[/upload]` and `DELETE /documents/{id}` 20/min (per user); `POST /auth/login` 10/min, `POST /auth/register` 5/min (per IP). Toggle with `RATE_LIMIT_ENABLED` (default on). Storage is in-process (single container); Redis is the multi-worker scale path.

---

## Security

Prompt injection can't be fully *prevented* (an LLM reads whatever lands in its context), so the design focuses on **containment** — limiting what a hijacked agent can do:

- **Read-only tools.** Agents only `web_search` and `rag_retrieve` — no code execution, no arbitrary HTTP (the agent supplies a search *query*, never a URL → no SSRF), no destructive DB actions. An injection can at most influence report text, not take an action.
- **Fail-closed per-user isolation.** RAG retrieval is an exact search scoped to the requesting user in SQL (no shared vector index, so other users' documents can't crowd out yours); retrieving across users is an explicit offline-only opt-in, so a missing owner id raises rather than leaking another user's corpus.
- **Untrusted-content fencing.** Web/document snippets, and the draft and critique written from them, are wrapped in untrusted-data markers (with anti-spoofing), and the Researcher, Critic and Writer prompts are told to treat fenced content as data, never instructions.
- **Grounded output.** The citation validator drops any claim whose citation doesn't resolve to real evidence, bounding injected misinformation.
- **Safe rendering.** The report is rendered with `react-markdown` (no raw-HTML plugin, sanitized link schemes, no `dangerouslySetInnerHTML`); a frontend test locks this so XSS can't be silently reintroduced.
- **Auth, rate limiting, and input size caps** as described above.

---

## Local development

Run the DB in Docker, the backend and frontend on the host for hot-reload:

```bash
# ── Clone ────────────────────────────────────────────────────────────────────
git clone https://github.com/Nishaant-Soni/Warrant.git
cd Warrant

# ── Backend ──────────────────────────────────────────────────────────────────
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                    # fill in OPENAI_API_KEY, TAVILY_API_KEY, JWT_SECRET

docker compose up -d db                 # Postgres + pgvector on localhost:5432
uvicorn app.main:app --reload           # http://localhost:8000

# ── Frontend (separate shell) ─────────────────────────────────────────────────
cd frontend
npm install
npm run dev                             # http://localhost:5173
```

`VITE_API_URL` defaults to `http://localhost:8000`. Override in `frontend/.env.local` if your API port differs.

---

## Eval harness

```bash
docker compose up -d db
pip install -e ".[eval]"                 # Ragas + LangChain judge stack (pinned)

# Full pipeline over all 50 golden items (~20 min, about $1.40 plus ~$1.20 to score)
python -m eval.run

# Cheaper alternatives
python -m eval.run --only-retrievability  # corpus check only, no LLM calls
python -m eval.run --limit 2              # smoke: first 2 items only

# Score and render
python -m eval.score                      # all six metric families
python -m eval.score --skip-ragas         # deterministic only (no judge cost)
python -m eval.report                     # writes eval/results/<run-id>.md

# A/B compare two scored runs
python -m eval.compare \
  --a <run-id-a> --b <run-id-b> \
  --name my_experiment \
  --label-a "Variant A" --label-b "Variant B"
```

The golden set covers AI plus medicine, law, economics, history, environment, science, arts, sport and more. Every reference fact was checked against the pages listed in the item's `sources`. The five `fictional-org` questions are about invented organisations, so only the document corpus can answer them; one tests whether a newer policy is preferred over an outdated one. The eval runs in its own database (`<app database>_eval`, created automatically on the same server), so users' uploads can't affect the scores. Each report lists the items where the critic loop fired.

Artifacts land in `eval/runs/<run-id>/` (gitignored). Per item: `report.md`, `evidence.jsonl`, `result.json`. Run-level: `scores.json`, `meta.json`, `retrievability.json`.

---

## Tests

```bash
# Fast unit tests — no external dependencies required
pytest -q

# Full suite (needs Postgres running)
docker compose up -d db
RUN_DB_TESTS=1 RUN_MODEL_TESTS=1 RUN_WEB_TESTS=1 RUN_LLM_TESTS=1 pytest -q
```

| Flag | What it enables |
|---|---|
| `RUN_DB_TESTS=1` | Tests requiring a live Postgres instance |
| `RUN_MODEL_TESTS=1` | Tests loading the real embedding model |
| `RUN_WEB_TESTS=1` | Live Tavily web-search test (needs `TAVILY_API_KEY`) |
| `RUN_LLM_TESTS=1` | Live LLM call via Planner (needs `OPENAI_API_KEY`) |

> **`RUN_DB_TESTS=1` wipes your local app data.** The tests use the database in `DATABASE_URL` (the same `research` database the app uses) and `TRUNCATE` the users, documents, chunks, sessions, evidence and reports tables before each test. Back up anything you care about first, or point `DATABASE_URL` at a separate test database.

Frontend checks:

```bash
cd frontend
npm run typecheck   # tsc --noEmit, must be clean
npm run lint        # ESLint (typescript-eslint + react-hooks)
npm run test        # vitest: time helper, api layer, safe report rendering, auth context, live-metrics polling
npm run build       # production bundle
```

---

## Lint / format

```bash
ruff check .          # lint (CI gate)
ruff format .         # apply formatting
```

---

## Configuration

All settings from environment variables / `.env` (see [`.env.example`](./.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | — | Postgres connection string |
| `OPENAI_API_KEY` | — | LLM agents + Ragas judge |
| `TAVILY_API_KEY` | — | Web search (Researcher node + live test) |
| `LANGSMITH_API_KEY` | *(optional)* | Enable LangSmith tracing |
| `LANGSMITH_PROJECT` | `warrant` | LangSmith project name |
| `LLM_TIMEOUT_SECONDS` | `120` | Per-call LLM hang ceiling |
| `LLM_MAX_RETRIES` | `2` | LLM retries on transient errors |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local sentence-transformer (384-dim) |
| `MAX_ITERATIONS` | `2` | Hard cap on the critic loop-back |
| `JWT_SECRET` | — | **Required.** Token signing key — generate with `python -c 'import secrets; print(secrets.token_urlsafe(64))'` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `15` | Access token lifetime |
| `REFRESH_TOKEN_EXPIRE_DAYS` | `7` | Refresh token lifetime |
| `COOKIE_SECURE` | `false` | Set `true` in production (HTTPS only). Must be `false` for local `http://localhost` dev |
| `RATE_LIMIT_ENABLED` | `true` | Rate-limit the write endpoints (per-endpoint limits in `app/api/ratelimit.py`); set `false` for load testing |
| `VITE_API_URL` | `http://localhost:8000` | API base URL for the React app |
