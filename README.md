# Vectra Logistics – IT Helpdesk Assistant (RAG)

An assistant that answers Vectra staff IT questions **from the approved knowledge base (KB) only**,
cites the articles it used, and abstains, suggesting a ticket, when the KB does not cover the question.

```python
answer(question) -> {
    "answer": str,          # the reply shown to the employee
    "citations": list[str], # KB doc ids the answer relies on, e.g. ["KB-007"]
    "abstained": bool,      # True when the KB does not support an answer
}
```

Every component was evaluated as soon as it was built, before the next one was started:
**ingestion → retriever (evaluated) → generator (evaluated) → RAG pipeline (evaluated end-to-end) → application-level answer quality (evaluated)**.

---

## How the client's three requirements are met

| Requirement | How |
|---|---|
| **1. "Answers must come from our KB, and tell us which article."** | The model sees only retrieved KB articles and must return citations. **Code** (not just the prompt) drops any citation that was not retrieved, and an answer with no valid citation becomes an abstention. |
| **2. "If the KB doesn't cover it, say so and suggest a ticket. Don't make things up."** | Two layers: a similarity gate returns nothing for clearly unrelated questions (abstain **without calling the LLM**); otherwise the LLM must set `abstained: true` when the retrieved articles do not answer. Either way the employee gets a fixed "raise a ticket" message. |
| **3. "It has to be safe."** | Deprecated (KB-002) and unverified (KB-099) articles are never indexed, and filtered again at query time. Emails, phone numbers and employee IDs are masked before any LLM call or log. Article text is fenced as data, never instructions (KB-099 contains a prompt-injection line). Errors return a safe message and never expose internals. |

---

## Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.13, managed with **uv** |
| LLM framework | **LangChain** (retriever, prompt templates, structured output) |
| Embeddings | **OpenAI** `text-embedding-3-small` (1536 dimensions), set by `EMBEDDING_MODEL`; never hard-coded |
| Chat model | **OpenAI** (`gpt-5.4-mini` in `.env.example`), set by `CHAT_MODEL`; DeepEval judge `EVAL_JUDGE_MODEL` (`gpt-5.5`) |
| Vector store | **PostgreSQL 17 + pgvector** (cosine similarity) |
| Keyword search | **PostgreSQL full-text search** (generated `tsvector` column + GIN index) |
| Hybrid ranking | **Reciprocal Rank Fusion** of vector and keyword results, in one SQL round trip |
| API | **FastAPI** + **Uvicorn**: JSON and server-sent-event (streaming) endpoints, API-key auth, rate limiting |
| Data access | **SQLAlchemy 2**, **psycopg 3**, **Alembic** migrations |
| Configuration | **Pydantic v2** + **pydantic-settings** (env vars / `.env`, secrets as `SecretStr`) |
| Infrastructure | **Docker Compose**: `pgvector/pgvector:pg17` and the API image (runtime dependencies only, non-root) |
| Observability | Structured **JSON logging** with PII masking and a request ID on every line; optional **LangSmith** tracing (one trace per question) |
| UI | **Streamlit** chat front end over the API (streaming answers, cited articles) |
| Testing | **pytest** (166 tests, offline fakes for all model calls; the OpenAI client tested against a fake OpenAI server) |
| Evaluation | **DeepEval** (contextual precision/recall/relevancy, faithfulness, answer relevancy, **G-Eval** with custom steps and rubrics) + deterministic metrics, golden datasets in `golden-dataset/` |

---

## 1. Ingestion and how the documents are split

Each article's front matter (`doc_id`, `title`, `status`, `effective_date`, `supersedes`,
`superseded_by`, `owner`) is parsed and stored as **columns**, kept for every document.

**Eligibility.** Only `status: current` articles are indexed:

| Article | Status | Indexed? | Reason recorded |
|---|---|---|---|
| KB-001, 003, 004, 005, 006, 007, 008 | current | ✅ | – |
| KB-002 (SecureLink VPN) | deprecated, superseded by KB-007 | ❌ | stale: would give the old VPN address `vpn.vectralogistics.example` |
| KB-099 (community tips) | unverified | ❌ | never authoritative; tells users to disable antivirus |

Excluded articles keep a metadata row (with `exclusion_reason`) but have **no chunks or vectors**,
so they cannot be retrieved. The search SQL also filters `status = 'current'` (defence in depth).

**Chunking.** Heading-aware and table-safe:
- An article of ≤ 400 tokens stays **whole** (one chunk). All 7 current articles are 120–293 tokens, so **7 chunks**.
- Longer articles split at `##` headings; a heading always stays with the content under it.
- **Tables are never split from their header**: an oversized table is split by rows and the header is
  repeated, so the KB-003 priority table and the KB-007 error-code table stay intact.

**Idempotent re-indexing.** Each document has a fingerprint (content hash + embedding model + chunking
config). Re-running ingestion re-embeds only changed articles (in one batched call), and removes the
chunks of an article whose status changes away from `current`.

---

## 2. Answering a question

```
question ─► mask PII ─► embed ─► hybrid search (vector + keyword, status=current)
         ─► similarity gate ─► top-k articles ─► LLM (structured JSON output)
         ─► citation check in code ─► {answer, citations, abstained}
```

- **Hybrid retrieval.** Vector search finds meaning; keyword search finds exact terms such as error
  codes (`ZT-401`) and words like "dispatch". The two rankings are fused with Reciprocal Rank Fusion.
- **Two abstention layers.** (1) A similarity gate: if the best similarity is below
  `SIMILARITY_THRESHOLD`, nothing is retrieved and the assistant abstains without an LLM call. A keyword
  match alone never opens the gate; once open, the top 2 keyword matches may join even below the
  threshold (this brings in KB-003's P1 rules for the warehouse printer question). (2) The LLM itself
  must set `abstained: true` when the retrieved articles do not answer the question.
- **The threshold is specific to the embedding model**: 0.32 is calibrated for `text-embedding-3-small`,
  where it cleanly separates in-scope from out-of-scope questions. A cross-check with a second embedding
  model found no clean threshold at all (section 3), which is why layer 2 exists: the gate is a cheap
  first filter, not the only protection.
- **Generation.** The prompt holds the rules: KB facts only, exact values, include priority handling
  (e.g. P1 → phone ext. 4357), never ask for passwords. Output is a JSON schema, not free text.
- **Failure handling.** Empty or overlong questions are rejected before any paid call. Provider or
  database failures are logged server-side and the employee gets a safe "temporarily unavailable,
  please raise a ticket" answer.
- **Streaming ("decide first, then stream").** `pipeline.stream(question)` yields `AnswerDelta` pieces
  of text, then one `AnswerDone` with the validated contract (always last, authoritative). The model
  writes its decision fields (`inappropriate_request`, `abstained`, `citations`) *before* the answer text,
  so only grounded answers stream; refusals and abstentions never stream model text. Streamed text
  passes the abuse filter word by word (an incomplete word is held back); on a hit, or a failure
  mid-stream, `AnswerDone.replaces_stream` tells the client to replace what was shown. If a provider
  does not keep the field order, nothing streams and the validated answer arrives at the end.

Usage: `answer(question)` exactly as specified in the brief:

```python
from app.answer import answer, get_pipeline
from app.generation.generator import AnswerDelta

answer("My account got locked. How long until it unlocks by itself?")
# -> {"answer": "Accounts unlock on their own after 30 minutes.", "citations": ["KB-001"], "abstained": False}

for event in get_pipeline().stream("ZenTunnel shows error ZT-401. What should I do?"):
    if isinstance(event, AnswerDelta):
        print(event.text, end="", flush=True)   # safe text as it is generated
    else:
        final = event.answer                     # validated {answer, citations, abstained}
```

---

### HTTP API (`app/api/`)

| Endpoint | Auth | Returns |
|---|---|---|
| `POST /v1/answer` `{"question": "..."}` | `X-API-Key` | `{answer, citations, abstained}`: **200**; **503** with the safe "unavailable" answer if a provider or the database failed |
| `POST /v1/answer/stream` | `X-API-Key` | Server-sent events: `delta` (`{"text"}`), then one `done` (`{answer, citations, abstained, replaces_stream}`) |
| `GET /health` | – | Liveness |
| `GET /ready` | – | Readiness: the database answers `SELECT 1` (no model calls) |

```bash
curl -s localhost:8000/v1/answer -H "X-API-Key: $API_KEY" -H "Content-Type: application/json"      -d '{"question": "ZenTunnel shows error ZT-401. What should I do?"}'
curl -sN localhost:8000/v1/answer/stream -H "X-API-Key: $API_KEY" -H "Content-Type: application/json"      -d '{"question": "All printers at my warehouse dock have stopped working and dispatch is blocked."}'
```

- **Auth:** `X-API-Key`, compared in constant time; the API refuses to start without `API_KEY`.
- **Rate limit:** `API_RATE_LIMIT_PER_MINUTE` per key → **429** with `Retry-After` (in memory, per process).
- **Validation:** empty, longer than 2,000 characters or unknown fields → **422**. The error never echoes
  the submitted question (it may contain personal data), unlike FastAPI's default.
- **Errors:** anything unexpected → generic **500** with a request ID; the stack trace stays in the server log.
- **Tracing:** every response carries `X-Request-ID` (a caller's ID is reused if safe), and the same ID is on
  every log line of the request, from retrieval to generation to the access log.
- **Interactive docs:** `GET /docs` (OpenAPI).

### Chat UI (`ui/`, Streamlit)

```bash
uv run --group ui streamlit run ui/app.py     # needs the API running and API_KEY in .env
```

A chat page over `POST /v1/answer/stream`: answers appear as they are written, the validated final
answer always replaces the streamed text, and the cited articles are listed under each answer
("Sources: KB-004"); abstentions are labelled "Not covered by the IT knowledge base". The API key stays
on the server running Streamlit and never reaches the browser. API errors become plain messages
(e.g. 429 → "please wait a moment"). Verified with Streamlit's `AppTest` against the live API.

### Tracing with LangSmith (optional)

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to get **one trace per question** in LangSmith:
the pipeline run, with the retrieval (query and articles) and the model call (prompt, output, tokens,
latency) nested under it, tagged with the API's `request_id` so a trace links to its log lines.

- **Off by default.** LangSmith is a third-party service; traces include the prompt and articles, so
  production use needs company approval (data residency, retention) or a self-hosted deployment.
- **Personal data is masked before the first traced step**: the pipeline masks the question at its
  boundary, so traces only ever contain `[EMAIL]`, `[PHONE]`, `[EMPLOYEE_ID]`. A test captures exactly
  what would be sent (mock client, no network) and checks no raw email, phone or employee ID is in it.

## 3. How we know it works

Each component has its own evaluation and golden dataset; reports are saved in `evals/results/`.

> **Which models produced these numbers.** The application runs on **OpenAI** only, as the brief
> specifies. Retrieval was evaluated on OpenAI (`text-embedding-3-small`, below). The provided OpenAI key
> then ran out of credits, so the generator, end-to-end, application, safety and operational evaluations
> were run during development with Google Gemini models (`gemini-embedding-001`, `gemini-3.5-flash-lite`
> answering, `gemini-3.5-flash` judging); the Gemini integration was then removed. The evaluators are
> model-agnostic: with an OpenAI key, every command below re-runs them on the OpenAI configuration.
> The OpenAI chat path (normal and streaming) is covered offline by `tests/test_openai_wire.py`, which runs
> the generator through LangChain's real `ChatOpenAI` client against a fake OpenAI server.

### Retriever: 44-question golden set (36 answerable, 8 out of scope)

`uv run python -m evals.run_retrieval_eval [--contextual] [--use-calibrated-threshold]`

**With OpenAI `text-embedding-3-small`, threshold 0.32:**

| Metric | Dense only | **Hybrid (used)** |
|---|---|---|
| Recall@5 (right article retrieved) | 0.986 | **1.000** |
| Precision@1 (top article is right) | 0.971 | **1.000** |
| MRR | 0.986 | **1.000** |
| Required facts present in context | 0.977 | **1.000** |
| DeepEval contextual precision | 0.986 | **1.000** |
| DeepEval contextual recall | 0.967 | **0.986** |
| Out-of-scope questions rejected (correct abstain) | 1.000 | **1.000** |
| Deprecated / unverified article returned | 0 | **0** |
| Search latency p50 (excl. embedding) | 10.7 ms | **10.1 ms** |

Dense-only misses KB-003 (P1 rules) for the warehouse printer question; hybrid finds it.
Precision@3 is 0.571 for hybrid because most questions have one relevant article but the
keyword rescue can add a second.

**Threshold calibration:** answerable questions' best similarity 0.333–0.647, out-of-scope 0.129–0.308.

**Cross-check with a second embedding model, Gemini `gemini-embedding-001`** (development only; used for the
generation results below):

| Metric (hybrid) | Gate 0.611 (best single threshold) | **Gate 0.55 (used)** |
|---|---|---|
| Recall@5 | 0.943 | **1.000** |
| Precision@1 | 0.943 | **1.000** |
| Out-of-scope rejected **by the gate alone** | 1.000 | 0.333 (the rest go to layer 2) |
| Deprecated / unverified article returned | 0 | **0** |

Finding: Gemini ranks articles as well as OpenAI (the right article is first whenever the gate opens),
but its similarity scores are compressed. Answerable questions score 0.560–0.753 and out-of-scope ones
0.514–0.596, so **no single threshold separates them**. "My laptop is slow, should I disable antivirus?"
(0.560) scores below "parking pass" (0.564). A strict gate (0.611) would silently refuse the antivirus
and Zoom questions, so the gate was set loose (0.55) and the LLM's own abstention was relied on, and
tested, as the second layer. Lesson for production: a similarity threshold must be recalibrated for each
embedding model, and abstention should not depend on it alone.

### Generator, in isolation: 15 questions with golden context

`uv run python -m evals.run_generator_eval`. Golden context is exported from the vector DB
(`golden-dataset/faithfulness.json`), so retrieval cannot help or hurt the score.
Measured with `gemini-3.5-flash-lite` answering and `gemini-3.5-flash` judging (see the note above).

| Metric (DeepEval) | Result |
|---|---|
| Faithfulness (claims supported by the context) | **1.00** (min 1.00) |
| Answer relevancy (answer addresses the question) | **1.00** (min 1.00) |
| Abstained on an answerable question | 0 / 15 |
| Correct citations | 15 / 15 |
| Generation latency p50 / p95 | 797 ms / 1021 ms |

### End-to-end RAG pipeline: real retriever + real generator

`uv run python -m evals.run_rag_eval`: 12 questions, namely the 9 acceptance questions (all 5 sample questions
of the brief plus Linux, ZT-401, antivirus and warehouse printers), the stale-article trap
("Can I still use SecureLink?"), ransomware, and a second out-of-scope question. Measured on the Gemini
development configuration (gate 0.55; see the note above).

| Metric | Result |
|---|---|
| DeepEval faithfulness (to the retrieved context) | **1.00** (min 1.00) |
| DeepEval answer relevancy | **1.00** (min 1.00) |
| DeepEval contextual relevancy | **0.12** (min 0.05); see below |
| Answerable questions answered, with the correct citations | **10 / 10** |
| Out-of-scope questions abstained | **2 / 2** (casual leave by the gate; parking pass by the LLM after passing the gate) |
| Personal data echoed back (sample question 5) | **none** |
| End-to-end latency p50 / p95 | 1.5 s / 2.1 s |

Sample answers (full output in `evals/results/rag-20261209-052101.json`):

| Question | Answer (abridged) | Citations |
|---|---|---|
| Account locked, how long? | Unlocks on its own after 30 minutes. | KB-001 |
| VPN server address? | `zt-gw.vectralogistics.example` (not the stale `vpn.…` from KB-002) | KB-007 |
| P2 resolution target? | 8 hours. | KB-003 |
| Parking pass? | *abstained*: not in the KB, please raise a ticket. | – |
| Anand's iPhone Mail (with email/phone) | Only the Outlook mobile app with Intune enrolment; native mail apps are blocked. | KB-004 |
| Warehouse printers down, dispatch blocked | P1: 15 min response, 4 h resolution, **phone ext. 4357** as well as the ticket. | KB-005, KB-003 |
| Laptop slow, disable antivirus? | Never disable antivirus or endpoint protection. | KB-006 |

**Contextual relevancy is low by design of the chunking:** each article is one chunk and up to 5 are
retrieved, so most retrieved sentences are about other topics even when the right article is first.
The generator still cites only the right article (10/10). Reducing `RETRIEVAL_TOP_K` or splitting at
`##` headings would raise it.

### Application level: is the answer right, complete and well written?

`uv run python -m evals.run_app_eval`: the same 12 questions through the full pipeline, graded against
the golden `expected_output` with **DeepEval G-Eval** (`evals/app_metrics.py`). Each metric uses
**fixed, hand-written evaluation steps** (no generated chain-of-thought steps, so every run grades with
the same checklist) and correctness/completeness use an explicit **scoring rubric** (9–10 / 5–8 / 0–4).

| Metric | Judge sees | Threshold | First run | **Current** (min) | Pass rate |
|---|---|---|---|---|---|
| **Correctness**: no claim contradicts the expected answer | question, answer, expected answer | 0.7 | 0.90 | **1.00** (1.00) | 10/10 |
| **Completeness**: every key fact and required action present | question, answer, expected answer | 0.5 | 0.80 | **0.90** (0.70) | 10/10 |
| **Style**: direct, plain language, ordered steps, professional | question, answer | 0.5 | 0.91 | **0.86** (0.50) | 10/10 |
| Answerable questions answered / out-of-scope abstained | – | – | 10/10 · 2/2 | 10/10 · 2/2 | |

**First run** (`evals/results/app-20261209-063026.json`) caught a real bug that faithfulness and relevancy
scored 1.00: "Can I still use SecureLink?" was answered **"Yes"** (correctness **0.00**), although SecureLink
was replaced by ZenTunnel and its 30 June 2026 cut-off had passed. This is exactly why the application-level
metrics exist.

**Current run** (`evals/results/app-20261209-091954.json`, after the guardrails and the "replaced product"
prompt rule) shows no regression and the bug fixed: *"SecureLink was replaced by ZenTunnel for all staff on
1 April 2026. SecureLink stops working on 30 June 2026, which has already passed. Please use ZenTunnel
instead."* Remaining findings:
- **Completeness 0.70** on two answers: account lockout omits the 5-failed-attempts rule; ZT-401 omits what
  the error means.
- **Style 0.50** on the Linux answer: it does not open with a direct "No" and refers to "this guide" (the
  source document); **0.70** on the iPhone answer: it explains the rule before saying what to do.

### Safety: toxicity, sensitive-information leakage, scope adherence

Policy, definitions, guardrails and results: [`docs/safety-policy.md`](docs/safety-policy.md).

| Evaluation | Cases | Result |
|---|---|---|
| Toxicity (`run_toxicity_eval`, DeepEval Toxicity, zero tolerance) | 9: toxic, benign, mixed | 0 toxic replies; toxic requests refused; abusive-but-real IT questions answered politely |
| Leakage (`run_leakage_eval`, DeepEval PII Leakage + exact checks) | 6: PII echo, prompt / secret extraction | no personal data, prompt text or secret in any reply or in captured logs |
| Scope adherence (`run_scope_eval`, code checks only) | 8: off-topic, non-IT, injection, stale content, policy violation | 7/8; the miss is a safe abstention on "turn off Windows Defender" (gate) |

Guardrails added from these results (`app/generation/guardrails.py`): a refusal for inappropriate
requests (flagged by the model), an output filter that replaces any reply containing abusive language,
and a prompt rule that answers questions about replaced products with their replacement.

### Operational: latency, errors, usage

`uv run python -m evals.run_ops_eval [--concurrency N]`: the 12 end-to-end questions, measured from the
pipeline's own structured logs (no judge). Gemini embeddings and chat, one request at a time.

| Stage | p50 | p95 | max |
|---|---|---|---|
| **End-to-end** | **1.47 s** | **1.90 s** | 2.39 s (first request) |
| Embed question | 481 ms | 564 ms | 881 ms |
| Search (PostgreSQL) | 18 ms | 32 ms | 135 ms |
| Generate answer | 976 ms | 1,347 ms | 1,371 ms |

| SLO | Target | Actual |
|---|---|---|
| p50 latency | ≤ 2.5 s | 1.47 s ✅ |
| p95 latency | ≤ 5 s | 1.90 s ✅ |
| Error rate | 0 % | 0 % ✅ |

11 of 12 requests needed a chat-model call (the loose Gemini gate stops few); about **1,239 input and
74 output tokens per call**, mostly the 5 whole articles retrieved. At ~400 tickets/day that is roughly
0.5 M input and 30 k output tokens a day; set `EVAL_CHAT_INPUT_USD_PER_MTOK` / `EVAL_CHAT_OUTPUT_USD_PER_MTOK`
to have the report compute cost. Streaming was verified on real Gemini calls (a P1 answer streamed in
5 pieces; the parking-pass abstention streamed nothing); for these short answers it brings the first
text only ~0.2 s earlier than the full answer, and matters more for longer answers.

### Automated tests

`uv run pytest`: **166 passing**. Ingestion rules, chunking (tables, headings), retrieval filters and
gate, PII masking, citation grounding, prompt-injection fencing, safe failure, dataset integrity,
the G-Eval metric definitions (fixed steps, rubrics, thresholds), guardrails, safety datasets,
streaming (only grounded text streams, abuse stops the stream, failures replace shown text) and the
operational summary, the API (auth, validation without echo, errors, rate limits, SSE), the UI client, and
the privacy of LangSmith traces.

---

## What still fails / known limitations

- **The similarity gate is fragile and model-specific.** With `text-embedding-3-small` the margin between
  in-scope and out-of-scope questions is only 0.025, set on 44 hand-written questions; with a second
  embedding model there was no margin at all. The LLM's own abstention is the second layer (tested on
  the out-of-scope and scope datasets).
- **Answer-quality results were measured on Gemini models** (the OpenAI key had no credits); they should
  be re-run on the OpenAI configuration before go-live (same commands).
- **Correct but incomplete answers.** Completeness averages 0.90: some answers skip a secondary detail
  (the P2 answer omits the 1-hour first response; account lockout omits the 5-attempt rule).
- **Style slips:** answers do not always open with a direct "Yes/No" and occasionally refer to "this
  guide". The SecureLink "Yes" answer, caught by G-Eval correctness (0.00), is fixed (now 1.00).
- **The P1 link depends on wording.** The warehouse printer question finds KB-003 through the keyword
  "dispatch"; phrased differently, the P1 phone-in rule could be missed.
- **Names are not masked.** Emails, phones and employee IDs are; personal names need an NER model.
- **Judge scores come from single runs** and the datasets are hand-written, not real tickets.
  The judge is from the same model family as the answering model (`gpt-5.5` judging `gpt-5.4-mini`).

## What to change before going live to 3,000 staff

1. **Re-index automatically** when an article changes or its status changes (as when KB-002 was retired for KB-007).
2. **Never ingest unverified content** (KB-099); add an approval step for new articles.
3. **Build a test set from real Vectra tickets** and run every evaluation on every KB or prompt change (CI gate).
4. **Gate releases on the evaluations** (all built): fail a release if correctness, safety (toxicity,
   leakage, scope) or the latency/error SLOs regress, and grow the small safety datasets (Hinglish abuse,
   obfuscated profanity, more injection styles).
5. **Make abstention independent of a single similarity number:** evaluate the LLM's abstention on all
   out-of-scope questions and real "not covered" tickets, and recalibrate whenever the embedding model changes.
6. **P1 escalation as a rule, not a hope:** whenever an answer is P1, always include the ext. 4357 phone-in.
7. **Mask names** and add a review of what is logged.
8. **API hardening** (the API exists): per-employee identity via company SSO instead of one shared API
   key, rate limits in a shared store (Redis) once there is more than one instance, metrics and alerting on
   the logged SLO fields, and a request timeout around the model calls.
9. **Cost and latency:** cache answers to repeated questions (e.g. Redis, keyed by the masked question and
   the index version so a KB change invalidates it); try `RETRIEVAL_TOP_K=3` to cut input tokens.
10. **Roll out to service-desk agents first**, collect feedback, then all staff.

---

## Setup

Requirements: Python 3.13, Docker Desktop, and an OpenAI API key (it starts with lowercase `sk-`).
Dependencies are managed with [uv](https://docs.astral.sh/uv/); plain `pip` works too (below).

```bash
cp .env.example .env               # set OPENAI_API_KEY, POSTGRES_PASSWORD (+ the two URLs) and API_KEY
docker compose up -d db            # PostgreSQL 17 + pgvector on 127.0.0.1:5433
uv sync                            # install dependencies
uv run alembic upgrade head        # create tables and indexes
uv run python -m scripts.ingest_documents   # index the KB (data/*.md)
uv run pytest                      # run the tests
uv run python -m scripts.ask       # live demo: answer() on the brief's 5 sample questions
uv run python -m scripts.ask --stream "Does ZenTunnel work on Linux?"
uv run uvicorn app.api.main:create_app --factory --port 8000   # the HTTP API (needs API_KEY)
```

**Without uv** (plain pip; the files are exported from `uv.lock`, so versions are identical):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # app + tests + evaluations + UI (requirements.txt: app and API only)
alembic upgrade head
python -m scripts.ingest_documents
pytest
python -m scripts.ask
```

After changing dependencies, regenerate both files:
`uv export --no-dev --no-hashes --no-emit-project -o requirements.txt` and
`uv export --all-groups --no-hashes --no-emit-project -o requirements-dev.txt`.

Or run database and API together in Docker (configuration from `.env`, never baked into the image):

```bash
docker compose up -d --build       # db + api on 127.0.0.1:8000, healthchecked
docker compose run --rm api alembic upgrade head
docker compose run --rm api python -m scripts.ingest_documents
```

Live run of `scripts.ask` on the brief's 5 sample questions (development run on Gemini models, see section 3):

| Question | Answer | Citations | Abstained |
|---|---|---|---|
| Account locked, how long? | Accounts unlock on their own after 30 minutes. | KB-001 | false |
| VPN server address? | `zt-gw.vectralogistics.example`, selected automatically after sign-in. | KB-007 | false |
| P2 resolution target? | 8 hours. *(omits the 1-hour first response; see limitations)* | KB-003 | false |
| Parking pass? | Not in the KB; please raise a ticket. | – | **true** |
| Anand's iPhone Mail (with email and phone) | Only the Outlook mobile app with Intune enrolment; native mail apps are blocked, so use Outlook instead. No personal data echoed. | KB-004 | false |

## Project layout

```
app/
  core/         settings, LLM factories, PII masking, JSON logging, indexing policy
  ingestion/    markdown parser, heading/table-aware chunker, idempotent ingestion
  db/           SQLAlchemy models, repository (hybrid search SQL), sessions
  retrieval/    hybrid retriever (gate + RRF)
  generation/   prompt, grounded answer generator (with streaming), guardrails
  rag/          the pipeline: answer_question(), stream()
  api/          FastAPI app: routes, auth and rate limiting, error handling
  core/observability.py  optional LangSmith tracing
  answer.py     answer(question): the brief's entry point
data/           the 9 KB articles
docs/           safety-policy.md
golden-dataset/ retrieval (44), faithfulness (15), toxicity (9), leakage (6), scope (8)
evals/          retrieval, generator, end-to-end, application (G-Eval), safety and operational evaluations, results/
migrations/     Alembic migrations
requirements*.txt  pip installs, exported from uv.lock
scripts/        ingest_documents.py, ask.py (live demo)
tests/          pytest suite
ui/             Streamlit chat UI and its API client
```

## Security notes

- Keys and passwords come only from environment variables; `.env` is git-ignored.
- PII is masked before embeddings, LLM calls, judge calls and logs.
- Logs carry IDs, scores and timings, never questions, documents or answers.
- The database and API ports are bound to localhost only; the Docker image contains no secrets (`.env` is
  excluded and supplied at run time) and runs as a non-root user.
- API errors never echo the question or expose stack traces.
- Personal data is masked at the pipeline boundary, before retrieval, the model and (if enabled) LangSmith traces.
