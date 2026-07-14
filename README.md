# TaskFlow AI Support Ticket Resolution System

An AI-powered support ticket system built with **FastAPI**, **LangGraph**, **LiteLLM** (backed by **Z.ai**), and a **Streamlit** testing UI. The system classifies incoming support tickets, routes them by category, selects relevant FAQ content, generates a grounded response, and runs a minimal LLM-as-judge loop with retries before escalating unresolved cases.

---

## Important implementation notes (read first)

- **No RAG / no embeddings / no vector database.** The entire FAQ dataset (30 entries) is loaded into memory as plain JSON and passed directly to the LLM as prompt context. The LLM itself selects the relevant FAQ ID(s) for each ticket.
- **Retry limit: 3 attempts.** The assignment's base spec suggested 2 revisions; per project instruction this implementation allows **up to 3 generation attempts** before escalating. The **highest-scoring** draft across all attempts is what gets surfaced, not necessarily the last one.
- **Human review is simulated.** There is no ticketing system integration. When escalation occurs, the backend:
  - logs a `WARNING`-level log line,
  - prints a `[HUMAN REVIEW]` message to the console,
  - sets `human_review_required: true` and `status: "human_review"` in the API response,
  - still returns the best available draft response so the caller isn't left empty-handed.
- **LLM Provider: Z.ai**, accessed through **LiteLLM** using an OpenAI-compatible custom provider configuration. All LLM calls go through a single provider class (`app/llm/provider.py`) — no node initializes its own client, so switching models/providers is a pure `.env` change.

---

## Architecture

```
Receive Ticket
      │
      ▼
 Classify Ticket ──(structured LLM output: category, urgency, sentiment, summary)
      │
      ▼
 Route by Category ◄── conditional edge #1
      │
      ├── Billing Handler ─────┐
      ├── Technical Handler ───┤
      ├── Account Handler ─────┼──► Select FAQ ◄── conditional edge #2 (no match → escalate)
      ├── Subscription Handler ┤          │
      ├── General Handler ─────┘          ▼
      │                            Generate Response ◄────────────┐
      └── Security ──────────────────────► Escalate               │ (revise)
                                            │                      │
                                            ▼                      │
                                       LLM-as-Judge ── conditional edge #3
                                            │
                              ┌─────────────┼──────────────┐
                              ▼             ▼              ▼
                          Approve      Revise (retry<3) Revise (retry==3)
                              │             │              │
                              ▼             └──────────────┘
                          Finalize                          Escalate
                              │                                  │
                              ▼                                  ▼
                             END                                END
```

Three distinct **conditional branch points** make this a true LangGraph (not a linear chain):
1. `route_by_category` — category-based routing, security bypasses straight to escalation.
2. `faq_check` — no relevant FAQ found → escalate instead of generating an unsupported answer.
3. `judge_check` — approve → finalize; revise & retries remain → regenerate; revise & retry limit hit → escalate.

---

## Project Structure

```
taskflow-support-ai/
├── app/
│   ├── main.py                     # FastAPI entrypoint
│   ├── config.py                   # Centralized settings (pydantic-settings) — never os.getenv() elsewhere
│   ├── constants.py                 # Shared magic-number constants (UPPER_SNAKE_CASE)
│   ├── logging_config.py           # get_logger() + log_with_context() structured logging
│   ├── models/
│   │   ├── schemas.py               # Pydantic request/response + structured LLM output models
│   │   └── state.py                 # LangGraph state TypedDict
│   ├── llm/
│   │   └── provider.py              # LiteLLM provider layer (Z.ai) — complete() / complete_structured()
│   ├── prompts/
│   │   └── prompts.py               # Every LLM prompt used anywhere in the graph — not hardcoded in nodes
│   ├── data/
│   │   └── faqs.py                  # Async in-memory FAQ CRUD (no RAG) — get_all_faqs / get_faqs_by_ids
│   ├── storage/
│   │   └── session_store.py         # Async CRUD for session JSON files — get_session / create_session / update_session / append_turn_to_session
│   ├── graph/
│   │   ├── workflow.py              # LangGraph graph assembly (build_support_graph / run_support_workflow)
│   │   └── nodes/
│   │       ├── classify.py          # classify_ticket
│   │       ├── route.py             # handle_<category>_ticket handlers + determine_category_route
│   │       ├── select_faq.py        # select_faq + determine_faq_route
│   │       ├── generate.py          # generate_response
│   │       ├── judge.py             # judge_response + determine_judge_route
│   │       ├── finalize.py          # finalize
│   │       └── escalate.py          # escalate (simulated human review)
│   └── api/
│       └── routes.py                # /health, /tickets/process, /sessions/{id} — thin, delegates only
├── data/sessions/                   # Runtime-created session JSON files
├── streamlit_app/
│   └── app.py                       # Testing UI (HTTP calls to FastAPI only)
├── tests/                           # pytest suite, LLM calls fully mocked
├── .env.example
├── requirements.txt
├── pytest.ini
├── Dockerfile
├── docker-compose.yml
└── README.md
```

### Conventions applied

- **Function naming**: `get_/create_/update_/delete_/validate_/handle_/determine_` verb prefixes throughout; booleans (`human_review_required`) read as yes/no. All I/O-performing functions (LLM calls, file reads/writes) are `async def`.
- **Logging**: every module logs via `logger = get_logger(__name__)` + `log_with_context(logger, level, "TASK: message (file.py function_name)", context={...})` — no bare `logger.info()`/`print()` calls (except the one intentional console line in `escalate.py` simulating a human-review alert). Only `INFO` / `WARNING` / `ERROR` are used. All I/O is wrapped in `try/except` with an `ERROR` log before re-raising.
- **CRUD separation**: `session_store.py` and `data/faqs.py` are the only modules that touch storage; nodes never read/write files directly.
- **Schemas**: all request/response and structured-LLM-output shapes live in `models/schemas.py` as Pydantic models — nothing is passed around as a raw dict at the API boundary.
- **Prompts**: every prompt string lives in `prompts/prompts.py`, imported by nodes — never inlined.
- **Constants**: magic numbers (history window size, JSON parse retries) live in `constants.py` as `UPPER_SNAKE_CASE`.
- **Type hints**: every function signature has full parameter and return type hints.



---

## Setup

### 1. Clone / unzip and enter the project
```bash
cd taskflow-support-ai
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
```
Edit `.env` and set your real key:
```
ZAI_API_KEY=sk-your-real-zai-key
```
Do **not** commit `.env` — only `.env.example` is submitted.

### 4. Run the FastAPI backend
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Visit `http://localhost:8000/docs` for interactive Swagger UI.

### 5. Run the Streamlit testing interface (separate terminal)
```bash
export BACKEND_URL=http://localhost:8000   # Windows (PowerShell): $env:BACKEND_URL="http://localhost:8000"
streamlit run streamlit_app/app.py
```
Visit `http://localhost:8501`.

### 6. Run tests
```bash
pytest -v
```
All LLM calls are mocked in tests (`tests/conftest.py` + `unittest.mock.AsyncMock`), so the test suite runs without any API key or network access.

---

## Running with Docker

```bash
docker compose up --build
```
This starts:
- `backend` on `http://localhost:8000`
- `streamlit` on `http://localhost:8501`

Make sure `.env` exists (copied from `.env.example` with a real key) before running — `docker-compose.yml` loads it via `env_file`.

---

## API Reference

### `GET /health`
Returns `{"status": "ok"}`.

### `POST /api/v1/support/tickets/process`
Request:
```json
{
  "session_id": "SESSION-001",
  "ticket_id": "TICKET-1001",
  "message": "I paid for the Pro plan, but my account still shows the Free plan."
}
```
Response:
```json
{
  "session_id": "SESSION-001",
  "ticket_id": "TICKET-1001",
  "category": "subscription",
  "urgency": "medium",
  "sentiment": "negative",
  "selected_faq_ids": ["FAQ-011"],
  "judge_score": 9,
  "retry_count": 1,
  "status": "approved",
  "human_review_required": false,
  "response": "Thanks for reaching out — I'd like to help sort this out..."
}
```
Reusing an existing `session_id` continues that conversation, with prior turns fed into the classifier/generator as history.

### `GET /api/v1/support/sessions/{session_id}`
Returns the full stored session JSON (all turns, classification, FAQ IDs, judge results, statuses, timestamps). `404` if the session doesn't exist.

---

## Category-Specific Response Rules

| Category | Rule enforced in generation prompt |
|---|---|
| Billing | Never promise an automatic refund |
| Technical | Never claim an issue is fixed without customer confirmation |
| Account | Never request passwords, OTPs, or authentication codes |
| Subscription | No guaranteed immediate plan changes or automatic refunds |
| Security | Never generated — routed directly to human review |

---

## Testing Coverage

| Requirement | Test file |
|---|---|
| Billing ticket | `tests/test_routing.py` |
| Technical ticket | `tests/test_routing.py` |
| Security escalation | `tests/test_routing.py` |
| No relevant FAQ | `tests/test_faq_selection.py` |
| Judge approval | `tests/test_judge_retry.py` |
| Judge revision flow | `tests/test_judge_retry.py` |
| Retry limit (3 attempts) | `tests/test_judge_retry.py` |
| New session creation | `tests/test_sessions.py` |
| Existing session continuation | `tests/test_sessions.py` |
| Session history persistence | `tests/test_sessions.py` |
| Classification node + full API E2E | `tests/test_classification.py` |

Run `pytest -v` to see all 15 tests pass.

---

## Logging

Structured logging convention, defined once in `app/logging_config.py`:

```python
from app.logging_config import get_logger, log_with_context

logger = get_logger(__name__)

log_with_context(
    logger,
    "INFO",
    "TICKET-CLASSIFY: Classification complete (classify.py classify_ticket)",
    context={"session_id": session_id, "ticket_id": ticket_id, "category": category},
)
```
- Message format: `"TASK: description (file_name.py function_name)"`.
- Only `INFO` (normal), `WARNING` (unusual but non-fatal), and `ERROR` (something failed) are used — no bare `logger.info()`/`logger.error()` calls anywhere else in the codebase.
- `context` carries whichever of `session_id` / `ticket_id` / `category` / `retry_count` are available, so any log line can be traced back to a specific ticket.
- Every I/O call (LLM completions, session file reads/writes, FAQ file loads) is wrapped in `try/except`, logs an `ERROR` with context, and re-raises rather than failing silently.
- The one exception is `escalate.py`, which also prints a `[HUMAN REVIEW]` line to the console — that's the intentional, simulated "alert a human" signal described in the assignment scope, not a logging convention violation.

---

## Known Limitations / Scope Notes

- Human review is a **flag + log/print**, not a real escalation/ticketing workflow, per project scope.
- FAQ matching is LLM-driven text reasoning over the full dataset, not retrieval — acceptable at ~30 entries, would need re-architecting (chunking/RAG) at much larger scale.
- Session storage is local JSON files, suitable for testing/demo — not concurrent-write-safe at high scale (last-write-wins).
