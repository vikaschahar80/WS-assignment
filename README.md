# TaskFlow AI Support Ticket Resolution System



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
2. `grounding_check` — if the model could not ground its first answer in the FAQ → escalate instead of generating an unsupported answer.
3. `judge_check` — approve → finalize; revise & retries remain → regenerate; revise & retry limit hit → escalate.

### State Persistence & Checkpointing
We use `langgraph-checkpoint-sqlite` (`AsyncSqliteSaver`) to save execution state at each superstep. This enables resuming from crashes exactly where the workflow left off. SQLite state is persisted to `data/checkpoints.db`.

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
│   │   └── crud.py                  # Async CRUD for session JSON files — get_session / create_session / update_session / append_turn_to_session
│   ├── graph/
│   │   ├── workflow.py              # LangGraph graph assembly (build_support_graph / run_support_workflow)
│   │   └── nodes/
│   │       ├── classify.py          # classify_ticket
│   │       ├── handler.py           # Per-category handler logicket handlers + determine_category_route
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


---

## Setup

### 1. Create a virtual environment and install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables
```bash
cp .env.example .env
```
### 3. Run the FastAPI backend
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Visit `http://localhost:8000/docs` for interactive Swagger UI.

### 4. Run the Streamlit testing interface (separate terminal)
```bash
export BACKEND_URL=http://localhost:8000   # Windows (PowerShell): $env:BACKEND_URL="http://localhost:8000"
streamlit run streamlit_app/app.py
```
Visit `http://localhost:8501`.

### 5. Run tests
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
| No relevant FAQ / Not Grounded | `tests/test_faq_grounding.py` |
| Judge approval | `tests/test_judge_retry.py` |
| Judge revision flow | `tests/test_judge_retry.py` |
| Retry limit (3 attempts) | `tests/test_judge_retry.py` |
| New session creation | `tests/test_sessions.py` |
| Existing session continuation | `tests/test_sessions.py` |
| Session history persistence | `tests/test_sessions.py` |
| Classification node + full API E2E | `tests/test_classification.py` |
| Crash Recovery & Checkpointing | `tests/test_checkpointing.py` |

Run `pytest -v` to see all 17 tests pass.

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

