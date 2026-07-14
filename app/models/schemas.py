
from typing import Literal, Optional

from pydantic import BaseModel, Field

Category = Literal["billing", "technical", "account", "subscription", "general", "security"]
Urgency = Literal["low", "medium", "high", "critical"]
Sentiment = Literal["positive", "neutral", "negative", "highly_negative"]
JudgeDecision = Literal["approve", "revise"]
Status = Literal["approved", "revised_approved", "human_review"]


# ---------- Structured LLM outputs ----------

class ClassificationResult(BaseModel):
    """Structured output of the classify_ticket node."""

    category: Category
    urgency: Urgency
    sentiment: Sentiment
    summary: str = Field(description="One or two sentence summary of the customer's issue")


class FaqSelectionResult(BaseModel):
    """Structured output of the select_faq node."""

    faq_ids: list[str] = Field(default_factory=list, description="IDs of FAQ entries relevant to the ticket")


class JudgeResult(BaseModel):
    """Structured output of the judge_response node."""

    score: int = Field(ge=0, le=10)
    decision: JudgeDecision
    feedback: str


# ---------- API request/response shapes ----------

class TicketRequest(BaseModel):
    """Request body for POST /api/v1/support/tickets/process."""

    session_id: str
    ticket_id: str
    message: str


class TicketResponse(BaseModel):
    """Response body for POST /api/v1/support/tickets/process."""

    session_id: str
    ticket_id: str
    category: Category
    urgency: Urgency
    sentiment: Sentiment
    selected_faq_ids: list[str]
    judge_score: Optional[int] = None
    retry_count: int
    status: Status
    human_review_required: bool
    response: str


class SessionTurn(BaseModel):
    """One stored turn of a support session, as persisted by session_store.py."""

    timestamp: str
    ticket_id: str
    customer_message: str
    category: Optional[str] = None
    urgency: Optional[str] = None
    sentiment: Optional[str] = None
    selected_faq_ids: list[str] = Field(default_factory=list)
    assistant_response: Optional[str] = None
    judge_score: Optional[int] = None
    judge_feedback: Optional[str] = None
    retry_count: int = 0
    status: Optional[str] = None
    human_review_required: bool = False


class SessionRecord(BaseModel):
    """Full stored session record returned by GET /api/v1/support/sessions/{session_id}."""

    session_id: str
    created_at: str
    updated_at: str
    turns: list[SessionTurn] = Field(default_factory=list)
