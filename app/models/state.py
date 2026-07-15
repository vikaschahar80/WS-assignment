
from typing import TypedDict, Optional, Any


class SupportState(TypedDict, total=False):
    # Input
    session_id: str
    ticket_id: str
    message: str
    history: list[dict[str, Any]]
    reasoning_trace: list[dict[str, Any]]
    is_grounded: bool

    category: Optional[str]
    urgency: Optional[str]
    sentiment: Optional[str]
    summary: Optional[str]

    category_instructions: Optional[str]

    selected_faq_ids: list[str]
    selected_faqs: list[dict[str, Any]]
    draft_response: Optional[str]
    retry_count: int

    best_response: Optional[str]
    best_score: int

    judge_score: Optional[int]
    judge_decision: Optional[str]
    judge_feedback: Optional[str]

    status: Optional[str]  
    human_review_required: bool
    human_review_reason: Optional[str]
    final_response: Optional[str]
