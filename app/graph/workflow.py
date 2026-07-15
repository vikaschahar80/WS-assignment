
from typing import Optional
from langgraph.graph import END, StateGraph

from app.graph.nodes.classify import classify_ticket
from app.graph.nodes.escalate import escalate
from app.graph.nodes.finalize import finalize
from app.graph.nodes.generate import generate_response
from app.graph.nodes.judge import determine_judge_route, judge_response
from app.graph.nodes.handler import (
    determine_category_route,
    handle_account_ticket,
    handle_billing_ticket,
    handle_general_ticket,
    handle_subscription_ticket,
    handle_technical_ticket,
)
from app.logging_config import get_logger, log_with_context
from app.models.state import SupportState

logger = get_logger(__name__)

def determine_grounding_route(state: SupportState) -> str:
    """Routes to judge, or escalates immediately if the model could not ground its first answer in the FAQ."""
    if not state.get("is_grounded", True) and state.get("retry_count", 0) == 1:
        return "escalate"
    return "judge"

def build_support_graph(checkpointer):
    """Assembles and compiles the LangGraph support ticket workflow with a checkpointer."""
    graph = StateGraph(SupportState)

    graph.add_node("classify", classify_ticket)
    graph.add_node("billing_handler", handle_billing_ticket)
    graph.add_node("technical_handler", handle_technical_ticket)
    graph.add_node("account_handler", handle_account_ticket)
    graph.add_node("subscription_handler", handle_subscription_ticket)
    graph.add_node("general_handler", handle_general_ticket)
    graph.add_node("generate", generate_response)
    graph.add_node("judge", judge_response)
    graph.add_node("escalate", escalate)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("classify")

    # Conditional branch #1: route by category (or straight to escalate for security)
    graph.add_conditional_edges(
        "classify",
        determine_category_route,
        {
            "billing_handler": "billing_handler",
            "technical_handler": "technical_handler",
            "account_handler": "account_handler",
            "subscription_handler": "subscription_handler",
            "general_handler": "general_handler",
            "escalate": "escalate",
        },
    )

    for handler_node in (
        "billing_handler",
        "technical_handler",
        "account_handler",
        "subscription_handler",
        "general_handler",
    ):
        graph.add_edge(handler_node, "generate")

    # Conditional branch #2: grounding check
    graph.add_conditional_edges(
        "generate",
        determine_grounding_route,
        {"escalate": "escalate", "judge": "judge"},
    )

    # Conditional branch #3: judge decision + retry limit
    graph.add_conditional_edges(
        "judge",
        determine_judge_route,
        {"end": "finalize", "generate": "generate", "escalate": "escalate"},
    )

    graph.add_edge("finalize", END)
    graph.add_edge("escalate", END)

    return graph.compile(checkpointer=checkpointer)


async def run_support_workflow(compiled_support_graph, input_data: Optional[SupportState], thread_id: str) -> SupportState:
    """Runs the compiled support ticket workflow to completion and returns the final state."""
    log_with_context(
        logger,
        "INFO",
        "WORKFLOW: Invoking support workflow (workflow.py run_support_workflow)",
        context={
            "session_id": input_data.get("session_id") if input_data else None,
            "ticket_id": input_data.get("ticket_id") if input_data else None,
            "thread_id": thread_id,
        },
    )

    try:
        result = await compiled_support_graph.ainvoke(input_data, config={"configurable": {"thread_id": thread_id}})
    except Exception as exc:
        log_with_context(
            logger,
            "ERROR",
            "WORKFLOW: Workflow failed mid-run, can be resumed (workflow.py run_support_workflow)",
            context={"thread_id": thread_id, "error": str(exc)},
        )
        raise

    log_with_context(
        logger,
        "INFO",
        "WORKFLOW: Support workflow completed (workflow.py run_support_workflow)",
        context={
            "session_id": result.get("session_id"),
            "status": result.get("status"),
            "human_review_required": result.get("human_review_required"),
        },
    )
    return result
