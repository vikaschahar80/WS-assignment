
from langgraph.graph import END, StateGraph

from app.graph.nodes.classify import classify_ticket
from app.graph.nodes.escalate import escalate
from app.graph.nodes.finalize import finalize
from app.graph.nodes.generate import generate_response
from app.graph.nodes.judge import determine_judge_route, judge_response
from app.graph.nodes.route import (
    determine_category_route,
    handle_account_ticket,
    handle_billing_ticket,
    handle_general_ticket,
    handle_subscription_ticket,
    handle_technical_ticket,
)
from app.graph.nodes.select_faq import determine_faq_route, select_faq
from app.logging_config import get_logger, log_with_context
from app.models.state import SupportState

logger = get_logger(__name__)

# Assembles and compiles the LangGraph support ticket workflow. Called once at import time.
def build_support_graph():
    
    graph = StateGraph(SupportState)

    graph.add_node("classify", classify_ticket)
    graph.add_node("billing_handler", handle_billing_ticket)
    graph.add_node("technical_handler", handle_technical_ticket)
    graph.add_node("account_handler", handle_account_ticket)
    graph.add_node("subscription_handler", handle_subscription_ticket)
    graph.add_node("general_handler", handle_general_ticket)
    graph.add_node("select_faq", select_faq)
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
        graph.add_edge(handler_node, "select_faq")

    # Conditional branch #2: FAQ found or not
    graph.add_conditional_edges(
        "select_faq",
        determine_faq_route,
        {"escalate": "escalate", "generate": "generate"},
    )

    graph.add_edge("generate", "judge")

    # Conditional branch #3: judge decision + retry limit
    graph.add_conditional_edges(
        "judge",
        determine_judge_route,
        {"end": "finalize", "generate": "generate", "escalate": "escalate"},
    )

    graph.add_edge("finalize", END)
    graph.add_edge("escalate", END)

    return graph.compile()


# Compiled once at import time; reused across requests.
compiled_support_graph = build_support_graph()


async def run_support_workflow(initial_state: SupportState) -> SupportState:
    """Runs the compiled support ticket workflow to completion and returns the final state."""
    log_with_context(
        logger,
        "INFO",
        "WORKFLOW: Invoking support workflow (workflow.py run_support_workflow)",
        context={"session_id": initial_state.get("session_id"), "ticket_id": initial_state.get("ticket_id")},
    )

    result = await compiled_support_graph.ainvoke(initial_state)

    log_with_context(
        logger,
        "INFO",
        "WORKFLOW: Support workflow completed (workflow.py run_support_workflow)",
        context={
            "session_id": initial_state.get("session_id"),
            "status": result.get("status"),
            "human_review_required": result.get("human_review_required"),
        },
    )
    return result
