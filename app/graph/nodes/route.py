
from app.logging_config import get_logger, log_with_context
from app.models.state import SupportState
from app.prompts.prompts import CATEGORY_RULES

logger = get_logger(__name__)

_CATEGORY_TO_HANDLER_NODE: dict[str, str] = {
    "billing": "billing_handler",
    "technical": "technical_handler",
    "account": "account_handler",
    "subscription": "subscription_handler",
    "general": "general_handler",
}


def _apply_category_instructions(state: SupportState, category: str) -> SupportState:
    """Writes the category-specific generation rules for `category` into state."""
    instructions = CATEGORY_RULES.get(category, "")
    log_with_context(
        logger,
        "INFO",
        f"TICKET-ROUTE: Applied {category} category instructions (route.py _apply_category_instructions)",
        context={"session_id": state["session_id"], "category": category},
    )
    return {**state, "category_instructions": instructions}


async def handle_billing_ticket(state: SupportState) -> SupportState:
    """Attaches billing-specific generation rules (e.g. no automatic refund promises)."""
    return _apply_category_instructions(state, "billing")


async def handle_technical_ticket(state: SupportState) -> SupportState:
    """Attaches technical-specific generation rules (e.g. never claim an unconfirmed fix)."""
    return _apply_category_instructions(state, "technical")


async def handle_account_ticket(state: SupportState) -> SupportState:
    """Attaches account-specific generation rules (e.g. never request passwords/OTPs)."""
    return _apply_category_instructions(state, "account")


async def handle_subscription_ticket(state: SupportState) -> SupportState:
    """Attaches subscription-specific generation rules (e.g. no guaranteed immediate changes)."""
    return _apply_category_instructions(state, "subscription")


async def handle_general_ticket(state: SupportState) -> SupportState:
    """Attaches general-ticket generation rules (stay scoped to FAQ content)."""
    return _apply_category_instructions(state, "general")


def determine_category_route(state: SupportState) -> str:
    """
    Conditional edge function used right after classification. Security
    tickets are routed straight to escalation; every other category is
    routed to its matching handler node.
    """
    category = state.get("category")

    if category == "security":
        log_with_context(
            logger,
            "INFO",
            "TICKET-ROUTE: Security ticket routed directly to escalation (route.py determine_category_route)",
            context={"session_id": state["session_id"]},
        )
        return "escalate"

    target_node = _CATEGORY_TO_HANDLER_NODE.get(category, "general_handler")
    log_with_context(
        logger,
        "INFO",
        f"TICKET-ROUTE: Routing category to {target_node} (route.py determine_category_route)",
        context={"session_id": state["session_id"], "category": category},
    )
    return target_node
