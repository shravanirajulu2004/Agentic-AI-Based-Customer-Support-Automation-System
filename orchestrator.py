"""
orchestrator.py
LangGraph StateGraph orchestrator for the Customer Support Agent pipeline.
Sequence: ticket_reader → kb_search → resolution → sentiment_escalation
           → [human_handoff if escalated] → crm_logger
"""

from typing import TypedDict, Annotated, Any
import operator

from langgraph.graph import StateGraph, END

from agents import ticket_reader, kb_search, resolution, sentiment_escalation, human_handoff, crm_logger
from memory.context_store import ContextStore

_store = ContextStore()
_store.init_db()


# ── State definition ──────────────────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    # Input
    raw_text: str
    customer_email: str
    customer_name: str
    channel: str

    # Customer DB
    customer_id: int
    customer_history_summary: str

    # Ticket DB
    ticket_id: int

    # Ticket reader outputs
    category: str
    priority: str
    ticket_summary: str
    key_phrases: list
    issue_type: str
    ticket_reader_output: dict

    # KB search outputs
    kb_results: list
    kb_context: str
    kb_best_score: float
    kb_has_match: bool

    # Resolution outputs
    draft_reply: str
    resolution_status: str
    resolution_confidence: float
    resolution_reason: str

    # Sentiment outputs
    frustration_score: int
    sentiment: str
    emotion_indicators: list
    escalation_keywords: list
    should_escalate: bool
    escalation_rules_triggered: list

    # Handoff
    handoff_brief: dict

    # CRM
    crm_logs: list
    zendesk_ticket: dict
    final_status: str

    # Meta
    pipeline_log: list
    _context_store: Any   # ContextStore instance (not serialised)


# ── Node wrappers ─────────────────────────────────────────────────────────────

def node_ticket_reader(state: AgentState) -> AgentState:
    return ticket_reader.run(state)


def node_kb_search(state: AgentState) -> AgentState:
    return kb_search.run(state)


def node_resolution(state: AgentState) -> AgentState:
    return resolution.run(state)


def node_sentiment(state: AgentState) -> AgentState:
    return sentiment_escalation.run(state)


def node_human_handoff(state: AgentState) -> AgentState:
    return human_handoff.run(state)


def node_crm_logger(state: AgentState) -> AgentState:
    return crm_logger.run(state)


# ── Routing ───────────────────────────────────────────────────────────────────

def route_after_sentiment(state: AgentState) -> str:
    if state.get("should_escalate"):
        return "human_handoff"
    return "crm_logger"


# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("ticket_reader", node_ticket_reader)
    graph.add_node("kb_search", node_kb_search)
    graph.add_node("resolution", node_resolution)
    graph.add_node("sentiment_escalation", node_sentiment)
    graph.add_node("human_handoff", node_human_handoff)
    graph.add_node("crm_logger", node_crm_logger)

    graph.set_entry_point("ticket_reader")
    graph.add_edge("ticket_reader", "kb_search")
    graph.add_edge("kb_search", "resolution")
    graph.add_edge("resolution", "sentiment_escalation")
    graph.add_conditional_edges(
        "sentiment_escalation",
        route_after_sentiment,
        {"human_handoff": "human_handoff", "crm_logger": "crm_logger"},
    )
    graph.add_edge("human_handoff", "crm_logger")
    graph.add_edge("crm_logger", END)

    return graph.compile()


_app = build_graph()


# ── Public API ────────────────────────────────────────────────────────────────

def process_ticket(
    raw_text: str,
    customer_email: str = "",
    customer_name: str = "",
    channel: str = "form",
) -> dict:
    """Process a customer ticket end-to-end. Returns the final state dict."""

    # Upsert customer
    email = customer_email or "anonymous@example.com"
    c_id = _store.upsert_customer(email, customer_name)
    customer = _store.get_customer(email)
    history_summary = customer.get("history_summary", "") if customer else ""

    # Create ticket record early (before pipeline; updated at end)
    t_id = _store.create_ticket(c_id, raw_text, channel)

    initial_state: AgentState = {
        "raw_text": raw_text,
        "customer_email": email,
        "customer_name": customer_name,
        "channel": channel,
        "customer_id": c_id,
        "customer_history_summary": history_summary,
        "ticket_id": t_id,
        "pipeline_log": [],
        "_context_store": _store,
    }

    final_state = _app.invoke(initial_state)
    return final_state
