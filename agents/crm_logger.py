"""
agents/crm_logger.py
Agent 5 – Logs everything to SQLite + Zendesk, updates customer history with Groq summarisation.
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from groq import Groq
from tools.crm_client import ZendeskClient
import config

_client = Groq(api_key=config.GROQ_API_KEY)
_zendesk = ZendeskClient()

SUMMARISE_PROMPT = """You are updating a customer's support history summary.
Given the existing summary and the new interaction, write a concise updated summary (max 200 words).
Focus on: recurring issues, frustration trend, resolutions given, escalations.
Return ONLY the summary text, no JSON, no markdown."""


def _update_history_summary(existing: str, new_interaction: dict) -> str:
    user_prompt = f"""Existing Summary:
{existing or 'No previous history.'}

New Interaction:
Category: {new_interaction.get('category')}
Issue: {new_interaction.get('ticket_summary')}
Frustration Score: {new_interaction.get('frustration_score')}
Resolution: {new_interaction.get('resolution_status')}
Was Escalated: {new_interaction.get('should_escalate')}"""

    response = _client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": SUMMARISE_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


def run(state: dict) -> dict:
    context_store = state.get("_context_store")
    ticket_id = state.get("ticket_id")
    customer_id = state.get("customer_id")

    logs = []

    if context_store and ticket_id:
        # ── Update ticket status ───────────────────────────────────────────────
        final_status = "escalated" if state.get("should_escalate") else "resolved"
        context_store.update_ticket(
            ticket_id,
            category=state.get("category", ""),
            priority=state.get("priority", "normal"),
            status=final_status,
        )

        # ── Log each agent's interaction ──────────────────────────────────────
        for entry in state.get("pipeline_log", []):
            context_store.log_interaction(
                ticket_id=ticket_id,
                agent_name=entry["agent"],
                input_text="",
                output_text=json.dumps(entry["output"]),
            )

        # ── Update customer frustration score ─────────────────────────────────
        if customer_id:
            context_store.update_customer_frustration(
                customer_id, state.get("frustration_score", 0)
            )

            # ── Update customer history summary via Groq ───────────────────────
            customer = context_store.get_customer(state.get("customer_email", ""))
            existing_summary = customer.get("history_summary", "") if customer else ""
            new_summary = _update_history_summary(existing_summary, state)
            context_store.update_customer_summary(customer_id, new_summary)
            logs.append(f"Customer history updated: {new_summary[:100]}...")

        logs.append(f"Ticket #{ticket_id} logged as {final_status}")

    # ── Zendesk sync ──────────────────────────────────────────────────────────
    zendesk_result = {}
    try:
        tags = [state.get("category", ""), state.get("priority", "")]
        if state.get("should_escalate"):
            tags.append("escalated")

        zendesk_result = _zendesk.create_ticket(
            subject=f"[{state.get('priority', 'normal').upper()}] {state.get('ticket_summary', 'Support ticket')}",
            body=state.get("raw_text", ""),
            requester_email=state.get("customer_email", "customer@example.com"),
            priority=state.get("priority", "normal"),
            tags=[t for t in tags if t],
        )

        if state.get("should_escalate") and state.get("handoff_brief"):
            _zendesk.add_internal_note(
                zendesk_result.get("id", "MOCK"),
                json.dumps(state.get("handoff_brief"), indent=2),
            )

        logs.append(f"Zendesk ticket created: {zendesk_result.get('id')}")
    except Exception as e:
        logs.append(f"Zendesk error (non-fatal): {e}")

    return {
        **state,
        "crm_logs": logs,
        "zendesk_ticket": zendesk_result,
        "final_status": "escalated" if state.get("should_escalate") else "resolved",
        "pipeline_log": state.get("pipeline_log", []) + [
            {"agent": "crm_logger", "output": {"logs": logs, "zendesk": zendesk_result}}
        ],
    }
