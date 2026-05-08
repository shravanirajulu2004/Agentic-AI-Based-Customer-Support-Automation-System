"""
agents/resolution.py
Agent 3 – Drafts an auto-reply using KB context.
Sets resolution_status: 'resolved' or 'needs_escalation'.
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from groq import Groq
import config

_client = Groq(api_key=config.GROQ_API_KEY)

SYSTEM_PROMPT = """You are a friendly, professional customer support agent.
Your job is to draft a helpful reply to a customer ticket using the knowledge base context provided.

Return ONLY valid JSON:
{
  "reply": "<full reply text to send to customer>",
  "resolution_status": "<resolved|needs_escalation>",
  "confidence": <float 0.0-1.0>,
  "reason": "<why you chose this status>"
}

Guidelines:
- If KB context addresses the issue well, draft a complete, warm reply and set resolved.
- If KB context is insufficient or the issue is complex, set needs_escalation.
- Always greet the customer by name if available.
- Keep reply professional, empathetic, and concise (under 200 words).
- Return ONLY the JSON, no markdown."""


def run(state: dict) -> dict:
    customer_name = state.get("customer_name", "Customer")
    ticket_summary = state.get("ticket_summary", state.get("raw_text", ""))
    kb_context = state.get("kb_context", "No relevant KB articles found.")
    category = state.get("category", "general")
    priority = state.get("priority", "normal")
    history_summary = state.get("customer_history_summary", "")

    user_prompt = f"""Customer Name: {customer_name or 'Customer'}
Ticket Category: {category}
Priority: {priority}
Issue Summary: {ticket_summary}

Customer History: {history_summary or 'First interaction.'}

Knowledge Base Context:
{kb_context or 'No relevant articles found.'}

Draft an appropriate reply."""

    response = _client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=800,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {
            "reply": raw,
            "resolution_status": "needs_escalation",
            "confidence": 0.0,
            "reason": "Failed to parse structured response",
        }

    # Override: if confidence below threshold and no KB match → escalate
    if parsed.get("confidence", 0) < config.AUTO_RESOLVE_CONFIDENCE and not state.get("kb_has_match"):
        parsed["resolution_status"] = "needs_escalation"
        parsed["reason"] = "Low confidence + no KB match"

    return {
        **state,
        "draft_reply": parsed.get("reply", ""),
        "resolution_status": parsed.get("resolution_status", "needs_escalation"),
        "resolution_confidence": parsed.get("confidence", 0.0),
        "resolution_reason": parsed.get("reason", ""),
        "pipeline_log": state.get("pipeline_log", []) + [
            {"agent": "resolution", "output": parsed}
        ],
    }
