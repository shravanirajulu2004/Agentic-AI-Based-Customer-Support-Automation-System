"""
agents/human_handoff.py
Escalation path – generates a structured handoff brief for a human agent.
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from groq import Groq
import config

_client = Groq(api_key=config.GROQ_API_KEY)

SYSTEM_PROMPT = """You are creating a concise handoff brief for a human support agent.
You will receive full context about a customer ticket that has been escalated.
Return ONLY valid JSON with this structure:
{
  "handoff_subject": "<short subject line>",
  "priority_flag": "<P1-critical|P2-high|P3-normal>",
  "customer_snapshot": "<2-3 sentences about the customer and their history>",
  "issue_summary": "<clear description of the problem>",
  "escalation_reasons": ["reason1", "reason2"],
  "recommended_actions": ["action1", "action2", "action3"],
  "suggested_resolution": "<what the human agent should offer>",
  "do_not_do": ["thing to avoid"],
  "draft_reply_ready": "<the draft reply prepared by the resolution agent>"
}
Be specific and actionable. The human agent should be able to act immediately."""


def run(state: dict) -> dict:
    context = {
        "customer_name": state.get("customer_name", "Unknown"),
        "customer_email": state.get("customer_email", ""),
        "category": state.get("category", ""),
        "priority": state.get("priority", ""),
        "issue_summary": state.get("ticket_summary", ""),
        "raw_ticket": state.get("raw_text", "")[:500],
        "frustration_score": state.get("frustration_score", 0),
        "sentiment": state.get("sentiment", ""),
        "escalation_keywords": state.get("escalation_keywords", []),
        "rules_triggered": state.get("escalation_rules_triggered", []),
        "draft_reply": state.get("draft_reply", ""),
        "customer_history": state.get("customer_history_summary", "No history available."),
        "kb_best_score": state.get("kb_best_score", 0),
        "resolution_confidence": state.get("resolution_confidence", 0),
    }

    user_prompt = f"Generate a handoff brief based on this escalated ticket context:\n{json.dumps(context, indent=2)}"

    response = _client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1000,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        brief = json.loads(raw)
    except json.JSONDecodeError:
        brief = {
            "handoff_subject": f"Escalated: {state.get('category', 'Unknown')} ticket",
            "priority_flag": "P2-high",
            "customer_snapshot": f"Customer: {context['customer_name']}",
            "issue_summary": context["issue_summary"],
            "escalation_reasons": context["rules_triggered"],
            "recommended_actions": ["Review ticket history", "Contact customer within 1 hour"],
            "suggested_resolution": "Manual review required",
            "do_not_do": [],
            "draft_reply_ready": context["draft_reply"],
        }

    return {
        **state,
        "handoff_brief": brief,
        "pipeline_log": state.get("pipeline_log", []) + [
            {"agent": "human_handoff", "output": brief}
        ],
    }
