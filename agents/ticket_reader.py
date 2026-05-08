"""
agents/ticket_reader.py
Agent 1 – Parses raw ticket text and classifies it.
Outputs: category, priority, summary, key_phrases, customer_name, customer_email
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from groq import Groq
import config

_client = Groq(api_key=config.GROQ_API_KEY)

SYSTEM_PROMPT = """You are a customer support ticket classifier. 
Analyse the ticket and return ONLY valid JSON with these fields:
{
  "category": "<billing|technical|general|account|refund|legal>",
  "priority": "<low|normal|high|critical>",
  "summary": "<one sentence summary>",
  "key_phrases": ["phrase1", "phrase2"],
  "customer_name": "<extracted name or empty string>",
  "customer_email": "<extracted email or empty string>",
  "issue_type": "<brief label e.g. 'password reset', 'refund request'>"
}
Priority rules: critical = system down / legal threat / data loss. high = frustrated customer / billing error. normal = general questions. low = informational.
Return ONLY the JSON object, no markdown, no explanation."""


def run(state: dict) -> dict:
    ticket_text = state.get("raw_text", "")
    customer_email = state.get("customer_email", "")
    customer_name = state.get("customer_name", "")

    prompt = f"Ticket:\n{ticket_text}"

    response = _client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=512,
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {
            "category": "general",
            "priority": "normal",
            "summary": ticket_text[:120],
            "key_phrases": [],
            "customer_name": customer_name,
            "customer_email": customer_email,
            "issue_type": "unknown",
        }

    # Overlay extracted values with any provided values
    if customer_email:
        parsed["customer_email"] = customer_email
    if customer_name:
        parsed["customer_name"] = customer_name

    return {
        **state,
        "category": parsed.get("category", "general"),
        "priority": parsed.get("priority", "normal"),
        "ticket_summary": parsed.get("summary", ""),
        "key_phrases": parsed.get("key_phrases", []),
        "customer_name": parsed.get("customer_name", customer_name),
        "customer_email": parsed.get("customer_email", customer_email),
        "issue_type": parsed.get("issue_type", ""),
        "ticket_reader_output": parsed,
        "pipeline_log": state.get("pipeline_log", []) + [
            {"agent": "ticket_reader", "output": parsed}
        ],
    }
