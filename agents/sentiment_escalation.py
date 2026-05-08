"""
agents/sentiment_escalation.py
Agent 4 – Scores frustration 1-10 and applies 5 escalation rules.
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from groq import Groq
import config

_client = Groq(api_key=config.GROQ_API_KEY)

SYSTEM_PROMPT = """You are a sentiment analyst for a customer support system.
Analyse the customer's message and return ONLY valid JSON:
{
  "frustration_score": <integer 1-10>,
  "sentiment": "<angry|frustrated|neutral|satisfied|happy>",
  "emotion_indicators": ["phrase1", "phrase2"],
  "reasoning": "<brief explanation>"
}
Scale: 1=very calm, 5=mildly frustrated, 7=angry, 9-10=furious/threatening.
Look for: caps lock, exclamation marks, profanity, threats, repeated complaints.
Return ONLY the JSON object."""


def _check_keywords(text: str) -> list[str]:
    text_lower = text.lower()
    return [kw for kw in config.ESCALATION_KEYWORDS if kw in text_lower]


def run(state: dict) -> dict:
    raw_text = state.get("raw_text", "")
    category = state.get("category", "")
    priority = state.get("priority", "normal")
    resolution_status = state.get("resolution_status", "")
    kb_has_match = state.get("kb_has_match", True)
    resolution_confidence = state.get("resolution_confidence", 1.0)
    customer_id = state.get("customer_id")
    context_store = state.get("_context_store")  # injected by orchestrator

    # ── Groq sentiment scoring ─────────────────────────────────────────────────
    response = _client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Customer message:\n{raw_text}"},
        ],
        temperature=0.1,
        max_tokens=300,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        sentiment_data = json.loads(raw)
    except json.JSONDecodeError:
        sentiment_data = {
            "frustration_score": 5,
            "sentiment": "neutral",
            "emotion_indicators": [],
            "reasoning": "Parse error",
        }

    frustration_score = int(sentiment_data.get("frustration_score", 5))

    # ── 5 escalation rules ────────────────────────────────────────────────────
    triggered_rules = []

    # Rule 1: High frustration score
    if frustration_score >= config.SENTIMENT_ESCALATION_THRESHOLD:
        triggered_rules.append(f"Rule 1: Frustration score {frustration_score}/10 ≥ {config.SENTIMENT_ESCALATION_THRESHOLD}")

    # Rule 2: Escalation keyword detected
    found_keywords = _check_keywords(raw_text)
    if found_keywords:
        triggered_rules.append(f"Rule 2: Escalation keywords: {', '.join(found_keywords)}")

    # Rule 3: Repeat frustrated customer
    if context_store and customer_id:
        avg_score, ticket_count = context_store.get_recent_frustration_avg(customer_id)
        if (ticket_count >= config.REPEAT_FRUSTRATION_MIN_TICKETS
                and avg_score > config.REPEAT_FRUSTRATION_AVG):
            triggered_rules.append(
                f"Rule 3: Repeat frustrated customer (avg {avg_score}/10 over {ticket_count} tickets)"
            )

    # Rule 4: Critical priority
    if priority == "critical":
        triggered_rules.append("Rule 4: Critical priority ticket")

    # Rule 5: Low confidence + no KB match
    if resolution_confidence < config.AUTO_RESOLVE_CONFIDENCE and not kb_has_match:
        triggered_rules.append(
            f"Rule 5: Low confidence ({resolution_confidence:.0%}) + no KB match"
        )

    should_escalate = len(triggered_rules) > 0 or resolution_status == "needs_escalation"

    return {
        **state,
        "frustration_score": frustration_score,
        "sentiment": sentiment_data.get("sentiment", "neutral"),
        "emotion_indicators": sentiment_data.get("emotion_indicators", []),
        "escalation_keywords": found_keywords,
        "should_escalate": should_escalate,
        "escalation_rules_triggered": triggered_rules,
        "pipeline_log": state.get("pipeline_log", []) + [
            {
                "agent": "sentiment_escalation",
                "output": {
                    "frustration_score": frustration_score,
                    "sentiment": sentiment_data.get("sentiment"),
                    "should_escalate": should_escalate,
                    "rules_triggered": triggered_rules,
                },
            }
        ],
    }
