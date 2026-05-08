"""
config.py – Central configuration for the Support Agent system.
All environment variables and tunable thresholds live here.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Groq ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama3-70b-8192")

# ── Escalation thresholds ─────────────────────────────────────────────────────
SENTIMENT_ESCALATION_THRESHOLD: int = int(os.getenv("SENTIMENT_ESCALATION_THRESHOLD", "7"))
AUTO_RESOLVE_CONFIDENCE: float = float(os.getenv("AUTO_RESOLVE_CONFIDENCE", "0.35"))
REPEAT_FRUSTRATION_AVG: float = float(os.getenv("REPEAT_FRUSTRATION_AVG", "6.5"))
REPEAT_FRUSTRATION_MIN_TICKETS: int = int(os.getenv("REPEAT_FRUSTRATION_MIN_TICKETS", "3"))

ESCALATION_KEYWORDS: list[str] = [
    "lawyer", "sue", "lawsuit", "legal", "attorney",
    "cancel", "refund", "fraud", "chargeback", "scam",
    "unacceptable", "ridiculous", "furious", "terrible",
    "executive", "ceo", "bbb", "dispute",
]

# ── SQLite (memory / CRM) ─────────────────────────────────────────────────────
SQLITE_DB_PATH: str = os.getenv("SQLITE_DB_PATH", "support_agent.db")

# ── Zendesk (optional) ────────────────────────────────────────────────────────
ZENDESK_API_TOKEN: str = os.getenv("ZENDESK_API_TOKEN", "")
ZENDESK_SUBDOMAIN: str = os.getenv("ZENDESK_SUBDOMAIN", "")
ZENDESK_EMAIL: str = os.getenv("ZENDESK_EMAIL", "")

# ── Knowledge base ────────────────────────────────────────────────────────────
KB_DIR: str = os.path.join(os.path.dirname(__file__), "data", "knowledge_base")
KB_CHUNK_WORDS: int = 400
KB_CHUNK_OVERLAP: int = 50
KB_TOP_K: int = 3
