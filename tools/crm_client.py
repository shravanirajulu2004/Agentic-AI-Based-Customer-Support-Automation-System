"""
tools/crm_client.py
Zendesk API client with a local mock fallback.
If ZENDESK_API_TOKEN is not set, all operations print what they would do.
"""

import os
import json
import requests
from datetime import datetime
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class ZendeskClient:
    def __init__(self):
        self.token = config.ZENDESK_API_TOKEN
        self.subdomain = config.ZENDESK_SUBDOMAIN
        self.email = config.ZENDESK_EMAIL
        self.mock = not all([self.token, self.subdomain, self.email])

    def _url(self, path: str) -> str:
        return f"https://{self.subdomain}/api/v2/{path}"

    def _headers(self) -> dict:
        import base64
        creds = base64.b64encode(f"{self.email}/token:{self.token}".encode()).decode()
        return {"Authorization": f"Basic {creds}", "Content-Type": "application/json"}

    # ── Create ticket ─────────────────────────────────────────────────────────

    def create_ticket(
        self,
        subject: str,
        body: str,
        requester_email: str,
        priority: str = "normal",
        tags: list[str] | None = None,
    ) -> dict:
        payload = {
            "ticket": {
                "subject": subject,
                "comment": {"body": body},
                "requester": {"email": requester_email},
                "priority": priority,
                "tags": tags or [],
            }
        }
        if self.mock:
            print(f"\n[Zendesk MOCK] Would create ticket:\n{json.dumps(payload, indent=2)}")
            return {"id": f"MOCK-{int(datetime.utcnow().timestamp())}", "mock": True}

        resp = requests.post(self._url("tickets.json"), headers=self._headers(),
                             json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json().get("ticket", {})

    # ── Update ticket ─────────────────────────────────────────────────────────

    def update_ticket(self, ticket_id: str, status: str, comment: str = "") -> dict:
        payload = {"ticket": {"status": status}}
        if comment:
            payload["ticket"]["comment"] = {"body": comment, "public": False}

        if self.mock:
            print(f"\n[Zendesk MOCK] Would update ticket {ticket_id}: status={status}")
            return {"mock": True}

        resp = requests.put(self._url(f"tickets/{ticket_id}.json"),
                            headers=self._headers(), json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json().get("ticket", {})

    # ── Add note ──────────────────────────────────────────────────────────────

    def add_internal_note(self, ticket_id: str, note: str) -> dict:
        payload = {"ticket": {"comment": {"body": note, "public": False}}}
        if self.mock:
            print(f"\n[Zendesk MOCK] Would add internal note to {ticket_id}:\n{note[:200]}")
            return {"mock": True}

        resp = requests.put(self._url(f"tickets/{ticket_id}.json"),
                            headers=self._headers(), json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json().get("ticket", {})
