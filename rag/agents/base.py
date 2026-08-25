"""Shared base for the agent layer.

Each agent wraps the shared FoundryClient and specializes via its system prompt.
Kept deliberately small and framework-free so the orchestration stays easy to follow.
"""
from __future__ import annotations

import json
import re


class Agent:
    """Base agent: holds a FoundryClient and talks to the local model via a system prompt."""

    name: str = "agent"
    system_prompt: str = ""

    def __init__(self, foundry_client):
        self.fc = foundry_client

    def _chat(self, user_prompt: str, max_tokens: int | None = None) -> str:
        return self.fc.chat(self.system_prompt, user_prompt, max_tokens=max_tokens)


def extract_json_array(text: str) -> list:
    """Best-effort extraction of a JSON array from a model response.

    Falls back to parsing bullet/numbered lines when the model didn't return clean JSON
    (small models are not always strict about format).
    """
    if not text:
        return []
    start, end = text.find("["), text.rfind("]")
    if 0 <= start < end:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    items = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:[-*•]|\d+[.)])\s*(.+)$", line)
        if m:
            items.append(m.group(1).strip().strip('"').strip())
    return items


def extract_json_object(text: str) -> dict:
    """Best-effort extraction of a JSON object from a model response."""
    if not text:
        return {}
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}
