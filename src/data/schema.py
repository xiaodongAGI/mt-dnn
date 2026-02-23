"""Data schema helpers for SFT datasets."""

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class Message:
    role: str
    content: str


def normalize_messages(raw_messages: Any) -> List[Dict[str, str]]:
    if not isinstance(raw_messages, list):
        raise ValueError("messages must be a list of role/content objects")

    messages = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("each message must be a dict")
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        messages.append({"role": role, "content": content})

    return messages
