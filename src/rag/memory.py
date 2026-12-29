"""Conversation memory: bounded turn history for follow-up questions."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConversationMemory:
    max_turns: int = 4
    messages: list[dict] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        if content:
            self.messages.append({"role": role, "content": content})
            keep = max(0, self.max_turns) * 2
            if keep and len(self.messages) > keep:
                self.messages = self.messages[-keep:]

    def clear(self) -> None:
        self.messages = []

    def format(self) -> str:
        lines = []
        for msg in self.messages:
            role = "User" if msg.get("role") == "user" else "Assistant"
            lines.append(f"{role}: {msg.get('content', '')}")
        return "\n".join(lines)
