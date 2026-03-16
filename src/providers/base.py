from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str
    content: str


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    raw: Any = None


class LLMProvider(abc.ABC):
    """Base class for all LLM providers."""

    name: str

    @abc.abstractmethod
    def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        ...

    @abc.abstractmethod
    def stream(self, messages: list[Message], **kwargs: Any):
        ...

    def ask(self, prompt: str, **kwargs: Any) -> LLMResponse:
        return self.complete([Message(role="user", content=prompt)], **kwargs)
