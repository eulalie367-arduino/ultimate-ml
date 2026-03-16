from __future__ import annotations

from typing import Any

from .base import LLMProvider
from .claude import ClaudeProvider
from .gemini import GeminiProvider
from .github import GitHubProvider

_LLM_PROVIDERS: dict[str, type[LLMProvider]] = {
    "claude": ClaudeProvider,
    "gemini": GeminiProvider,
}


def get_llm(provider: str = "claude", **kwargs: Any) -> LLMProvider:
    cls = _LLM_PROVIDERS.get(provider)
    if cls is None:
        raise ValueError(f"Unknown provider: {provider}. Available: {list(_LLM_PROVIDERS)}")
    return cls(**kwargs)


def get_github() -> GitHubProvider:
    return GitHubProvider()


def list_providers() -> list[str]:
    return list(_LLM_PROVIDERS)
