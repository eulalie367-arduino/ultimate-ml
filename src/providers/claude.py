from __future__ import annotations

from typing import Any

import anthropic

from .base import LLMProvider, LLMResponse, Message


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None):
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        api_messages = [{"role": m.role, "content": m.content} for m in messages]
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=kwargs.get("max_tokens", 4096),
            messages=api_messages,
            temperature=kwargs.get("temperature", 0.7),
        )
        return LLMResponse(
            text=resp.content[0].text,
            model=resp.model,
            usage={
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
            },
            raw=resp,
        )

    def stream(self, messages: list[Message], **kwargs: Any):
        api_messages = [{"role": m.role, "content": m.content} for m in messages]
        with self.client.messages.stream(
            model=self.model,
            max_tokens=kwargs.get("max_tokens", 4096),
            messages=api_messages,
            temperature=kwargs.get("temperature", 0.7),
        ) as stream:
            for text in stream.text_stream:
                yield text
