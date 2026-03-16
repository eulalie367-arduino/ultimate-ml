from __future__ import annotations

from typing import Any

from google import genai

from .base import LLMProvider, LLMResponse, Message


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str = "gemini-2.5-pro", api_key: str | None = None):
        self.model = model
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        contents = [{"role": m.role, "parts": [{"text": m.content}]} for m in messages]
        resp = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config={
                "temperature": kwargs.get("temperature", 0.7),
                "max_output_tokens": kwargs.get("max_tokens", 4096),
            },
        )
        return LLMResponse(
            text=resp.text,
            model=self.model,
            usage={
                "input_tokens": getattr(resp.usage_metadata, "prompt_token_count", 0),
                "output_tokens": getattr(resp.usage_metadata, "candidates_token_count", 0),
            },
            raw=resp,
        )

    def stream(self, messages: list[Message], **kwargs: Any):
        contents = [{"role": m.role, "parts": [{"text": m.content}]} for m in messages]
        for chunk in self.client.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config={
                "temperature": kwargs.get("temperature", 0.7),
                "max_output_tokens": kwargs.get("max_tokens", 4096),
            },
        ):
            if chunk.text:
                yield chunk.text
