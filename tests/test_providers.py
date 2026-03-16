from src.providers.base import LLMResponse, Message
from src.providers.registry import list_providers


def test_list_providers():
    providers = list_providers()
    assert "claude" in providers
    assert "gemini" in providers


def test_message_creation():
    msg = Message(role="user", content="hello")
    assert msg.role == "user"
    assert msg.content == "hello"


def test_llm_response():
    resp = LLMResponse(text="hi", model="test", usage={"input_tokens": 5, "output_tokens": 3})
    assert resp.text == "hi"
    assert resp.usage["input_tokens"] == 5
