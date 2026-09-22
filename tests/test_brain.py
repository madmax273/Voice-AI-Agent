from unittest.mock import patch, MagicMock
import pytest
from src import brain


def _fake_groq_response(text):
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content=text))]
    return resp


def test_ask_returns_model_reply(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _fake_groq_response("Hello there!")
    with patch("src.brain.Groq", return_value=fake_client):
        result = brain.ask("Hi")
    assert result == "Hello there!"


def test_ask_without_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        brain.ask("Hi")


def test_ask_includes_history_in_request(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _fake_groq_response("ok")
    history = [
        {"role": "user", "content": "My name is Punit"},
        {"role": "assistant", "content": "Nice to meet you, Punit!"},
    ]
    with patch("src.brain.Groq", return_value=fake_client):
        brain.ask("What is my name?", history)

    sent = fake_client.chat.completions.create.call_args.kwargs["messages"]
    # system prompt first, then the history, then the new question last.
    assert sent[0]["role"] == "system"
    assert sent[1:3] == history
    assert sent[-1] == {"role": "user", "content": "What is my name?"}
