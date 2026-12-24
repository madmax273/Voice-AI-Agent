from unittest.mock import patch, MagicMock
import pytest
from src import brain, tools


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


def test_ask_injects_context_into_system_message(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _fake_groq_response("ok")
    context = ["Refunds are allowed within 30 days.", "Shipping is free over $50."]
    with patch("src.brain.Groq", return_value=fake_client):
        brain.ask("What is the refund window?", context=context)

    system_msg = fake_client.chat.completions.create.call_args.kwargs["messages"][0]
    assert system_msg["role"] == "system"
    # Both context snippets are present in the system prompt.
    assert "Refunds are allowed within 30 days." in system_msg["content"]
    assert "Shipping is free over $50." in system_msg["content"]


def test_ask_with_toolset_runs_tool_then_answers(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    # First LLM reply asks to call a tool; second gives the final answer.
    tool_call = MagicMock()
    tool_call.id = "call_1"
    tool_call.function.name = "search_documents"
    tool_call.function.arguments = '{"query": "refund"}'
    first = MagicMock()
    first.choices = [MagicMock(message=MagicMock(tool_calls=[tool_call], content=None))]
    second = MagicMock()
    second.choices = [MagicMock(message=MagicMock(tool_calls=None, content="Refunds are 30 days."))]
    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = [first, second]

    seen = {}

    def fake_search(query):
        seen["query"] = query
        return "Refunds within 30 days."

    toolset = tools.Toolset(
        schemas=[{"type": "function", "function": {"name": "search_documents"}}],
        dispatch={"search_documents": fake_search},
    )

    with patch("src.brain.Groq", return_value=fake_client):
        result = brain.ask("what is the refund window?", toolset=toolset)

    assert result == "Refunds are 30 days."
    assert seen["query"] == "refund"  # the tool ran with the model's argument
    # The tool's result was fed back to the model on the second call.
    second_messages = fake_client.chat.completions.create.call_args_list[1].kwargs["messages"]
    assert any(
        isinstance(m, dict) and m.get("role") == "tool"
        and "Refunds within 30 days." in m.get("content", "")
        for m in second_messages
    )


def _malformed():
    return Exception("Error code: 400 - tool_use_failed: attempted to call tool 'hang_up<|channel|>'")


def test_malformed_tool_call_is_retried_once_then_succeeds():
    client = MagicMock()
    final = MagicMock()
    final.choices = [MagicMock(message=MagicMock(tool_calls=None, content="It is noon."))]
    client.chat.completions.create.side_effect = [_malformed(), final]
    toolset = tools.Toolset(schemas=[], dispatch={})

    answer = brain._run_tool_loop(client, [{"role": "user", "content": "time?"}], toolset)

    assert answer == "It is noon."
    assert client.chat.completions.create.call_count == 2


def test_malformed_tool_call_twice_gives_spoken_fallback_not_a_crash():
    client = MagicMock()
    client.chat.completions.create.side_effect = [_malformed(), _malformed()]
    toolset = tools.Toolset(schemas=[], dispatch={})

    answer = brain._run_tool_loop(client, [{"role": "user", "content": "hi"}], toolset)

    assert answer == brain.FALLBACK_REPLY


def test_other_errors_still_raise():
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("network down")
    toolset = tools.Toolset(schemas=[], dispatch={})

    with pytest.raises(RuntimeError, match="network down"):
        brain._run_tool_loop(client, [{"role": "user", "content": "hi"}], toolset)
