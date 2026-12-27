from types import SimpleNamespace
from unittest.mock import patch, MagicMock
import pytest
from src import brain, tools


def _text_chunk(text):
    """One streamed piece of a text reply, shaped like the Groq/OpenAI stream."""
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))])


def _fake_groq_response(text):
    """A whole streamed reply that says `text`."""
    return [_text_chunk(text)]


def _tool_call_stream(name, arguments, call_id="call_1"):
    """A streamed reply that asks to run one tool, split into two pieces like the real API."""
    first = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[
        SimpleNamespace(index=0, id=call_id, function=SimpleNamespace(name=name, arguments=arguments[:5]))
    ]))])
    second = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[
        SimpleNamespace(index=0, id=None, function=SimpleNamespace(name=None, arguments=arguments[5:]))
    ]))])
    return [first, second]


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

    # First reply asks to call a tool; second gives the final answer.
    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = [
        _tool_call_stream("search_documents", '{"query": "refund"}'),
        _fake_groq_response("Refunds are 30 days."),
    ]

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
    assert seen["query"] == "refund"  # the tool ran with the model's argument, joined from pieces
    # The tool's result was fed back to the model on the second call.
    second_messages = fake_client.chat.completions.create.call_args_list[1].kwargs["messages"]
    assert any(
        isinstance(m, dict) and m.get("role") == "tool"
        and "Refunds within 30 days." in m.get("content", "")
        for m in second_messages
    )


def test_reply_is_passed_to_on_text_piece_by_piece(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = [_text_chunk("Hello "), _text_chunk("there.")]
    pieces = []
    with patch("src.brain.Groq", return_value=fake_client):
        result = brain.ask("Hi", on_text=lambda piece: pieces.append(piece))
    assert pieces == ["Hello ", "there."]
    assert result == "Hello there."


def test_on_text_returning_false_stops_the_reply_early(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = [_text_chunk("One. "), _text_chunk("Two. "), _text_chunk("Three.")]
    pieces = []

    def stop_after_first(piece):
        pieces.append(piece)
        return False  # the user talked over us

    with patch("src.brain.Groq", return_value=fake_client):
        result = brain.ask("Hi", on_text=stop_after_first)
    assert pieces == ["One. "]
    assert result == "One. "


def _malformed():
    return Exception("Error code: 400 - tool_use_failed: attempted to call tool 'hang_up<|channel|>'")


def test_malformed_tool_call_is_retried_once_then_succeeds():
    client = MagicMock()
    client.chat.completions.create.side_effect = [_malformed(), _fake_groq_response("It is noon.")]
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
