import json
import logging
import os
from dotenv import load_dotenv
from groq import Groq

MAX_TOOL_ROUNDS = 5  # safety cap so tool-calling can't loop forever

load_dotenv()
log = logging.getLogger("brain")

# Groq's free catalog changes over time. Swap this for any model from
# `client.models.list()` — e.g. "qwen/qwen3.8-27b" or "openai/gpt-oss-120b".
MODEL = "openai/gpt-oss-20b"


SYSTEM_PROMPT = (
    "You are Sentry, a helpful, concise AI voice assistant on a live phone-style call. "
    "Keep every answer to two or three short sentences, natural to hear aloud. "
    "You can only do what your tools allow: search the user's documents, get the time, "
    "search the web, and hang up the call. Do not claim other abilities such as setting reminders. "
    "When the user says goodbye or wants to end the call, use the hang_up tool."
)


def _system_content(context: list | None) -> str:
    if not context:
        return SYSTEM_PROMPT
    snippets = "\n---\n".join(context)
    return (
        SYSTEM_PROMPT
        + "\n\nUse the following context from the user's documents to answer. "
        + "If the answer is not in the context, say you don't know rather than "
        + "guessing.\n\nCONTEXT:\n"
        + snippets
    )


FALLBACK_REPLY = "Sorry, I had trouble with that. Could you say it again?"


def _read_stream(stream, on_text):
    """Collect a streamed reply. Text is passed to on_text as it arrives.

    Returns (text, tool_calls). Tool calls also arrive in pieces, so we join them
    back together by their index. If on_text returns False, we stop reading.
    """
    text_parts: list[str] = []
    calls: dict[int, dict] = {}
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content:
            text_parts.append(delta.content)
            if on_text is not None and on_text(delta.content) is False:
                break  # the caller has stopped listening, for example the user talked over us
        for piece in (delta.tool_calls or []):
            slot = calls.setdefault(piece.index, {"id": "", "name": "", "arguments": ""})
            if piece.id:
                slot["id"] = piece.id
            if piece.function is not None:
                if piece.function.name:
                    slot["name"] = piece.function.name
                if piece.function.arguments:
                    slot["arguments"] += piece.function.arguments
    return "".join(text_parts), [calls[i] for i in sorted(calls)]


def _ask_round(client, messages, toolset, on_text):
    """One model call, streamed. Retry once if the model writes a malformed tool call."""
    kwargs = {"model": MODEL, "messages": messages, "stream": True}
    if toolset is not None:
        kwargs.update(tools=toolset.schemas, tool_choice="auto")
    for attempt in range(2):
        try:
            return _read_stream(client.chat.completions.create(**kwargs), on_text)
        except Exception as err:
            if "tool_use_failed" not in str(err) or attempt == 1:
                raise
            log.warning("Model wrote a malformed tool call; retrying once")
    return "", []  # not reached


def _run_tool_loop(client, messages, toolset, on_text=None) -> str:
    """Let the model call tools until it produces a final answer."""
    for _ in range(MAX_TOOL_ROUNDS):
        try:
            text, calls = _ask_round(client, messages, toolset, on_text)
        except Exception as err:
            if "tool_use_failed" not in str(err):
                raise
            log.error("Model failed twice on a tool call: %s", err)
            return FALLBACK_REPLY
        if not calls:
            log.debug("Model answered directly (%d chars)", len(text))
            return text  # model answered directly, we're done

        # Record the assistant's request to call tools, in the format the API expects.
        messages.append({
            "role": "assistant",
            "content": text or None,
            "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls
            ],
        })
        for call in calls:
            name = call["name"]
            try:
                args = json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            log.info("Tool call: %s(%s)", name, args)
            fn = toolset.dispatch.get(name)
            try:
                result = fn(**args) if fn else f"Unknown tool: {name}"
            except Exception as e:  # report the failure to the model instead of crashing
                log.exception("Tool %s failed", name)
                result = f"Tool {name} failed: {e}"
            log.debug("Tool result from %s: %s", name, str(result)[:300])
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "name": name, "content": str(result)}
            )
    return "Sorry, I couldn't complete that request."


def ask(
    question: str,
    history: list | None = None,
    context: list | None = None,
    toolset=None,
    on_text=None,
) -> str:
    """Answer one question. If on_text is given, it receives the reply piece by piece
    (and should return False to stop early)."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your "
            "free key from https://console.groq.com/keys"
        )
    # Build the message list: system prompt (plus any retrieved doc context),
    # then the prior conversation (the "memory"), then the new question last.
    messages = [{"role": "system", "content": _system_content(context)}]
    messages.extend(history or [])
    messages.append({"role": "user", "content": question})

    client = Groq(api_key=api_key)
    if toolset is not None:
        return _run_tool_loop(client, messages, toolset, on_text)
    text, _ = _ask_round(client, messages, None, on_text)
    return text
