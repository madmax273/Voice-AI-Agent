import json
import os
from dotenv import load_dotenv
from groq import Groq

MAX_TOOL_ROUNDS = 5  # safety cap so tool-calling can't loop forever

load_dotenv()

# Groq's free catalog changes over time. Swap this for any model from
# `client.models.list()` — e.g. "qwen/qwen3.8-27b" or "openai/gpt-oss-120b".
MODEL = "openai/gpt-oss-20b"


SYSTEM_PROMPT = (
    "You are a helpful, concise voice assistant. "
    "Keep answers short and natural to hear aloud."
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


def _run_tool_loop(client, messages, toolset) -> str:
    """Let the model call tools until it produces a final answer."""
    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=toolset.schemas, tool_choice="auto"
        )
        msg = response.choices[0].message
        if not getattr(msg, "tool_calls", None):
            return msg.content  # model answered directly — we're done

        messages.append(msg)  # record the assistant's request to call tool(s)
        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            fn = toolset.dispatch.get(name)
            result = fn(**args) if fn else f"Unknown tool: {name}"
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "name": name, "content": str(result)}
            )
    return "Sorry, I couldn't complete that request."


def ask(
    question: str,
    history: list | None = None,
    context: list | None = None,
    toolset=None,
) -> str:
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
        return _run_tool_loop(client, messages, toolset)

    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content
