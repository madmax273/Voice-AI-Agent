import os
from dotenv import load_dotenv
from groq import Groq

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


def ask(question: str, history: list | None = None, context: list | None = None) -> str:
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
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content
