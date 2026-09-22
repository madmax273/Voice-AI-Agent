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


def ask(question: str, history: list | None = None) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your "
            "free key from https://console.groq.com/keys"
        )
    # Build the message list: system prompt, then the prior conversation
    # (the "memory"), then the new question last.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history or [])
    messages.append({"role": "user", "content": question})

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content
