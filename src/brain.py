import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = "llama-3.3-70b-versatile"


def ask(question: str) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your "
            "free key from https://console.groq.com/keys"
        )
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful, concise voice assistant. Keep answers short and natural to hear aloud.",
            },
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content
