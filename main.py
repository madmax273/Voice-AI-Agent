import sys

from src import brain, speak

# Windows terminals often default to a legacy encoding (cp1252) that can't
# print characters the model may return. Force UTF-8 so printing never crashes.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass


def handle_turn(question: str, history: list) -> str:
    reply = brain.ask(question, history)
    print(f"Assistant: {reply}")
    speak.say(reply)
    # Remember this exchange so the next turn has context.
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": reply})
    return reply


def main() -> None:
    print("Voice AI Agent — Phase 1 (type 'quit' to exit)")
    history: list = []  # the conversation memory, one list for the whole session
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if question.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if not question:
            continue
        try:
            handle_turn(question, history)
        except Exception as e:  # keep the loop alive on any error
            print(f"[error] {e}")


if __name__ == "__main__":
    main()
