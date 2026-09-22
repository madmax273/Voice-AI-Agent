from src import brain, speak


def handle_turn(question: str) -> str:
    reply = brain.ask(question)
    print(f"Assistant: {reply}")
    speak.say(reply)
    return reply


def main() -> None:
    print("Voice AI Agent — Phase 1 (type 'quit' to exit)")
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
            handle_turn(question)
        except Exception as e:  # keep the loop alive on any error
            print(f"[error] {e}")


if __name__ == "__main__":
    main()
