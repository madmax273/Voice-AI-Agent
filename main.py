import logging
import os
import sys

from dotenv import load_dotenv

from src import brain, knowledge, listen, speak, tools
from src.log_setup import setup_logging

load_dotenv()

# Windows terminals often default to a legacy encoding (cp1252) that can't
# print characters the model may return. Force UTF-8 so printing never crashes.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

log = logging.getLogger("main")
GREETING = "Hi, I am Sentry, an AI assistant. How can I help you today?"
EXIT_WORDS = {"quit", "exit", "goodbye"}  # backstop; the model normally uses hang_up


def _speak(text: str, listener=None, interruptible: bool = True) -> bool:
    """Speak `text`. Returns False if the user talked over it and cut it short."""
    if listener is None:
        return speak.say(text)
    interrupt = listener.interrupted if interruptible and listener.barge_in else None
    listener.interrupted.clear()
    listener.agent_speaking.set()  # tells the mic to listen for barge-in
    try:
        return speak.say(text, interrupt)
    finally:
        listener.agent_speaking.clear()


def handle_turn(question: str, history: list, toolset=None, listener=None) -> bool:
    """One exchange. Returns True if the call should end (the model used hang_up)."""
    reply = brain.ask(question, history, toolset=toolset)
    log.info("Assistant: %s", reply)
    hung_up = bool(getattr(toolset, "state", {}).get("hung_up"))
    # Goodbyes can't be interrupted, so the call ends cleanly.
    if not _speak(reply, listener, interruptible=not hung_up):
        log.info("(reply was interrupted by the user)")
    # Remember this exchange so the next turn has context.
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": reply})
    return hung_up


def _print_mics() -> None:
    print("Microphones (set MIC_DEVICE in .env to a number or part of a name):")
    for index, name in listen.list_mics():
        print(f"  {index:>3}  {name}")


def main() -> None:
    if "--list-mics" in sys.argv:
        _print_mics()
        return
    device = listen.find_mic(os.getenv("MIC_DEVICE"))
    if "--check-mic" in sys.argv:  # diagnostic: shows how loud your voice is to the mic
        listen.check_mic(device=device)
        return

    setup_logging()  # the session's log path is written into the log itself
    log.info("Voice AI Agent started (Phase 5)")
    log.info("Loading knowledge base...")
    kb = knowledge.build()  # load + embed everything in the knowledge/ folder
    log.info("Knowledge base ready: %d chunks indexed", len(kb))
    toolset = tools.build(kb)  # the model can search docs, get time, search web, hang up

    barge_in = os.getenv("BARGE_IN", "on").lower() != "off"
    log.info("Settings: barge_in=%s, mic=%s", barge_in, os.getenv("MIC_DEVICE") or "default")
    listener = listen.Listener(barge_in=barge_in, device=device)
    history: list = []  # the conversation memory, one list for the whole call
    end_reason = "unknown"

    try:
        listener.start()
    except RuntimeError as e:  # e.g. earbuds disconnected: say why, don't crash
        log.error("%s", e)
        log.info("=== Session ended: microphone unavailable ===")
        return
    try:
        log.info("Assistant: %s", GREETING)
        _speak(GREETING, listener)
        history.append({"role": "assistant", "content": GREETING})
        log.info("Listening...")

        while True:
            audio = listener.next_utterance(timeout=0.5)  # short timeout keeps Ctrl+C responsive
            if audio is None:
                continue
            try:
                question = listen.transcribe(audio)
                if not question:
                    log.info("(nothing recognised in that utterance)")
                    continue
                log.info("You said: %s", question)
                # Whisper may add punctuation, so strip it before checking for exit words.
                if question.lower().strip(" .!?,") in EXIT_WORDS:
                    end_reason = "user said an exit word"
                    break
                if handle_turn(question, history, toolset, listener):
                    end_reason = "model hung up after goodbye"
                    break
            except Exception:  # keep the call alive on any error, but record the traceback
                log.exception("Error while handling a turn")
    except KeyboardInterrupt:
        end_reason = "Ctrl+C"
    except Exception:
        end_reason = "crashed (see traceback above)"
        log.exception("Fatal error")
        raise
    finally:
        listener.stop()
        log.info("=== Session ended: %s ===", end_reason)
    print("Goodbye!")


if __name__ == "__main__":
    main()
