import logging
import os
import sys
import time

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
IDLE_FAREWELL = "I can't hear anything, so I will hang up now. Thank you."
IDLE_TIMEOUT_SECONDS = float(os.getenv("IDLE_TIMEOUT_SECONDS", "60"))
EXIT_WORDS = {"quit", "exit", "goodbye"}  # backstop; the model normally uses hang_up


def is_idle(last_activity: float, now: float, timeout: float = IDLE_TIMEOUT_SECONDS) -> bool:
    """True once nobody has spoken (or the agent has replied) for `timeout` seconds."""
    return now - last_activity >= timeout


def _speak(text: str, listener=None, interruptible: bool = True, speaker=None) -> bool:
    """Speak `text`. Returns False if the user talked over it and cut it short."""
    if listener is None:
        return speak.say(text, device=speaker)
    interrupt = listener.interrupted if interruptible and listener.barge_in else None
    listener.interrupted.clear()
    listener.agent_speaking.set()  # tells the mic to listen for barge-in
    try:
        return speak.say(text, interrupt, device=speaker, echo=listener.canceller)
    finally:
        listener.agent_speaking.clear()
        listener.end_of_reply()  # starts the echo-guard cooldown


class _TurnInterrupt:
    """Tells playback when the user has talked over the agent.

    A goodbye can't be interrupted, so once hang_up has been called this says no.
    """

    def __init__(self, listener, toolset):
        self.listener = listener
        self.toolset = toolset

    def is_set(self) -> bool:
        if getattr(self.toolset, "state", {}).get("hung_up"):
            return False
        return self.listener.interrupted.is_set()


def handle_turn(question: str, history: list, toolset=None, listener=None, speaker=None) -> bool:
    """One exchange. Speaks the reply while the model is still writing it.
    Returns True if the call should end (the model used hang_up)."""
    interrupt = None
    if listener is not None:
        listener.interrupted.clear()
        listener.agent_speaking.set()  # tells the mic to listen for barge-in
        if listener.barge_in:
            interrupt = _TurnInterrupt(listener, toolset)
    speech = speak.ReplySpeaker(device=speaker, interrupt=interrupt,
                                echo=listener.canceller if listener is not None else None)
    try:
        reply = brain.ask(question, history, toolset=toolset, on_text=speech.feed)
    except Exception:
        speech.abort()
        raise
    finally:
        spoken_fully = speech.finish() if not speech.cut else True
        if listener is not None:
            listener.agent_speaking.clear()
            listener.end_of_reply()  # starts the echo-guard cooldown
    log.info("Assistant: %s", reply)
    if not spoken_fully:
        log.info("(reply was interrupted by the user)")
    hung_up = bool(getattr(toolset, "state", {}).get("hung_up"))
    # Remember this exchange so the next turn has context.
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": reply})
    return hung_up


def _print_devices() -> None:
    print("Microphones (set MIC_DEVICE in .env to a number or part of a name):")
    for index, name in listen.list_mics():
        print(f"  {index:>3}  {name}")
    print("\nSpeakers (set SPEAKER_DEVICE in .env to a number or part of a name):")
    for index, name in speak.list_speakers():
        print(f"  {index:>3}  {name}")


def main() -> None:
    if "--list-mics" in sys.argv:
        _print_devices()
        return
    device = listen.find_mic(os.getenv("MIC_DEVICE"))
    speaker = speak.find_speaker(os.getenv("SPEAKER_DEVICE"))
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
    echo_cancel = os.getenv("ECHO_CANCEL", "on").lower() != "off"
    vad = os.getenv("VAD", "silero").lower()  # "silero" (neural) or "rms" (loudness)
    log.info("Settings: barge_in=%s, echo_cancel=%s, vad=%s, mic=%s, speaker=%s", barge_in,
             echo_cancel, vad, os.getenv("MIC_DEVICE") or "default",
             os.getenv("SPEAKER_DEVICE") or "default")
    listener = listen.Listener(barge_in=barge_in, device=device, echo_cancel=echo_cancel,
                               vad=vad)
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
        _speak(GREETING, listener, speaker=speaker)
        history.append({"role": "assistant", "content": GREETING})
        log.info("Listening... (hangs up after %.0f s of silence)", IDLE_TIMEOUT_SECONDS)
        last_activity = time.monotonic()

        while True:
            audio = listener.next_utterance(timeout=0.5)  # short timeout keeps Ctrl+C responsive
            if audio is None:
                if is_idle(last_activity, time.monotonic()):
                    log.info("No speech for %.0f s: hanging up", IDLE_TIMEOUT_SECONDS)
                    _speak(IDLE_FAREWELL, listener, interruptible=False, speaker=speaker)
                    end_reason = f"no speech for {IDLE_TIMEOUT_SECONDS:.0f} s"
                    break
                continue
            last_activity = time.monotonic()
            try:
                question = listen.transcribe(audio)
                if listen.is_noise_transcript(question):
                    log.info("Ignored noise, not a request: %r", question)
                    continue
                log.info("You said: %s", question)
                # Whisper may add punctuation, so strip it before checking for exit words.
                if question.lower().strip(" .!?,") in EXIT_WORDS:
                    end_reason = "user said an exit word"
                    break
                if handle_turn(question, history, toolset, listener, speaker=speaker):
                    end_reason = "model hung up after goodbye"
                    break
                last_activity = time.monotonic()  # the idle timer restarts after each reply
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
