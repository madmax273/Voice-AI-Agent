import threading
from unittest.mock import patch, MagicMock
import main
from src import tools


class FakeSpeech:
    """Stands in for speak.ReplySpeaker: records the text it was given."""

    created = []

    def __init__(self, device=None, interrupt=None, echo=None):
        self.device = device
        self.interrupt = interrupt
        self.echo = echo
        self.spoken = []
        self.cut = False
        FakeSpeech.created.append(self)

    def feed(self, text):
        self.spoken.append(text)
        return True

    def finish(self):
        return True

    def abort(self):
        self.cut = True


def _ask_that_says(reply):
    """A fake brain.ask that streams `reply` in two pieces, like the real model."""
    def fake_ask(question, history=None, toolset=None, on_text=None):
        if on_text is not None:
            half = len(reply) // 2
            on_text(reply[:half])
            on_text(reply[half:])
        return reply
    return fake_ask


def test_one_turn_streams_the_reply_to_speech():
    FakeSpeech.created.clear()
    toolset = object()  # a stand-in; handle_turn just forwards it
    with patch("main.brain.ask", side_effect=_ask_that_says("A reply")) as ask, \
         patch("main.speak.ReplySpeaker", FakeSpeech):
        hung_up = main.handle_turn("A question", [], toolset)
    assert ask.call_args.kwargs["toolset"] is toolset
    assert "".join(FakeSpeech.created[-1].spoken) == "A reply"
    assert hung_up is False


def test_turn_appends_question_and_reply_to_history():
    history = []
    with patch("main.brain.ask", side_effect=_ask_that_says("A reply")), \
         patch("main.speak.ReplySpeaker", FakeSpeech):
        main.handle_turn("A question", history)
    assert history == [
        {"role": "user", "content": "A question"},
        {"role": "assistant", "content": "A reply"},
    ]


def test_turn_with_listener_marks_agent_speaking_and_passes_interrupt():
    listener = MagicMock()
    listener.barge_in = True
    listener.canceller = None
    listener.agent_speaking = threading.Event()
    listener.interrupted = threading.Event()
    seen = {}

    def fake_ask(question, history=None, toolset=None, on_text=None):
        seen["speaking"] = listener.agent_speaking.is_set()  # mic knows the agent is talking
        on_text("A reply")
        return "A reply"

    with patch("main.brain.ask", side_effect=fake_ask), \
         patch("main.speak.ReplySpeaker", FakeSpeech):
        main.handle_turn("Q", [], None, listener)

    assert seen["speaking"] is True
    interrupt = FakeSpeech.created[-1].interrupt
    assert interrupt is not None
    assert interrupt.is_set() is False
    listener.interrupted.set()  # the user talks over the agent
    assert interrupt.is_set() is True
    assert listener.agent_speaking.is_set() is False  # cleared afterwards


def test_hang_up_ends_call_and_goodbye_is_not_interruptible():
    toolset = tools.build(MagicMock())
    listener = MagicMock()
    listener.barge_in = True
    listener.canceller = None
    listener.agent_speaking = threading.Event()
    listener.interrupted = threading.Event()

    def fake_ask(question, history=None, toolset=None, on_text=None):
        toolset.state["hung_up"] = True  # what the hang_up tool does
        on_text("Goodbye, have a great day!")
        return "Goodbye, have a great day!"

    with patch("main.brain.ask", side_effect=fake_ask), \
         patch("main.speak.ReplySpeaker", FakeSpeech):
        hung_up = main.handle_turn("bye", [], toolset, listener)

    assert hung_up is True
    listener.interrupted.set()
    assert FakeSpeech.created[-1].interrupt.is_set() is False  # a goodbye can't be cut off


def test_session_log_file_is_created(tmp_path):
    from src.log_setup import setup_logging
    path = setup_logging(str(tmp_path))
    import logging
    logging.getLogger("main").info("hello log")
    for h in logging.getLogger().handlers:
        h.flush()
    text = open(path, encoding="utf-8").read()
    assert "hello log" in text and "| INFO" in text


def test_dev_mode_hides_info_from_terminal(tmp_path, capsys):
    from src.log_setup import setup_logging
    import logging
    setup_logging(str(tmp_path), mode="dev")
    logging.getLogger("main").info("quiet info line")
    logging.getLogger("main").warning("loud warning line")
    out = capsys.readouterr()
    text = (tmp_path / "latest.log").read_text(encoding="utf-8")
    assert "quiet info line" not in out.out + out.err  # terminal stays quiet
    assert "loud warning line" in out.out + out.err
    assert "quiet info line" in text  # the file still records everything


def test_bad_log_mode_is_rejected(tmp_path):
    from src.log_setup import setup_logging
    import pytest
    with pytest.raises(ValueError, match="LOG_MODE"):
        setup_logging(str(tmp_path), mode="loud")


def test_speak_marks_end_of_reply_for_echo_guard():
    listener = MagicMock()
    listener.barge_in = True
    listener.agent_speaking = threading.Event()
    listener.interrupted = threading.Event()
    with patch("main.speak.say", return_value=True):
        main._speak("hello", listener)
    listener.end_of_reply.assert_called_once()
    assert listener.agent_speaking.is_set() is False


def test_speaker_device_is_passed_to_say():
    with patch("main.speak.say", return_value=True) as say:
        main._speak("hello", None, speaker=5)
    assert say.call_args.kwargs["device"] == 5


def test_is_idle_after_timeout_only():
    assert main.is_idle(last_activity=0.0, now=59.9, timeout=60) is False
    assert main.is_idle(last_activity=0.0, now=60.0, timeout=60) is True
