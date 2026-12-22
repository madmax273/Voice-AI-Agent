import threading
from unittest.mock import patch, MagicMock
import main
from src import tools


def test_one_turn_calls_ask_then_say():
    history = []
    toolset = object()  # a stand-in; handle_turn just forwards it
    with patch("main.brain.ask", return_value="A reply") as ask, \
         patch("main.speak.say", return_value=True) as say:
        hung_up = main.handle_turn("A question", history, toolset)
    ask.assert_called_once_with("A question", history, toolset=toolset)
    say.assert_called_once_with("A reply", device=None)
    assert hung_up is False


def test_turn_appends_question_and_reply_to_history():
    history = []
    with patch("main.brain.ask", return_value="A reply"), \
         patch("main.speak.say", return_value=True):
        main.handle_turn("A question", history)
    assert history == [
        {"role": "user", "content": "A question"},
        {"role": "assistant", "content": "A reply"},
    ]


def test_turn_with_listener_marks_agent_speaking_and_passes_interrupt():
    listener = MagicMock()
    listener.barge_in = True
    listener.agent_speaking = threading.Event()
    listener.interrupted = threading.Event()
    seen = {}

    def fake_say(text, interrupt=None, device=None, echo=None):
        seen["speaking"] = listener.agent_speaking.is_set()
        seen["interrupt"] = interrupt
        return True

    with patch("main.brain.ask", return_value="A reply"), \
         patch("main.speak.say", side_effect=fake_say):
        main.handle_turn("Q", [], None, listener)

    assert seen["speaking"] is True  # mic knows the agent is talking
    assert seen["interrupt"] is listener.interrupted  # user can cut it off
    assert listener.agent_speaking.is_set() is False  # cleared afterwards


def test_hang_up_ends_call_and_goodbye_is_not_interruptible():
    toolset = tools.build(MagicMock())
    listener = MagicMock()
    listener.barge_in = True
    listener.agent_speaking = threading.Event()
    listener.interrupted = threading.Event()
    seen = {}

    def fake_ask(question, history, toolset=None):
        toolset.state["hung_up"] = True  # what the hang_up tool does
        return "Goodbye, have a great day!"

    def fake_say(text, interrupt=None, device=None, echo=None):
        seen["interrupt"] = interrupt
        return True

    with patch("main.brain.ask", side_effect=fake_ask), \
         patch("main.speak.say", side_effect=fake_say):
        hung_up = main.handle_turn("bye", [], toolset, listener)

    assert hung_up is True
    assert seen["interrupt"] is None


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
