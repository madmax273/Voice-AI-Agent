from unittest.mock import patch
import main


def test_one_turn_calls_ask_then_say():
    history = []
    toolset = object()  # a stand-in; handle_turn just forwards it
    with patch("main.brain.ask", return_value="A reply") as ask, \
         patch("main.speak.say") as say:
        main.handle_turn("A question", history, toolset)
    ask.assert_called_once_with("A question", history, toolset=toolset)
    say.assert_called_once_with("A reply")


def test_turn_appends_question_and_reply_to_history():
    history = []
    with patch("main.brain.ask", return_value="A reply"), \
         patch("main.speak.say"):
        main.handle_turn("A question", history)
    assert history == [
        {"role": "user", "content": "A question"},
        {"role": "assistant", "content": "A reply"},
    ]
