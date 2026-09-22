from unittest.mock import patch
import main


def test_one_turn_calls_ask_then_say():
    with patch("main.brain.ask", return_value="A reply") as ask, \
         patch("main.speak.say") as say:
        main.handle_turn("A question")
    ask.assert_called_once_with("A question")
    say.assert_called_once_with("A reply")
