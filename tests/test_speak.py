import threading
from unittest.mock import patch, MagicMock

import numpy as np
from src import speak


def test_new_audio_path_is_unique():
    assert speak._new_audio_path() != speak._new_audio_path()


def test_say_generates_plays_and_cleans_up(tmp_path):
    target = str(tmp_path / "out.mp3")

    def fake_synth(text, path):
        with open(path, "wb") as f:
            f.write(b"fake-audio")

    with patch("src.speak._new_audio_path", return_value=target), \
         patch("src.speak._synthesize", side_effect=fake_synth) as synth, \
         patch("src.speak.play", return_value=True) as play:
        assert speak.say("Hello world") is True

    synth.assert_called_once()
    play.assert_called_once_with(target, None)
    # The temp file is cleaned up after playing.
    assert not (tmp_path / "out.mp3").exists()


def test_say_empty_text_does_nothing():
    with patch("src.speak._synthesize") as synth, patch("src.speak.play") as play:
        speak.say("   ")
    synth.assert_not_called()
    play.assert_not_called()


def test_play_returns_false_when_interrupted():
    fake_audio = np.zeros(24000 * 10, dtype="float32")  # 10 seconds of audio
    interrupt = threading.Event()
    interrupt.set()  # the user is already talking over it
    with patch("src.speak.sf.read", return_value=(fake_audio, 24000)), \
         patch("src.speak.sd") as sd:
        assert speak.play("any.mp3", interrupt) is False
    sd.stop.assert_called_once()


def test_play_finishes_when_not_interrupted():
    fake_audio = np.zeros(2400, dtype="float32")  # 0.1 seconds
    with patch("src.speak.sf.read", return_value=(fake_audio, 24000)), \
         patch("src.speak.sd") as sd:
        assert speak.play("any.mp3", threading.Event()) is True
    sd.play.assert_called_once()
    sd.stop.assert_not_called()
