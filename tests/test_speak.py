from unittest.mock import patch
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
         patch("src.speak.playsound") as play:
        speak.say("Hello world")

    synth.assert_called_once()
    play.assert_called_once_with(target)
    # The temp file is cleaned up after playing.
    assert not (tmp_path / "out.mp3").exists()


def test_say_empty_text_does_nothing():
    with patch("src.speak._synthesize") as synth, patch("src.speak.playsound") as play:
        speak.say("   ")
    synth.assert_not_called()
    play.assert_not_called()
