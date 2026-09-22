from unittest.mock import patch
from src import speak


def test_say_generates_and_plays(tmp_path, monkeypatch):
    monkeypatch.setattr(speak, "OUTPUT_FILE", str(tmp_path / "out.mp3"))

    # Pretend edge-tts wrote a file, and capture the playsound call.
    def fake_synth(text, path):
        with open(path, "wb") as f:
            f.write(b"fake-audio")

    with patch("src.speak._synthesize", side_effect=fake_synth) as synth, \
         patch("src.speak.playsound") as play:
        speak.say("Hello world")

    synth.assert_called_once()
    play.assert_called_once_with(str(tmp_path / "out.mp3"))


def test_say_empty_text_does_nothing():
    with patch("src.speak._synthesize") as synth, patch("src.speak.playsound") as play:
        speak.say("   ")
    synth.assert_not_called()
    play.assert_not_called()
