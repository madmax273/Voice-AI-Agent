import threading
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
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
    play.assert_called_once_with(target, None, device=None, echo=None)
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


def test_play_uses_chosen_speaker():
    fake_audio = np.zeros(2400, dtype="float32")
    with patch("src.speak.sf.read", return_value=(fake_audio, 24000)), \
         patch("src.speak.sd") as sd:
        speak.play("any.mp3", threading.Event(), device=7)
    assert sd.play.call_args.kwargs["device"] == 7


def test_find_speaker_accepts_index_name_or_nothing():
    fake_speakers = [(3, "Speakers (Realtek)"), (4, "Headset (OnePlus Nord Buds 3r)")]
    with patch("src.speak.list_speakers", return_value=fake_speakers):
        assert speak.find_speaker(None) is None
        assert speak.find_speaker("4") == 4
        assert speak.find_speaker("oneplus") == 4
        with pytest.raises(RuntimeError, match="No speaker"):
            speak.find_speaker("Nonexistent")


def test_split_sentences_cuts_on_full_stops_and_keeps_numbers_whole():
    sentences, rest = speak.split_sentences("It costs $5.00 today. Shipping is free over $50. Done")
    assert sentences == ["It costs $5.00 today.", "Shipping is free over $50."]
    assert rest == " Done"


def test_split_sentences_handles_quotes_and_line_breaks():
    sentences, rest = speak.split_sentences('He said "Yes." Next line\nAnd more')
    assert sentences == ['He said "Yes."', "Next line"]
    assert rest == "And more"


def _fake_pipeline(monkeypatch, play_results=None):
    """Replace synthesis and playback so the reply pipeline runs without audio or network."""
    synthesized, played = [], []

    def fake_synthesize(text, path):
        synthesized.append(text)

    results = list(play_results or [])

    def fake_play(path, interrupt=None, device=None, echo=None):
        played.append(path)
        return results.pop(0) if results else True

    monkeypatch.setattr(speak, "_synthesize", fake_synthesize)
    monkeypatch.setattr(speak, "play", fake_play)
    return synthesized, played


def test_reply_speaker_speaks_each_sentence_in_order(monkeypatch):
    synthesized, played = _fake_pipeline(monkeypatch)
    reply = speak.ReplySpeaker()
    assert reply.feed("Hello there. How ") is True
    assert reply.feed("are you? Fine") is True
    assert reply.finish() is True
    assert synthesized == ["Hello there.", "How are you?", "Fine"]
    assert len(played) == 3


def test_reply_speaker_stops_when_the_user_talks_over_it(monkeypatch):
    synthesized, played = _fake_pipeline(monkeypatch, play_results=[False])
    reply = speak.ReplySpeaker()
    reply.feed("First sentence. Second sentence. ")
    assert reply.finish() is False  # cut off after the first sentence
    assert reply.cut is True
    assert reply.feed("More text.") is False  # nothing more is accepted
    assert len(played) == 1


def test_reply_speaker_skips_a_sentence_that_fails_to_synthesize(monkeypatch):
    synthesized, played = _fake_pipeline(monkeypatch)
    real_fake = speak._synthesize

    def flaky(text, path):
        if text.startswith("Bad"):
            raise RuntimeError("network hiccup")
        real_fake(text, path)

    monkeypatch.setattr(speak, "_synthesize", flaky)
    reply = speak.ReplySpeaker()
    reply.feed("Bad one. Good one. ")
    assert reply.finish() is True
    assert synthesized == ["Good one."]
    assert len(played) == 1


def test_reply_speaker_plays_nothing_when_the_reply_is_empty(monkeypatch):
    synthesized, played = _fake_pipeline(monkeypatch)
    reply = speak.ReplySpeaker()
    assert reply.finish() is True
    assert synthesized == [] and played == []
