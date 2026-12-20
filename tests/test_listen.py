from unittest.mock import patch, MagicMock
import numpy as np
import pytest
from src import listen


def _block(loud: bool) -> np.ndarray:
    """One 30 ms block of mic audio: loud speech-like signal or near silence."""
    level = 0.3 if loud else 0.001
    return np.full((listen.BLOCK, 1), level, dtype="float32")


def _feed(listener, blocks):
    for b in blocks:
        listener._on_audio(b, listen.BLOCK, None, None)


def test_transcribe_returns_text(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    audio_file = tmp_path / "some.wav"
    audio_file.write_bytes(b"fake-audio")  # _transcribe opens the file, so it must exist
    fake_client = MagicMock()
    fake_client.audio.transcriptions.create.return_value = MagicMock(text="hello there")
    with patch("src.listen.Groq", return_value=fake_client):
        result = listen._transcribe(str(audio_file))
    assert result == "hello there"


def test_transcribe_without_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        listen._transcribe("some.wav")


def test_silence_produces_no_utterance():
    listener = listen.Listener()
    _feed(listener, [_block(loud=False)] * 100)
    assert listener.next_utterance(timeout=0) is None


def test_speech_then_silence_produces_one_utterance():
    listener = listen.Listener()
    speech = [_block(loud=True)] * 20
    silence = [_block(loud=False)] * (listen.END_SILENCE_BLOCKS + 1)
    _feed(listener, speech + silence)
    audio = listener.next_utterance(timeout=0)
    assert audio is not None
    # The utterance includes the speech (plus the quiet tail we waited through).
    assert len(audio) >= 20 * listen.BLOCK


def test_short_blip_is_ignored():
    listener = listen.Listener()
    blip = [_block(loud=True)] * 2  # far below START_BLOCKS
    _feed(listener, blip + [_block(loud=False)] * (listen.END_SILENCE_BLOCKS + 1))
    assert listener.next_utterance(timeout=0) is None


def test_speech_while_agent_talks_sets_interrupt():
    listener = listen.Listener(barge_in=True)
    listener.agent_speaking.set()
    _feed(listener, [_block(loud=True)] * listen.START_BLOCKS)
    assert listener.interrupted.is_set()


def test_no_interrupt_when_barge_in_disabled():
    listener = listen.Listener(barge_in=False)
    listener.agent_speaking.set()
    _feed(listener, [_block(loud=True)] * listen.START_BLOCKS)
    assert not listener.interrupted.is_set()


def test_no_interrupt_when_agent_is_quiet():
    listener = listen.Listener(barge_in=True)
    _feed(listener, [_block(loud=True)] * listen.START_BLOCKS)
    assert not listener.interrupted.is_set()


def test_transcribe_saves_then_cleans_up():
    audio = np.zeros(listen.BLOCK, dtype="float32")
    with patch("src.listen._transcribe", return_value="  hi there ") as tr, \
         patch("src.listen.sf.write") as write, \
         patch("src.listen.os.remove") as remove:
        result = listen.transcribe(audio)
    assert result == "hi there"
    assert write.call_args.args[0] == tr.call_args.args[0]  # same file written and read
    remove.assert_called_once()


def test_find_mic_accepts_index_name_or_nothing():
    fake_mics = [(1, "Microphone Array"), (2, "Headset (OnePlus Nord Buds 3r)")]
    with patch("src.listen.list_mics", return_value=fake_mics):
        assert listen.find_mic(None) is None
        assert listen.find_mic("") is None
        assert listen.find_mic("5") == 5
        assert listen.find_mic("onePlus") == 2
        with pytest.raises(RuntimeError, match="No microphone"):
            listen.find_mic("Nonexistent")


def test_start_reports_a_clear_error_when_mic_cannot_open():
    import sounddevice as sd
    listener = listen.Listener(device=None)
    with patch("src.listen.sd.InputStream", side_effect=sd.PortAudioError("device gone")), \
         patch("src.listen._mic_name", return_value="Headset"):
        with pytest.raises(RuntimeError, match="Could not open the microphone"):
            listener.start()
    assert listener._stream is None
