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


def test_transcribe_asks_whisper_for_english(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    audio_file = tmp_path / "some.wav"
    audio_file.write_bytes(b"fake-audio")
    fake_client = MagicMock()
    fake_client.audio.transcriptions.create.return_value = MagicMock(text="hi")
    with patch("src.listen.Groq", return_value=fake_client):
        listen._transcribe(str(audio_file))
    assert fake_client.audio.transcriptions.create.call_args.kwargs["language"] == "en"


def test_transcribe_without_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        listen._transcribe("some.wav")


def test_silence_produces_no_utterance():
    listener = listen.Listener(vad='rms')
    _feed(listener, [_block(loud=False)] * 100)
    assert listener.next_utterance(timeout=0) is None


def test_speech_then_silence_produces_one_utterance():
    listener = listen.Listener(vad='rms')
    speech = [_block(loud=True)] * 20
    silence = [_block(loud=False)] * (listen.END_SILENCE_BLOCKS + 1)
    _feed(listener, speech + silence)
    audio = listener.next_utterance(timeout=0)
    assert audio is not None
    # The utterance includes the speech (plus the quiet tail we waited through).
    assert len(audio) >= 20 * listen.BLOCK


def test_short_blip_is_ignored():
    listener = listen.Listener(vad='rms')
    blip = [_block(loud=True)] * 2  # far below START_BLOCKS
    _feed(listener, blip + [_block(loud=False)] * (listen.END_SILENCE_BLOCKS + 1))
    assert listener.next_utterance(timeout=0) is None


def test_speech_while_agent_talks_sets_interrupt():
    listener = listen.Listener(vad='rms', barge_in=True)
    listener.agent_speaking.set()
    _feed(listener, [_block(loud=True)] * listen.START_BLOCKS)
    assert listener.interrupted.is_set()


def test_no_interrupt_when_barge_in_disabled():
    listener = listen.Listener(vad='rms', barge_in=False)
    listener.agent_speaking.set()
    _feed(listener, [_block(loud=True)] * listen.START_BLOCKS)
    assert not listener.interrupted.is_set()


def test_no_interrupt_when_agent_is_quiet():
    listener = listen.Listener(vad='rms', barge_in=True)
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
    listener = listen.Listener(vad='rms', device=None)
    with patch("src.listen.sd.InputStream", side_effect=sd.PortAudioError("device gone")), \
         patch("src.listen._mic_name", return_value="Headset"):
        with pytest.raises(RuntimeError, match="Could not open any microphone"):
            listener.start()
    assert listener._stream is None


def test_speech_right_after_reply_is_ignored_by_echo_guard():
    listener = listen.Listener(vad='rms')
    listener.end_of_reply()  # the agent just stopped talking
    _feed(listener, [_block(loud=True)] * listen.START_BLOCKS)
    assert listener.next_utterance(timeout=0) is None  # echo, not a new turn
    assert listener._run == []


def test_speech_after_echo_guard_is_heard():
    listener = listen.Listener(vad='rms')
    listener._cooldown_until = 0.0  # cooldown long finished
    _feed(listener, [_block(loud=True)] * listen.START_BLOCKS)
    assert listener._recording is True


def test_start_falls_back_to_default_mic_when_chosen_one_is_missing():
    import sounddevice as sd
    listener = listen.Listener(vad='rms', device=2)
    fake_stream = MagicMock()
    with patch("src.listen.sd.InputStream", side_effect=[sd.PortAudioError("gone"), fake_stream]), \
         patch("src.listen._mic_name", return_value="Windows default"):
        listener.start()
    assert listener.device is None
    assert listener._stream is fake_stream


def test_noise_transcripts_are_ignored_but_real_words_are_not():
    assert listen.is_noise_transcript("you") is True
    assert listen.is_noise_transcript("  Uh... ") is True
    assert listen.is_noise_transcript("") is True
    assert listen.is_noise_transcript("What time is it?") is False
    assert listen.is_noise_transcript("goodbye") is False


def test_quiet_room_gives_low_threshold_and_loud_room_raises_it():
    quiet = listen.Listener(vad='rms')
    quiet._calibrating = True
    quiet._calibration = []
    for _ in range(listen.CALIBRATION_BLOCKS):
        quiet._on_audio(np.full((listen.BLOCK, 1), 0.0003, dtype="float32"), None, None, None)
    assert quiet.speech_threshold == listen.MIN_SPEECH_THRESHOLD  # 0.0003 x 4 is below the floor, so the floor applies
    assert quiet.barge_threshold == listen.MIN_BARGE_IN_THRESHOLD  # laptop speech (about 0.01) can now interrupt

    noisy = listen.Listener(vad='rms')
    noisy._calibrating = True
    for _ in range(listen.CALIBRATION_BLOCKS):
        noisy._on_audio(np.full((listen.BLOCK, 1), 0.02, dtype="float32"), None, None, None)
    assert noisy.speech_threshold == listen.MAX_SPEECH_THRESHOLD  # capped, so quiet speech still counts
    assert noisy.barge_threshold <= listen.MAX_BARGE_IN_THRESHOLD


class _FakeDetector:
    """Stands in for SileroVAD: always reports the same speech probability."""

    def __init__(self, probability: float):
        self.probability = probability

    def push(self, block):
        return [self.probability]


def test_silero_decides_speech_even_when_quiet():
    listener = listen.Listener(vad="silero")
    listener.detector = _FakeDetector(0.9)  # confident speech, but very quiet audio
    quiet = np.full((listen.BLOCK, 1), 0.001, dtype="float32")
    _feed(listener, [quiet] * (listen.START_BLOCKS + 1))
    assert listener._recording is True


def test_silero_ignores_loud_noise_it_does_not_think_is_speech():
    listener = listen.Listener(vad="silero")
    listener.detector = _FakeDetector(0.1)  # not speech, even though it is loud
    _feed(listener, [_block(loud=True)] * (listen.START_BLOCKS + 5))
    assert listener._recording is False


def test_silero_barge_in_still_needs_loudness_while_agent_talks():
    listener = listen.Listener(vad="silero", barge_in=True)
    listener.detector = _FakeDetector(0.9)
    listener.agent_speaking.set()
    quiet = np.full((listen.BLOCK, 1), 0.001, dtype="float32")  # below barge-in loudness
    _feed(listener, [quiet] * (listen.START_BLOCKS + 1))
    assert not listener.interrupted.is_set()


def test_unknown_vad_mode_is_rejected():
    with pytest.raises(ValueError, match="VAD must be"):
        listen.Listener(vad="magic")
