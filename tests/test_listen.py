from unittest.mock import patch, MagicMock
import pytest
from src import listen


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


def test_listen_records_then_transcribes():
    with patch("src.listen._record") as record, \
         patch("src.listen._transcribe", return_value="  spoken words  ") as transcribe:
        result = listen.listen()
    record.assert_called_once()
    transcribe.assert_called_once()
    # The recorded path passed to _record is the same one transcribed.
    assert record.call_args.args[0] == transcribe.call_args.args[0]
    # Result is stripped of surrounding whitespace.
    assert result == "spoken words"
