import os
import tempfile
import uuid

import numpy as np
import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

STT_MODEL = "whisper-large-v3"
SAMPLE_RATE = 16000  # 16 kHz mono is what Whisper expects


def _new_audio_path() -> str:
    return os.path.join(tempfile.gettempdir(), f"voiceai_rec_{uuid.uuid4().hex}.wav")


def _record(path: str) -> None:
    """Record from the mic: Enter to start, Enter again to stop."""
    frames = []

    def callback(indata, _frames, _time, _status):
        frames.append(indata.copy())

    input("Press Enter, then speak...")
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback)
    with stream:
        input("Recording... press Enter to stop.")

    if not frames:
        # No audio captured; write a tiny silent clip so downstream doesn't crash.
        audio = np.zeros((1, 1), dtype="float32")
    else:
        audio = np.concatenate(frames, axis=0)
    sf.write(path, audio, SAMPLE_RATE)


def _transcribe(path: str) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your "
            "free key from https://console.groq.com/keys"
        )
    client = Groq(api_key=api_key)
    with open(path, "rb") as f:
        result = client.audio.transcriptions.create(model=STT_MODEL, file=f)
    return result.text


def listen() -> str:
    """Record speech and return the transcribed text."""
    path = _new_audio_path()
    try:
        _record(path)
        return _transcribe(path).strip()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
