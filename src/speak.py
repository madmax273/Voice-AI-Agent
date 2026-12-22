"""Text -> speech (edge-tts) and playback that can be interrupted mid-sentence."""
import asyncio
import logging
import os
import tempfile
import threading
import time
import uuid

import edge_tts
import sounddevice as sd
import soundfile as sf

from src.echo import EchoCanceller, to_echo_rate

log = logging.getLogger("speak")
VOICE = "en-US-AriaNeural"


def _new_audio_path() -> str:
    # A fresh file in the OS temp dir each time, so a file that is still
    # locked by a previous playback never blocks a new reply.
    return os.path.join(tempfile.gettempdir(), f"voiceai_{uuid.uuid4().hex}.mp3")


def _synthesize(text: str, path: str) -> None:
    async def run():
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(path)

    asyncio.run(run())


def list_speakers() -> list[tuple[int, str]]:
    """Return (index, name) for every output device, so you can set SPEAKER_DEVICE."""
    return [
        (i, d["name"])
        for i, d in enumerate(sd.query_devices())
        if d["max_output_channels"] > 0
    ]


def find_speaker(choice: str | None):
    """Turn SPEAKER_DEVICE into a device: an index, a name fragment, or None (default)."""
    if not choice or not choice.strip():
        return None
    choice = choice.strip()
    if choice.isdigit():
        return int(choice)
    for index, name in list_speakers():  # first match wins
        if choice.lower() in name.lower():
            return index
    raise RuntimeError(
        f"No speaker matches SPEAKER_DEVICE={choice!r}. Run "
        "'python main.py --list-mics' to see the names."
    )


def play(path: str, interrupt: threading.Event | None = None, device=None,
         echo: EchoCanceller | None = None) -> bool:
    """Play an audio file. Returns True if it finished, False if interrupted.

    `sounddevice` can stop playback at any moment (unlike a blocking player),
    so we poll the `interrupt` event while the audio plays.

    If `echo` is given, the audio is also handed to the echo canceller as its
    reference, so the microphone can subtract the agent's own voice.
    """
    data, rate = sf.read(path, dtype="float32")
    if echo is not None:
        echo.begin(to_echo_rate(data if data.ndim == 1 else data.mean(axis=1), rate))
    try:
        sd.play(data, rate, device=device)
        duration = len(data) / rate
        end_time = time.monotonic() + duration
        log.debug("Playing %.1f s of speech", duration)
        while time.monotonic() < end_time:
            if interrupt is not None and interrupt.is_set():
                sd.stop()
                log.info("Speech cut off by the user after %.1f of %.1f s",
                         duration - (end_time - time.monotonic()), duration)
                return False
            time.sleep(0.05)
        sd.wait()
        return True
    finally:
        if echo is not None:
            echo.end()


def say(text: str, interrupt: threading.Event | None = None, device=None,
        echo: EchoCanceller | None = None) -> bool:
    """Speak `text`. Returns False if the speech was cut off by `interrupt`."""
    if not text or not text.strip():
        return True
    path = _new_audio_path()
    try:
        started = time.monotonic()
        _synthesize(text, path)
        log.debug("Synthesized %d characters in %.1f s", len(text), time.monotonic() - started)
        return play(path, interrupt, device=device, echo=echo)
    finally:
        # Best-effort cleanup; ignore if the file is still in use.
        try:
            os.remove(path)
        except OSError:
            pass
