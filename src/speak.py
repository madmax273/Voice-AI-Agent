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


def play(path: str, interrupt: threading.Event | None = None) -> bool:
    """Play an audio file. Returns True if it finished, False if interrupted.

    `sounddevice` can stop playback at any moment (unlike a blocking player),
    so we poll the `interrupt` event while the audio plays.
    """
    data, rate = sf.read(path, dtype="float32")
    sd.play(data, rate)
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


def say(text: str, interrupt: threading.Event | None = None) -> bool:
    """Speak `text`. Returns False if the speech was cut off by `interrupt`."""
    if not text or not text.strip():
        return True
    path = _new_audio_path()
    try:
        started = time.monotonic()
        _synthesize(text, path)
        log.debug("Synthesized %d characters in %.1f s", len(text), time.monotonic() - started)
        return play(path, interrupt)
    finally:
        # Best-effort cleanup; ignore if the file is still in use.
        try:
            os.remove(path)
        except OSError:
            pass
