import asyncio
import os
import tempfile
import uuid

import edge_tts
from playsound import playsound

VOICE = "en-US-AriaNeural"


def _new_audio_path() -> str:
    # A fresh file in the OS temp dir each time. This avoids two problems:
    # (1) playsound on Windows keeps the previous file locked, so reusing one
    #     name causes "Permission denied" when overwriting it;
    # (2) writing inside a OneDrive-synced folder can lock the file mid-sync.
    return os.path.join(tempfile.gettempdir(), f"voiceai_{uuid.uuid4().hex}.mp3")


def _synthesize(text: str, path: str) -> None:
    async def run():
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(path)

    asyncio.run(run())


def say(text: str) -> None:
    if not text or not text.strip():
        return
    path = _new_audio_path()
    _synthesize(text, path)
    try:
        playsound(path)
    finally:
        # Best-effort cleanup; ignore if the file is still locked.
        try:
            os.remove(path)
        except OSError:
            pass
