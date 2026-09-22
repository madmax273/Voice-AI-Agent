import asyncio
import edge_tts
from playsound import playsound

VOICE = "en-US-AriaNeural"
OUTPUT_FILE = "reply.mp3"


def _synthesize(text: str, path: str) -> None:
    async def run():
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(path)

    asyncio.run(run())


def say(text: str) -> None:
    if not text or not text.strip():
        return
    _synthesize(text, OUTPUT_FILE)
    playsound(OUTPUT_FILE)
