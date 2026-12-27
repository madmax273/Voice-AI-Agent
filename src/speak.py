"""Text -> speech (edge-tts) and playback that can be interrupted mid-sentence."""
import asyncio
import logging
import os
import queue
import re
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


# A sentence ends with . ! or ? (optionally followed by quotes or brackets) and then
# whitespace, or at a line break. Requiring whitespace after the full stop means
# numbers like "3.5" or "$5.00" are not split.
_SENTENCE_END = re.compile(r'[.!?]+["\')\]]*(?=\s)|\n')


def split_sentences(buffer: str) -> tuple[list[str], str]:
    """Cut the finished sentences out of `buffer`. Returns (sentences, unfinished_rest)."""
    sentences = []
    start = 0
    for match in _SENTENCE_END.finditer(buffer):
        sentence = buffer[start:match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    return sentences, buffer[start:]


class ReplySpeaker:
    """Speaks a reply sentence by sentence while the model is still writing it.

    Two threads work in a pipeline:
      synthesis thread: sentence text -> audio file (edge-tts, about a second each)
      playback thread:  audio file -> speakers (plays while the next one is made)
    So the agent starts talking after the first sentence, and the gaps between
    sentences stay short.

    `interrupt` is anything with an is_set() method (for example the listener's
    event). When it becomes set, playback stops and nothing more is spoken.
    """

    def __init__(self, device=None, interrupt=None, echo: EchoCanceller | None = None):
        self.device = device
        self.interrupt = interrupt
        self.echo = echo
        self.cut = False  # True once the user has talked over the reply
        self._buffer = ""  # model text that does not form a full sentence yet
        self._texts: queue.Queue = queue.Queue()  # sentences waiting to be synthesized
        self._audio: queue.Queue = queue.Queue()  # files waiting to be played
        self._started = time.monotonic()
        self._first_sentence_logged = False
        self._synth = threading.Thread(target=self._synthesize_loop, daemon=True)
        self._player = threading.Thread(target=self._play_loop, daemon=True)
        self._synth.start()
        self._player.start()

    def feed(self, text: str) -> bool:
        """Add a piece of the model's reply. Returns False once the user cut it short."""
        if self.cut:
            return False
        self._buffer += text
        sentences, self._buffer = split_sentences(self._buffer)
        for sentence in sentences:
            self._texts.put(sentence)
        return not self.cut

    def finish(self) -> bool:
        """The reply is complete: speak any unfinished last sentence, wait for speech to end.
        Returns False if the user cut the reply short."""
        if not self.cut and self._buffer.strip():
            self._texts.put(self._buffer.strip())
        self._buffer = ""
        self._texts.put(None)  # no more sentences
        self._player.join()
        return not self.cut

    def abort(self) -> None:
        """Stop without waiting, for example after an error."""
        self.cut = True
        self._texts.put(None)

    def _synthesize_loop(self) -> None:
        try:
            while True:
                sentence = self._texts.get()
                if sentence is None or self.cut:
                    break
                path = _new_audio_path()
                try:
                    _synthesize(sentence, path)
                    self._audio.put(path)
                except Exception:  # one bad sentence should not silence the whole reply
                    log.exception("Could not speak one sentence; skipping it")
        finally:
            self._audio.put(None)  # tells the playback thread there is no more audio

    def _play_loop(self) -> None:
        while True:
            path = self._audio.get()
            if path is None:
                break
            try:
                if self.cut or (self.interrupt is not None and self.interrupt.is_set()):
                    self.cut = True
                    continue
                if not self._first_sentence_logged:
                    self._first_sentence_logged = True
                    log.info("Voice reply started %.1f s after the question",
                             time.monotonic() - self._started)
                if not play(path, self.interrupt, device=self.device, echo=self.echo):
                    self.cut = True
            except Exception:
                log.exception("Playback failed for one sentence")
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
