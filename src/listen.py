"""Microphone input: always listening, cut speech into utterances, transcribe.

A background audio callback (the `Listener`) looks at every 30 ms block of
sound and decides "speech" or "silence" from its loudness (voice activity
detection, VAD). When someone talks it records until they go quiet, then puts
the whole utterance on a queue. If the agent is speaking when the user starts
talking, the listener also raises an `interrupted` flag so playback can stop.
"""
import logging
import os
import queue
import tempfile
import threading
import time
import uuid

import numpy as np
import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
log = logging.getLogger("listen")

STT_MODEL = "whisper-large-v3"
SAMPLE_RATE = 16000  # 16 kHz mono is what Whisper expects
BLOCK = SAMPLE_RATE * 30 // 1000  # 30 ms of audio = 480 samples per callback

# Loudness (RMS, audio scaled to -1..1) that counts as speech. Tune these if
# the agent reacts to background noise (raise) or ignores you (lower).
SPEECH_THRESHOLD = 0.02
# While the agent talks, its own voice can leak into the mic, so require more.
# Headphones avoid this almost entirely.
BARGE_IN_THRESHOLD = 0.05

START_BLOCKS = 7  # ~210 ms of speech before we treat it as an utterance
END_SILENCE_BLOCKS = 27  # ~800 ms of silence ends the utterance
MAX_BLOCKS = 500  # ~15 s cap so a stuck mic can't record forever


def _new_audio_path() -> str:
    return os.path.join(tempfile.gettempdir(), f"voiceai_rec_{uuid.uuid4().hex}.wav")


def list_mics() -> list[tuple[int, str]]:
    """Return (index, name) for every microphone, so you can set MIC_DEVICE."""
    return [
        (i, d["name"])
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]


def find_mic(choice: str | None):
    """Turn MIC_DEVICE into a sounddevice device: an index, a name fragment, or None.

    None means "use the Windows default microphone".
    """
    if not choice or not choice.strip():
        return None
    choice = choice.strip()
    if choice.isdigit():
        return int(choice)
    for index, name in list_mics():  # first match wins, so the MME entry is picked
        if choice.lower() in name.lower():
            return index
    raise RuntimeError(
        f"No microphone matches MIC_DEVICE={choice!r}. Run "
        "'python main.py --list-mics' to see the names."
    )


def _mic_name(device) -> str:
    if device is None:
        device = sd.default.device[0]
    return sd.query_devices(device)["name"]


class Listener:
    """Owns the microphone. Call start(), then next_utterance() in a loop."""

    def __init__(self, barge_in: bool = True, device=None):
        self.barge_in = barge_in
        self.device = device  # None = Windows default microphone
        self.agent_speaking = threading.Event()  # main sets this while TTS plays
        self.interrupted = threading.Event()  # set when the user talks over the agent
        self._utterances: queue.Queue = queue.Queue()
        self._stream = None
        # VAD state, only touched by the audio callback thread.
        self._run: list = []  # consecutive loud blocks before speech is confirmed
        self._frames: list = []  # blocks of the utterance being recorded
        self._recording = False
        self._quiet = 0  # consecutive quiet blocks while recording

    def start(self) -> None:
        try:
            self._stream = sd.InputStream(
                device=self.device,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=BLOCK,
                callback=self._on_audio,
            )
            self._stream.start()
        except sd.PortAudioError as e:
            self._stream = None
            raise RuntimeError(
                f"Could not open the microphone ({e}). If you use Bluetooth earbuds, "
                "check they are connected and their microphone is in use (in Windows "
                "Sound settings the earbuds should show as an input device). Or set "
                "MIC_DEVICE in .env to a working microphone: python main.py --list-mics"
            ) from e
        log.info("Microphone: %s", _mic_name(self.device))

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def next_utterance(self, timeout: float | None = None):
        """Return the next complete utterance (numpy array), or None on timeout."""
        try:
            return self._utterances.get(timeout=timeout)
        except queue.Empty:
            return None

    def _threshold(self) -> float:
        return BARGE_IN_THRESHOLD if self.agent_speaking.is_set() else SPEECH_THRESHOLD

    def _on_audio(self, indata, _frames, _time, _status) -> None:
        """Called by sounddevice ~33 times a second with one block of mic audio."""
        block = indata[:, 0].copy()
        loud = float(np.sqrt(np.mean(block**2))) > self._threshold()

        if not self._recording:
            if loud:
                self._run.append(block)
                if len(self._run) >= START_BLOCKS:
                    # Speech confirmed: keep the blocks we already collected so
                    # the first word isn't cut off.
                    self._recording = True
                    self._frames = self._run
                    self._run = []
                    self._quiet = 0
                    level = float(np.sqrt(np.mean(np.concatenate(self._frames) ** 2)))
                    log.info("Speech started (loudness %.4f)", level)
                    if self.agent_speaking.is_set() and self.barge_in:
                        self.interrupted.set()
                        log.info("Barge-in: user talked over the agent")
            else:
                self._run = []
        else:
            self._frames.append(block)
            self._quiet = 0 if loud else self._quiet + 1
            if self._quiet >= END_SILENCE_BLOCKS or len(self._frames) >= MAX_BLOCKS:
                audio = np.concatenate(self._frames)
                log.debug("Utterance captured: %.2f s", len(audio) / SAMPLE_RATE)
                self._utterances.put(audio)
                self._frames = []
                self._recording = False
                self._run = []


def check_mic(seconds: int = 8, device=None) -> None:
    """Print how loud the mic is in half-second windows, to tune the thresholds."""
    windows: list = []
    current: list = []

    def callback(indata, _frames, _time, _status):
        current.append(float(np.sqrt(np.mean(indata[:, 0] ** 2))))
        if len(current) >= 16:  # 16 blocks of 30 ms is about 0.5 s
            windows.append(max(current))
            current.clear()

    print(f"Microphone: {_mic_name(device)}")
    print(f"Speak normally for {seconds} seconds (SPEECH_THRESHOLD = {SPEECH_THRESHOLD})...")
    with sd.InputStream(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=BLOCK, callback=callback):
        time.sleep(seconds)
    for i, level in enumerate(windows):
        bar = "#" * min(60, int(level * 1000))
        print(f"{i * 0.5:5.1f}s  loudness {level:.4f}  {bar}")
    loudest = max(windows) if windows else 0.0
    print(f"Loudest window: {loudest:.4f}. Speech is detected when it is above "
          f"{SPEECH_THRESHOLD}; if your loudest is near that, lower SPEECH_THRESHOLD.")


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


def transcribe(audio: np.ndarray) -> str:
    """Save an utterance to a temp WAV file, transcribe it, and clean up."""
    path = _new_audio_path()
    sf.write(path, audio, SAMPLE_RATE)
    started = time.monotonic()
    try:
        text = _transcribe(path).strip()
        log.info("Transcribed in %.1f s: %r", time.monotonic() - started, text)
        return text
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
