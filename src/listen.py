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

from src.echo import EchoCanceller
from src.vad import SPEECH_PROBABILITY, SileroVAD

load_dotenv()
log = logging.getLogger("listen")

STT_MODEL = "whisper-large-v3"
SAMPLE_RATE = 16000  # 16 kHz mono is what Whisper expects
BLOCK = SAMPLE_RATE * 30 // 1000  # 30 ms of audio = 480 samples per callback

# Loudness (RMS, audio scaled to -1..1). At startup we measure the room's
# background noise for one second and set the thresholds from it, so the same
# code works for a quiet headset mic and a laptop mic. These are the floors.
MIN_SPEECH_THRESHOLD = 0.002  # laptop mics give quiet speech (about 0.003-0.008), so this floor must stay low
MAX_SPEECH_THRESHOLD = 0.02  # never higher than this, even in a noisy room (quiet speech must still count)
MIN_BARGE_IN_THRESHOLD = 0.008  # while the agent talks, its own voice can leak into the mic (the echo canceller removes most of it)
MAX_BARGE_IN_THRESHOLD = 0.04
NOISE_MULTIPLIER = 4  # speech must be this many times louder than the room's noise (laptop speech is only 4-10x the noise)
CALIBRATION_BLOCKS = 33  # about 1 second of audio
# Whisper sometimes turns noise into these words. They aren't real requests.
NOISE_TRANSCRIPTS = {"you", "uh", "um", "hmm", "mm", "ah", "oh"}

# After the agent stops talking, its voice can still echo in the mic for a moment.
# Ignore new speech starts for this long, so the echo can't start a fake turn.
ECHO_TAIL_SECONDS = 0.6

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

    def __init__(self, barge_in: bool = True, device=None, echo_cancel: bool = True,
                 vad: str = "silero"):
        self.barge_in = barge_in
        self.device = device  # None = Windows default microphone
        # Removes the agent's own voice from the mic (see src/echo.py). None = off.
        self.canceller = EchoCanceller() if echo_cancel else None
        # "silero" = neural speech detector (src/vad.py); "rms" = the old loudness check.
        if vad not in ("silero", "rms"):
            raise ValueError(f"VAD must be 'silero' or 'rms', not {vad!r}")
        self.detector = SileroVAD() if vad == "silero" else None
        self._speech_probability = 0.0  # latest answer from the detector
        self.agent_speaking = threading.Event()  # main sets this while TTS plays
        self.interrupted = threading.Event()  # set when the user talks over the agent
        self._utterances: queue.Queue = queue.Queue()
        self._stream = None
        # VAD state, only touched by the audio callback thread.
        self._run: list = []  # consecutive loud blocks before speech is confirmed
        self._frames: list = []  # blocks of the utterance being recorded
        self._recording = False
        self._quiet = 0  # consecutive quiet blocks while recording
        self._cooldown_until = 0.0  # no new speech starts before this time (echo guard)
        self.speech_threshold = MIN_SPEECH_THRESHOLD
        self.barge_threshold = MIN_BARGE_IN_THRESHOLD
        self._calibrating = False
        self._calibration: list = []

    def _open(self, device) -> None:
        self._stream = sd.InputStream(
            device=device,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK,
            callback=self._on_audio,
        )
        self._stream.start()

    def start(self) -> None:
        """Open the microphone, then measure the room's noise for one second.

        If MIC_DEVICE is unavailable, falls back to the Windows default microphone.
        """
        self._calibration = []
        self._calibrating = True
        try:
            self._open(self.device)
        except sd.PortAudioError as chosen_error:
            if self.device is None:
                self._fail(chosen_error)
            try:
                label = _mic_name(self.device)
            except Exception:
                label = f"device {self.device}"
            log.warning(
                "Microphone %r is not available right now, so the Windows default "
                "microphone is used instead. (Set MIC_DEVICE to change this.)", label,
            )
            self.device = None
            try:
                self._open(None)
            except sd.PortAudioError as default_error:
                self._fail(default_error)
        log.info("Microphone: %s", _mic_name(self.device))
        log.info("Calibrating: stay quiet for one second...")
        deadline = time.monotonic() + 3
        while self._calibrating and time.monotonic() < deadline:
            time.sleep(0.05)
        if self._calibrating:  # the stream never delivered audio
            log.warning("Calibration timed out; using the default thresholds")
            self._calibrating = False

    def _fail(self, error: Exception) -> None:
        self._stream = None
        raise RuntimeError(
            f"Could not open any microphone ({error}). Check your microphone is "
            "connected and enabled in Windows Sound settings, or run "
            "python main.py --list-mics to see the options."
        ) from error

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

    def end_of_reply(self) -> None:
        """Call when the agent stops talking: starts the echo-guard cooldown."""
        self._cooldown_until = time.monotonic() + ECHO_TAIL_SECONDS

    def _threshold(self) -> float:
        return self.barge_threshold if self.agent_speaking.is_set() else self.speech_threshold

    def _on_audio(self, indata, _frames, _time, _status) -> None:
        """Called by sounddevice ~33 times a second with one block of mic audio."""
        block = indata[:, 0].copy()
        if self.canceller is not None:
            block = self.canceller.process(block).astype(np.float32)
        level = float(np.sqrt(np.mean(block**2)))
        if self.detector is not None:
            # Feed every block, even during calibration, so the model stays warmed up.
            probabilities = self.detector.push(block)
            if probabilities:
                self._speech_probability = max(probabilities)

        if self._calibrating:
            self._calibration.append(level)
            if len(self._calibration) >= CALIBRATION_BLOCKS:
                floor = float(np.median(self._calibration))
                self.speech_threshold = min(MAX_SPEECH_THRESHOLD, max(MIN_SPEECH_THRESHOLD, floor * NOISE_MULTIPLIER))
                self.barge_threshold = min(MAX_BARGE_IN_THRESHOLD, max(MIN_BARGE_IN_THRESHOLD, self.speech_threshold * 2))
                self._calibrating = False
                log.info("Room noise %.4f: speech threshold %.4f, barge-in threshold %.4f",
                         floor, self.speech_threshold, self.barge_threshold)
            return  # don't treat calibration audio as speech

        if self.detector is not None:
            loud = self._speech_probability > SPEECH_PROBABILITY
            if self.agent_speaking.is_set():
                # Echo guard: while the agent talks, also require the barge-in loudness.
                loud = loud and level > self.barge_threshold
        else:
            loud = level > self._threshold()

        if not self._recording:
            if loud and time.monotonic() >= self._cooldown_until:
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

    def record(dev):
        with sd.InputStream(device=dev, samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=BLOCK, callback=callback):
            print(f"Microphone: {_mic_name(dev)}")
            print(f"Speak normally for {seconds} seconds "
                  f"(speech threshold starts at {MIN_SPEECH_THRESHOLD}; calibrated after 1 s)...")
            time.sleep(seconds)

    try:
        record(device)
    except sd.PortAudioError:
        if device is None:
            raise
        print(f"MIC_DEVICE microphone is not available; testing the Windows default instead.")
        windows.clear()
        current.clear()
        record(None)
    for i, level in enumerate(windows):
        bar = "#" * min(60, int(level * 1000))
        print(f"{i * 0.5:5.1f}s  loudness {level:.4f}  {bar}")
    loudest = max(windows) if windows else 0.0
    print(f"Loudest window: {loudest:.4f}. Speech is detected when it is above "
          f"{MIN_SPEECH_THRESHOLD} (the floor; the app measures room noise at startup).")


def _transcribe(path: str) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your "
            "free key from https://console.groq.com/keys"
        )
    client = Groq(api_key=api_key)
    with open(path, "rb") as f:
        result = client.audio.transcriptions.create(model=STT_MODEL, file=f, language="en")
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


def is_noise_transcript(text: str) -> bool:
    """True for empty text or a lone filler word that Whisper produces from background noise."""
    cleaned = text.lower().strip(" .!?,")
    return cleaned == "" or cleaned in NOISE_TRANSCRIPTS
