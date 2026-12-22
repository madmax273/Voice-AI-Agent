"""Acoustic echo cancellation (a learning version).

The problem: when the agent speaks through speakers, the microphone hears the
agent's own voice too. We know exactly what we are playing (the "reference"),
so we can learn how that sound reaches the mic and subtract it.

How it works (NLMS = Normalized Least Mean Squares, an adaptive filter):
  1. Keep a history of the reference audio, as long as the echo can last.
  2. Estimate the echo in the mic as a weighted sum of recent reference samples.
     The weights w describe the room: how loud the echo is and how late it arrives.
  3. Subtract the estimate: whatever is left is the user's voice (plus noise).
  4. Nudge the weights to reduce the leftover, but only when the leftover is small
     compared with the mic signal (so the filter doesn't learn to cancel the user).

Production systems use WebRTC's AEC or similar. This version is simpler and
only handles a fixed speaker-to-mic path.
"""
import threading

import numpy as np

ECHO_RATE = 16000  # the mic runs at 16 kHz, so the reference must too
TAPS = 6400  # 0.4 s of echo memory: covers speaker, driver and room delay
MU = 0.5  # adaptation speed (0 < mu < 1): higher learns faster but is less stable
ADAPT_ALWAYS_SAMPLES = 2 * ECHO_RATE  # adapt freely for the first 2 s of reference
DOUBLE_TALK_RATIO = 0.5  # freeze adaptation if the leftover is over half the mic energy
DIVERGED_RATIO = 4.0  # if the leftover is 4x louder than the mic, the filter has gone wrong
PRE_EMPHASIS = 0.95  # whitening strength: y[t] = x[t] - 0.95 * x[t-1]


def to_echo_rate(samples: np.ndarray, rate: int) -> np.ndarray:
    """Resample mono audio to the echo canceller's 16 kHz (simple linear interpolation)."""
    samples = np.asarray(samples, dtype=np.float64)
    if rate == ECHO_RATE or len(samples) == 0:
        return samples
    new_length = int(round(len(samples) * ECHO_RATE / rate))
    old_times = np.arange(len(samples)) / rate
    new_times = np.arange(new_length) / ECHO_RATE
    return np.interp(new_times, old_times, samples)


def pre_emphasis(x: np.ndarray, prev: float) -> tuple[np.ndarray, float]:
    """Whiten audio with a simple first-order filter. Returns (filtered, last input sample)."""
    y = x.copy()
    y[0] = x[0] - PRE_EMPHASIS * prev
    y[1:] = x[1:] - PRE_EMPHASIS * x[:-1]
    return y, float(x[-1]) if len(x) else prev


def de_emphasis(y: np.ndarray, prev: float) -> tuple[np.ndarray, float]:
    """Undo pre_emphasis (an inverse filter). Returns (audio, last output sample)."""
    x = np.empty_like(y)
    last = prev
    for i in range(len(y)):
        last = y[i] + PRE_EMPHASIS * last
        x[i] = last
    return x, last


class EchoCanceller:
    def __init__(self, taps: int = TAPS, mu: float = MU):
        self.taps = taps
        self.mu = mu
        self.w = np.zeros(taps)  # the learned model of the echo path
        self._history = np.zeros(taps)  # the most recent reference samples, newest last
        self._pending = np.zeros(0)  # reference audio waiting to be matched to mic blocks
        self._lock = threading.Lock()
        self._adapted = 0  # reference samples seen so far, for the "adapt freely" phase
        self._mic_prev = 0.0  # filter state for whitening the mic
        self._ref_prev = 0.0  # filter state for whitening the reference
        self._out_prev = 0.0  # filter state for turning the residual back into audio

    # --- called from the speaker side -------------------------------------

    def begin(self, reference_16k: np.ndarray) -> None:
        """Start a new reference: the audio that is about to be played."""
        with self._lock:
            self._pending = np.asarray(reference_16k, dtype=np.float64).copy()

    def end(self) -> None:
        """Playback stopped (finished or interrupted): no more reference."""
        with self._lock:
            self._pending = np.zeros(0)

    # --- called from the microphone side ----------------------------------

    def _take_reference(self, n: int) -> tuple[np.ndarray, bool]:
        with self._lock:
            active = len(self._pending) > 0
            ref = self._pending[:n]
            self._pending = self._pending[n:]
        if len(ref) < n:
            ref = np.concatenate([ref, np.zeros(n - len(ref))])
        return ref, active

    def process(self, mic: np.ndarray) -> np.ndarray:
        """Return the mic block with the agent's own echo removed."""
        mic = np.asarray(mic, dtype=np.float64)
        n = len(mic)
        ref, active = self._take_reference(n)

        # Whiten both signals first (see pre_emphasis). Learning is much more stable on
        # whitened audio, because speech is mostly low-frequency energy.
        mic_w, self._mic_prev = pre_emphasis(mic, self._mic_prev)
        ref_w, self._ref_prev = pre_emphasis(ref, self._ref_prev)

        # buf = the last `taps` reference samples before this block, then this block's reference.
        # For mic sample i, the reference window is buf[i+1 : i+1+taps].
        buf = np.concatenate([self._history, ref_w])
        self._history = buf[-self.taps:]

        if not active:
            return mic  # nothing is playing, so there is no echo to remove

        # Same maths as "for each sample, dot the window with w", but done with FFTs
        # (fast correlation) instead of building a big matrix.
        size = 1 << (len(buf) - 1).bit_length()
        buf_fft = np.fft.rfft(buf, size)
        echo_estimate = np.fft.irfft(buf_fft * np.conj(np.fft.rfft(self.w, size)), size)[1:n + 1]
        leftover_w = mic_w - echo_estimate

        mic_power = np.sum(mic_w**2)
        still_learning = self._adapted < ADAPT_ALWAYS_SAMPLES
        model_explains_mic = np.sum(leftover_w**2) < DOUBLE_TALK_RATIO * mic_power
        if still_learning or model_explains_mic:
            # Gradient: how each weight should move to reduce the leftover.
            leftover_fft = np.fft.rfft(leftover_w, size)
            gradient = np.fft.irfft(buf_fft * np.conj(leftover_fft), size)[1:self.taps + 1]
            # Power of the reference windows (their sum of squares), for normalising.
            squares = np.concatenate([[0.0], np.cumsum(buf**2)])
            starts = np.arange(1, n + 1)
            power = np.sum(squares[starts + self.taps] - squares[starts]) + 1e-6
            # Block NLMS: the factor n makes one block count like n per-sample updates.
            self.w += self.mu * n * gradient / power
            self._adapted += n

        # Safety net: if the filter ever makes things much worse, start learning again.
        if np.sum(leftover_w**2) > DIVERGED_RATIO * mic_power + 1e-9:
            self.w[:] = 0.0
            self._adapted = 0

        # Turn the echo estimate back into normal audio and subtract it from the raw mic.
        # (Converting the estimate, not the leftover, avoids amplifying errors.)
        echo_raw, self._out_prev = de_emphasis(echo_estimate, self._out_prev)
        return mic - echo_raw
