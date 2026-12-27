"""Speech detection with Silero VAD: a small neural network that answers
"is this audio speech?" for each 32 ms window.

Why it's better than the loudness check in listen.py: loudness can't tell a
quiet voice from a fan or a keyboard click. The network was trained on many
kinds of speech and noise, so it looks at the sound's shape, not just its level.

How we run it: the official silero-vad package imports PyTorch, which is a
very large install. The model itself is a single ONNX file (MIT licence, copied
into models/), so we run it with onnxruntime alone.

Each call takes exactly 512 samples (32 ms at 16 kHz) and returns a probability
from 0 to 1. The model also needs the last 64 samples of the previous window
(its "context") and a small state array that it updates every call.
"""
import os

import numpy as np
import onnxruntime as ort

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "silero_vad.onnx")
SAMPLE_RATE = 16000
WINDOW = 512  # samples per model call (32 ms at 16 kHz)
CONTEXT = 64  # extra samples from the previous window, which the model needs
SPEECH_PROBABILITY = 0.5  # above this, a window counts as speech (Silero's default)


class SileroVAD:
    """Feeds audio to the model and remembers its state between calls."""

    def __init__(self, model_path: str = MODEL_PATH):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1  # one thread is plenty for a 2 MB model
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(model_path, sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self._pending = np.zeros(0, dtype=np.float32)  # audio waiting to fill a window
        self.reset()

    def reset(self) -> None:
        """Forget the past: call this when a new stream starts."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)

    def window_probability(self, window: np.ndarray) -> float:
        """Speech probability (0 to 1) for exactly WINDOW samples."""
        if window.shape != (WINDOW,):
            raise ValueError(f"expected {WINDOW} samples, got {window.shape}")
        x = np.concatenate([self._context, window.astype(np.float32).reshape(1, -1)], axis=1)
        out, state = self._session.run(None, {
            "input": x,
            "state": self._state,
            "sr": np.array(SAMPLE_RATE, dtype=np.int64),
        })
        self._state = state
        self._context = x[:, -CONTEXT:]
        return float(out[0][0])

    def push(self, block: np.ndarray) -> list[float]:
        """Add any audio size (for example a 30 ms block) and return the probability
        for every full window that completed. Blocks rarely line up with windows,
        so this may return zero, one, or two probabilities.
        """
        self._pending = np.concatenate([self._pending, block.astype(np.float32).ravel()])
        probabilities = []
        while len(self._pending) >= WINDOW:
            probabilities.append(self.window_probability(self._pending[:WINDOW]))
            self._pending = self._pending[WINDOW:]
        return probabilities
