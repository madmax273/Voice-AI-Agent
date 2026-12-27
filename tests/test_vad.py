"""Tests for the Silero speech detector (src/vad.py) using the real model."""
import numpy as np
import pytest

from src import vad


def test_silence_is_not_speech():
    detector = vad.SileroVAD()
    assert detector.window_probability(np.zeros(vad.WINDOW, dtype=np.float32)) < vad.SPEECH_PROBABILITY


def test_wrong_window_size_is_rejected():
    detector = vad.SileroVAD()
    with pytest.raises(ValueError, match="512"):
        detector.window_probability(np.zeros(480, dtype=np.float32))


def test_push_buffers_30ms_blocks_into_32ms_windows():
    detector = vad.SileroVAD()
    blocks = [np.zeros(480, dtype=np.float32)] * 100  # 3 seconds of 30 ms blocks
    windows = sum(len(detector.push(b)) for b in blocks)
    # 48000 samples / 512 per window = 93 full windows; the remainder waits for more audio.
    assert windows == 48000 // vad.WINDOW


def test_reset_forgets_pending_audio():
    detector = vad.SileroVAD()
    detector.push(np.zeros(400, dtype=np.float32))  # not a full window yet
    detector.reset()
    assert detector.push(np.zeros(400, dtype=np.float32)) == []  # 400 < 512 again
