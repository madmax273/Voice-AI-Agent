import numpy as np
from src.echo import EchoCanceller, to_echo_rate, ECHO_RATE

BLOCK = 480


def _run(canceller, mic):
    out = []
    for i in range(0, len(mic) - BLOCK + 1, BLOCK):
        out.append(canceller.process(mic[i:i + BLOCK]))
    return np.concatenate(out)


def _echo_scenario(seconds=6, seed=0):
    """A reference that sounds like speech (low-frequency heavy), sent through a fake room."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(ECHO_RATE * seconds)
    ref = np.zeros_like(white)
    for i in range(1, len(white)):
        ref[i] = 0.97 * ref[i - 1] + white[i]
    ref *= 0.05
    h = np.zeros(3000)
    h[1600:] = rng.standard_normal(1400) * 0.3 * np.exp(-np.arange(1400) / 400)
    echo = np.convolve(ref, h)[:len(ref)]
    return ref, echo


def _db(x):
    return 10 * np.log10(np.mean(x**2) + 1e-12)


def test_echo_is_removed_after_the_model_learns():
    ref, echo = _echo_scenario()
    ec = EchoCanceller()
    ec.begin(ref)
    out = _run(ec, echo)
    late = slice(int(4.5 * ECHO_RATE), int(6 * ECHO_RATE))
    assert _db(out[late]) < _db(echo[late]) - 20  # at least 20 dB quieter once learned


def test_user_voice_is_kept_while_agent_talks():
    ref, echo = _echo_scenario()
    rng = np.random.default_rng(1)
    user = np.zeros(len(ref))
    start = int(3.5 * ECHO_RATE)
    user[start:start + ECHO_RATE] = rng.standard_normal(ECHO_RATE) * 0.05
    ec = EchoCanceller()
    ec.begin(ref)
    out = _run(ec, echo + user)
    talk = slice(start, start + ECHO_RATE)
    # The user's voice should survive: the output is close to the user's level, not the echo.
    assert _db(out[talk]) > _db(user[talk]) - 3


def test_passes_mic_through_when_nothing_is_playing():
    ec = EchoCanceller()
    mic = np.random.default_rng(2).standard_normal(BLOCK) * 0.05
    assert np.array_equal(ec.process(mic), mic)


def test_end_stops_the_reference():
    ec = EchoCanceller()
    ec.begin(np.ones(4800))
    ec.end()
    mic = np.ones(BLOCK)
    assert np.array_equal(ec.process(mic), mic)


def test_to_echo_rate_changes_length_correctly():
    assert len(to_echo_rate(np.zeros(24000), 24000)) == 16000
    assert len(to_echo_rate(np.zeros(16000), 16000)) == 16000
