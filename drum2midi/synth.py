"""Synthesize drum tracks with known ground truth (for tests and tuning).

Voices are crude but spectrally distinct enough to exercise the classifier:
kick = 55 Hz decaying sine, snare = noise + 200 Hz body, hats = short HF
noise, toms = mid sines, crash = long HF noise.
"""
import numpy as np
from scipy.signal import butter, sosfilt

SR = 22050


def _env(n, decay):
    return np.exp(-np.arange(n) / (decay * SR))


def _noise(dur, decay, band=None, order=4, seed=0):
    """Noise burst with exponential decay, optionally band-limited."""
    n = int(dur * SR)
    rng = np.random.RandomState(seed)
    x = rng.randn(n)
    if band is not None:
        sos = butter(order, np.asarray(band) * 2.0 / SR, btype="band", output="sos")
        x = sosfilt(sos, x)
    x = x * _env(n, decay)
    return x / (np.max(np.abs(x)) + 1e-9)


def _pad_to(x, n):
    out = np.zeros(n)
    m = min(n, len(x))
    out[:m] = x[:m]
    return out


def kick(dur=0.32, f0=50.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    # fast pitch drop (real kick settles to its fundamental in ~20-30 ms)
    pitch = 120.0 * np.exp(-t * 70.0) + f0
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    x = np.sin(phase) * _env(n, 0.12)
    x += _pad_to(_noise(0.02, 0.006, band=(2000, 9000), seed=5), n) * 0.25  # click
    return x / (np.max(np.abs(x)) + 1e-9)


def snare(dur=0.25, body=190.0):
    # noise limited to ~500-7000 Hz: bright but clearly below a hat's range
    noise = _noise(dur, 0.055, band=(500, 7000), seed=1)
    t = np.arange(int(dur * SR)) / SR
    tone = np.sin(2 * np.pi * body * t) * _env(len(t), 0.05)
    x = noise * 0.9 + tone * 0.6
    return x / (np.max(np.abs(x)) + 1e-9)


def hat(dur=0.06, open_=False):
    # metallic noise above ~7 kHz, well separated from the snare band
    x = _noise(dur, 0.045 if open_ else 0.012, band=(7000, 10800), order=6, seed=2)
    return x


def tom(freq=110.0, dur=0.35):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * freq * t) * _env(n, 0.13)
    x += np.sin(2 * np.pi * freq * 1.5 * t) * _env(n, 0.06) * 0.3
    x += _pad_to(_noise(0.02, 0.008, band=(1000, 6000), seed=6), n) * 0.2
    return x / (np.max(np.abs(x)) + 1e-9)


def crash(dur=1.6):
    x = _noise(dur, 0.55, band=(4000, 10800), order=4, seed=3)
    x += _noise(dur, 0.25, band=(200, 2000), seed=4) * 0.25  # shimmer/body
    return x / (np.max(np.abs(x)) + 1e-9)


VOICE_SYNTH = {
    "kick": kick,
    "snare": snare,
    "closed_hat": lambda: hat(open_=False),
    "open_hat": lambda: hat(dur=0.5, open_=True),
    "low_tom": lambda: tom(95.0),
    "mid_tom": lambda: tom(130.0),
    "high_tom": lambda: tom(185.0),
    "crash": crash,
}

# One bar (16 sixteenths). Each entry: list of voices at that 16th step.
PATTERNS = {
    "rock": [
        ["kick", "closed_hat"], [], ["closed_hat"], [],
        ["snare", "closed_hat"], [], ["closed_hat"], [],
        ["kick", "closed_hat"], [], ["closed_hat"], [],
        ["snare", "closed_hat"], [], ["closed_hat", "open_hat"], [],
    ],
    "funk": [
        ["kick", "closed_hat"], [], ["closed_hat"], ["kick"],
        ["snare", "closed_hat"], [], ["closed_hat"], ["kick"],
        ["kick", "closed_hat"], [], ["closed_hat"], ["kick"],
        ["snare", "closed_hat"], [], ["closed_hat"], ["open_hat"],
    ],
    "metal": [
        ["kick", "closed_hat"], ["kick"], ["closed_hat"], ["kick"],
        ["snare", "crash"], ["kick"], ["closed_hat"], ["kick"],
        ["kick", "closed_hat"], ["kick"], ["closed_hat"], ["kick"],
        ["snare", "closed_hat"], ["kick"], ["closed_hat"], ["kick"],
    ],
}


def render(pattern="rock", bpm=120.0, bars=4, jitter_ms=0.0, seed=0,
           level_jitter=0.15):
    """Render a pattern to (samples, sr, ground_truth).

    ground_truth: dict voice -> sorted list of onset times (seconds).
    """
    rng = np.random.RandomState(seed)
    step = 60.0 / bpm / 4.0
    n = int(bars * 16 * step * SR) + SR
    y = np.zeros(n, dtype="float64")
    truth = {}
    for bar in range(bars):
        for s, voices in enumerate(PATTERNS[pattern]):
            for v in voices:
                t = (bar * 16 + s) * step
                t += rng.uniform(-jitter_ms, jitter_ms) / 1000.0
                t = max(t, 0.0)
                sample = VOICE_SYNTH[v]()
                gain = 0.85 + rng.uniform(-level_jitter, level_jitter)
                i0 = int(t * SR)
                i1 = min(i0 + len(sample), n)
                y[i0:i1] += sample[: i1 - i0] * gain
                truth.setdefault(v, []).append(t)
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * 0.9
    for v in truth:
        truth[v].sort()
    return y.astype("float32"), SR, truth
