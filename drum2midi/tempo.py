"""Tempo estimation and beat-grid phase search."""
import numpy as np

from .model import Grid


def estimate_tempo(feat, bpm_range=(60.0, 200.0)):
    """Estimate BPM from the autocorrelation of the onset-strength envelope."""
    hop_s = feat.hop / feat.sr
    x = feat.flux - float(feat.flux.mean())
    n = len(x)
    lo = int(round(60.0 / bpm_range[1] / hop_s))
    hi = int(round(60.0 / bpm_range[0] / hop_s))
    if n <= hi + 1 or lo < 1:
        return None
    corr = np.correlate(x, x, mode="full")[n - 1:]
    lags = np.arange(lo, hi + 1)
    comb = np.zeros(len(lags))
    for k in (1, 2, 3, 4):
        idx = lags * k
        valid = idx < n
        comb[valid] += corr[idx[valid]]
    lag = int(lags[int(np.argmax(comb))])
    return 60.0 / (lag * hop_s)


def build_grid(feat, bpm=None, subdivision=4):
    """Build the quantization grid.

    Returns (Grid, step_seconds). Phase is chosen to maximize onset strength
    sampled on the sub-beat grid. first_beat is a grid point near 0.
    """
    if bpm is None:
        bpm = estimate_tempo(feat)
        if bpm is None:
            bpm = 120.0
    beat = 60.0 / bpm
    step = beat / subdivision

    t_end = float(feat.times[-1])
    best_score, best_phase = -np.inf, 0.0
    for phase in np.arange(0.0, step, 0.001):
        pos = np.arange(phase, t_end, step)
        if len(pos) < 2:
            continue
        score = float(feat.flux[feat.indices(pos)].sum())
        if score > best_score:
            best_score, best_phase = score, float(phase)

    return Grid(bpm=float(bpm), first_beat=best_phase), step
