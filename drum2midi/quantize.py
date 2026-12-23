"""Grid quantization with duplicate merge and off-grid rejection."""
import numpy as np

from .model import Event


def quantize(onsets, voices, velocities, grid, step,
             tolerance=0.45, min_gap_ms=25.0, swing=0.5):
    """Snap onsets to the sub-beat grid.

    tolerance: fraction of step beyond which an event is considered off-grid
    and dropped (likely a spurious detection in a cymbal tail).
    swing: 0.5 = straight; 0.6 pushes off-beat 8ths late (triplet feel).
    """
    events = []
    for o, v, vel in zip(onsets, voices, velocities):
        pos = grid.position(o.time)
        k = int(round(pos * 4.0)) / 4.0 if swing == 0.5 else _snap_swing(pos, swing)
        err = (k - pos) * grid.period
        if abs(err) > tolerance * step:
            continue
        t = grid.time(k)
        events.append(Event(onset=o, voice=v, velocity=vel,
                            time=o.time, quantized_time=t,
                            position=k, error_ms=err * 1000.0))

    events.sort(key=lambda e: e.quantized_time)
    return _merge_duplicates(events, min_gap_ms)


def _snap_swing(pos, swing):
    """Snap to a swung 16th grid: odd 8th positions shifted by (swing-0.5)*2."""
    q = round(pos * 4.0) / 4.0
    is_off_eighth = abs((q * 4.0) % 2.0 - 1.0) < 1e-6 or abs((q * 4.0) % 2.0 - 3.0) < 1e-6
    if is_off_eighth:
        # shift the off-beat 8th (positions 0.5, 1.5, ...) toward `swing`
        base = np.floor(q * 2.0) / 2.0
        return float(base + swing / 2.0)
    return float(q)


def _merge_duplicates(events, min_gap_ms):
    """Collapse same-position events, keep the strongest."""
    kept = []
    gap = min_gap_ms / 1000.0
    for e in events:
        if kept and e.quantized_time - kept[-1].quantized_time < gap:
            if e.velocity > kept[-1].velocity:
                kept[-1] = e
            continue
        kept.append(e)
    return kept
