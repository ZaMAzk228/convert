"""Rule-based voice classification from a single onset's spectral snapshot.

Deliberately transparent: each rule is a handful of comparisons on band
energies, centroid, flatness, dominant low frequency and decay ratios, so
tuning means reading numbers off --debug-png instead of guessing.

Decision order matters: cymbals first (they dominate every band), then hats,
then the tonal low family (kick vs toms, split by fundamental frequency),
then snare as the noisy mid-band default.
"""
import numpy as np

from .model import Onset

TOM_LOW, TOM_MID, TOM_HIGH = "low_tom", "mid_tom", "high_tom"

# Rough fundamental ranges (Hz) for the tonal low family.
KICK_MAX_HZ = 85.0
TOM_SPLIT = (115.0, 165.0)  # low/mid, mid/high boundaries

# Sustain thresholds, measured on the fast band envelopes over +5..+55 ms.
# That short window is the whole point: at 16ths the next hit lands ~100 ms
# away, so any longer look-ahead measures the following stroke rather than this
# one's tail. Measured values: closed hat 0.01, open hat 0.38, snare 0.43,
# crash 0.85-1.04, and they hold up at every hit density (see tools/probe_sustain.py).
CRASH_DECAY = 0.60
OPEN_HAT_DECAY = 0.15
SNARE_BODY_DECAY = 0.45


def classify_onset(o: Onset) -> str:
    """Map one onset to a drum voice name.

    The onset carries the spectral group that actually fired. That matters when
    instruments sound together: a hat struck with a kick has a global spectrum
    dominated by the kick, but its transient came from the high group, so the
    group is a stronger cue than the absolute spectrum.

    Within a group, centroid gives brightness, body_decay separates decaying
    from ringing bodies, and the fundamental separates kick from toms.
    """
    total = o.low + o.low_mid + o.high_mid + o.high + 1e-9
    low_share = o.low / total
    mid_share = o.low_mid / total
    high_share = (o.high_mid + o.high) / total

    if o.group == "high":
        # A cymbal keeps ringing long after the attack; a hat does not. The
        # short +5..+55 ms window is what makes this survive fast patterns.
        if o.high_decay > CRASH_DECAY:
            return "crash"
        return "closed_hat" if o.high_decay < OPEN_HAT_DECAY else "open_hat"

    if o.group == "mid":
        if o.centroid > 3000.0:
            if o.high_decay > CRASH_DECAY:
                return "crash"
            return "closed_hat" if o.high_decay < OPEN_HAT_DECAY else "open_hat"
        if o.centroid < 500.0 and o.body_decay >= SNARE_BODY_DECAY:
            return _low_family(o)
        return "snare"

    # --- low group: kick, toms, snare body ---
    if (low_share + mid_share) > 0.25:
        return _low_family(o)
    if o.centroid > 3000.0:
        if o.high_decay > CRASH_DECAY:
            return "crash"
        return "closed_hat" if o.high_decay < OPEN_HAT_DECAY else "open_hat"
    return "snare"


def _low_family(o: Onset) -> str:
    """Split the dark family: snare (fast body) vs kick/toms (ringing)."""
    if o.body_decay < SNARE_BODY_DECAY:
        return "snare"
    if o.low_peak_hz < KICK_MAX_HZ:
        return "kick"
    if o.low_peak_hz < TOM_SPLIT[0]:
        return TOM_LOW
    if o.low_peak_hz < TOM_SPLIT[1]:
        return TOM_MID
    return TOM_HIGH


def classify_all(onsets):
    return [classify_onset(o) for o in onsets]


# A single stroke can legitimately produce at most one of these plus one of those.
LOW_FAMILY = {"kick", "snare", TOM_LOW, TOM_MID, TOM_HIGH}
HIGH_FAMILY = {"closed_hat", "open_hat", "crash"}


def consolidate(onsets, voices, window_ms=35.0):
    """Drop impossible voice combinations within one stroke.

    Every struck instrument leaks into the neighbouring spectral groups, so
    peak picking alone yields e.g. both a snare and a spurious tom from one
    hit. Real drumming at a given instant is at most one bass/mid instrument
    plus one cymbal, so the stronger candidate of each family is kept.
    """
    order = sorted(range(len(onsets)), key=lambda i: onsets[i].time)
    kept = []
    clusters = {}
    for i in order:
        t = onsets[i].time
        key = round(t / (window_ms / 1000.0))
        # merge neighbouring buckets so a hit near a boundary is one cluster
        for cand in (key - 1, key, key + 1):
            if cand in clusters and onsets[clusters[cand][0]].time >= t - window_ms / 1000.0:
                key = cand
                break
        clusters.setdefault(key, []).append(i)

    for _key, idxs in sorted(clusters.items()):
        best = {}
        for i in idxs:
            fam = "low" if voices[i] in LOW_FAMILY else "high"
            if fam not in best or onsets[i].strength > onsets[best[fam]].strength:
                best[fam] = i
        kept.extend(best.values())

    kept.sort(key=lambda i: onsets[i].time)
    return [onsets[i] for i in kept], [voices[i] for i in kept]


def velocities(onsets, voices, mode="energy", flat_value=96,
               vmin=35, vmax=120):
    """Assign MIDI velocities.

    mode=energy: per-voice percentile rank of onset strength, sqrt-compressed.
    mode=flat:   constant.
    """
    strengths = np.array([o.strength for o in onsets], dtype=float)
    out = [flat_value] * len(onsets)
    if mode != "energy":
        return out
    for voice in set(voices):
        idx = [i for i, v in enumerate(voices) if v == voice]
        if not idx:
            continue
        s = strengths[idx]
        if s.max() <= 0:
            continue
        rank = (s - s.min()) / (s.max() - s.min() + 1e-9)
        for j, i in enumerate(idx):
            out[i] = int(round(vmin + (vmax - vmin) * np.sqrt(rank[j])))
    return out
