"""Onset detection: adaptive thresholding + per-band-group peak picking.

Two design points matter more than the exact thresholds:

* Peaks are picked **independently per band group** (low / mid / high). A kick
  and a hat struck together produce one broadband ODF peak but two separate
  spectral transients; single-channel peak picking can only ever emit one note
  and silently drops the quieter voice.
* Reverb is handled by an adaptive threshold that follows a smoothed baseline
  of the ODF, so a long cymbal tail lifts the floor instead of producing a
  stream of spurious onsets. Strength is measured as prominence over that
  baseline and later reused for velocity.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d

from .model import Onset

# Flux band index ranges (see features.FLUX_BANDS) mapped to voice families.
GROUPS = (("low", 0, 3), ("mid", 3, 6), ("high", 6, 9))


def _gaussian(x, sigma):
    if sigma <= 0:
        return x
    radius = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(x, k, mode="same")


def detect_onsets(feat, min_gap_ms=35.0, threshold_factor=1.30,
                  baseline_ms=200.0, min_prominence=0.06, smooth_ms=8.0,
                  voice_share=0.05):
    """Return list[Onset] sorted by time, one per struck instrument.

    voice_share controls how many voices a single hit yields. Every instrument
    leaks into neighbouring bands (a kick's beater click lights up the high
    band), so a peak in a group is not enough: the group must hold a real share
    of the hit's energy. A lone kick then yields one note, while a kick struck
    with a hat yields two.
    """
    hop_s = feat.hop / feat.sr
    n_bands = feat.band_flux.shape[0]

    candidates = []
    for name, a, b in GROUPS:
        b = min(b, n_bands)
        if a >= b:
            continue
        env = _gaussian(feat.band_flux[a:b].max(axis=0),
                        max(0.0, smooth_ms / 1000.0 / hop_s))
        for i, prom in _pick_peaks(env, hop_s, threshold_factor,
                                   baseline_ms, min_prominence, min_gap_ms):
            candidates.append((_refine_attack(feat, i, hop_s), name,
                               float(env[i]), prom))

    candidates.sort(key=lambda c: c[0])
    return _dedupe(feat, candidates, min_gap_ms, voice_share)


def _pick_peaks(env, hop_s, threshold_factor, baseline_ms,
                min_prominence, min_gap_ms):
    """Local maxima above an adaptive (baseline-following) threshold."""
    win = max(1, int(round(baseline_ms / 1000.0 / hop_s)))
    baseline = uniform_filter1d(env, size=win, mode="nearest")
    baseline = maximum_filter1d(baseline, size=win, mode="nearest")
    threshold = baseline * threshold_factor + min_prominence

    gap = max(1, int(round(min_gap_ms / 1000.0 / hop_s)))
    cand = np.where((env[1:-1] >= env[:-2]) & (env[1:-1] > env[2:])
                    & (env[1:-1] > threshold[1:-1]))[0] + 1

    kept = []
    for i in cand:
        if kept and i - kept[-1] < gap:
            if env[i] > env[kept[-1]]:
                kept[-1] = i
        else:
            kept.append(i)
    return [(int(i), float(env[i] - baseline[i])) for i in kept]


def _refine_attack(feat, i, hop_s, left_ms=40.0, right_ms=90.0):
    """Snap an ODF peak to the true attack instant.

    The ODF is computed with a centered STFT window, so its peak fires when the
    attack first enters the window edge -- roughly half a window *before* the
    real attack. The search window is therefore strongly asymmetric to the
    right. On the fast (non-windowed) envelope the attack is where energy first
    appears: take the envelope peak in the window, then walk back to the small
    fraction of it that the rise crosses.
    """
    wl = max(2, int(round(left_ms / 1000.0 / hop_s)))
    wr = max(2, int(round(right_ms / 1000.0 / hop_s)))
    lo = max(0, i - wl)
    hi = min(feat.n_frames, i + wr)
    seg = feat.env_fast[lo:hi]
    if len(seg) < 3:
        return float(feat.times[i])

    # Locate the attack as the steepest *rise* in the envelope. Using the
    # envelope peak and walking backwards fails on a quiet hit that follows a
    # loud one: the decaying tail keeps the envelope above any fraction of the
    # local peak, so the walk runs away into the previous hit. A tail only has
    # negative slope, so the derivative is immune to it.
    d = np.diff(seg)
    j = int(np.argmax(d))
    if d[j] <= 0:
        return float(feat.times[i])

    # env_fast is the mean |x| over one hop block, so the block containing the
    # attack is only partially filled: its level relative to the next block
    # says how far into the block the attack landed. Inverting that recovers
    # the attack to a few ms instead of the half-block bias of interpolating
    # between blocks.
    ref = float(seg[min(j + 1, len(seg) - 1)])
    if ref <= 0:
        return float(feat.times[lo + j])
    fill = float(np.clip(float(seg[j]) / ref, 0.0, 1.0))
    return float(feat.times[lo + j] + (1.0 - fill) * hop_s)


def _make_onset(feat, t, strength, prominence, group):
    # Pitch is measured after the transient: the attack frame is click
    # dominated and a kick's pitch has not settled yet. +60 ms is late enough
    # for the body, early enough to stay inside a single stroke.
    body_t = t + 0.060
    return Onset(
        time=t,
        strength=strength,
        low=feat.band_at("low", t),
        low_mid=feat.band_at("low_mid", t),
        high_mid=feat.band_at("high_mid", t),
        high=feat.band_at("high", t),
        centroid=feat.at(feat.centroid, t),
        flatness=feat.at(feat.flatness, t),
        flatness_low=feat.at(feat.flatness_low, body_t),
        flatness_high=feat.at(feat.flatness_high, t),
        low_peak_hz=feat.at(feat.low_peak_hz, body_t),
        low_decay=_decay(feat, "low", t, 40.0, 120.0),
        body_decay=_ratio(feat.env_lo, feat, t, 20.0, 80.0),
        high_decay=_ratio(feat.env_hi, feat, t, 5.0, 55.0),
        group=group,
        prominence=prominence,
    )


def _ratio(env, feat, t, pre_ms, post_ms):
    """Envelope level at t+post relative to its level at t+pre.

    Taken on the fast band envelopes so the tail of a stroke is measured
    without contamination from the following one.
    """
    peak = max(float(env[feat.frame_of(t + pre_ms / 1000.0)]), 1e-6)
    late = float(env[feat.frame_of(t + post_ms / 1000.0)])
    return float(np.clip(late / peak, 0.0, 2.0))


def _body_decay(feat, t, pre_ms=40.0, post_ms=140.0):
    """Sustain of the tonal body: combined low+low_mid energy ratio.

    Measured over both low bands so it stays meaningful for instruments whose
    fundamental sits above the 30-120 Hz band (high toms, snare body).
    """
    def e(time):
        return feat.band_at("low", time) + feat.band_at("low_mid", time)

    peak = max(e(t + pre_ms / 1000.0), 1e-6)
    return float(np.clip(e(t + post_ms / 1000.0) / peak, 0.0, 2.0))


def _decay(feat, band, t, pre_ms, post_ms):
    """Ratio band(t+post)/band(t+pre): short sounds decay, rings stay up."""
    peak = max(feat.band_at(band, t + pre_ms / 1000.0), 1e-6)
    late = feat.band_at(band, t + post_ms / 1000.0)
    return float(np.clip(late / peak, 0.0, 2.0))


def _dedupe(feat, candidates, min_gap_ms, voice_share):
    """Turn per-group peaks into one onset per struck instrument.

    Candidates within the gap form one hit, which is then resolved by
    _resolve_cluster.
    """
    gap = min_gap_ms / 1000.0
    onsets = []
    cluster, t0 = [], None
    for cand in candidates + [None]:
        if cand is not None and (t0 is None or cand[0] - t0 <= gap):
            if t0 is None:
                t0 = cand[0]
            cluster.append(cand)
            continue
        if cluster:
            onsets.extend(_resolve_cluster(feat, cluster, voice_share))
        cluster, t0 = ([cand] if cand is not None else []), (cand[0] if cand else None)

    onsets.sort(key=lambda o: o.time)
    return onsets


# Which feature bands make up each onset group (features.BANDS names). The
# groups index flux bands, the shares are measured on the four feature bands.
GROUP_BANDS = {"low": ("low",), "mid": ("low_mid", "high_mid"), "high": ("high",)}


def group_shares(feat, t):
    """Fraction of the hit's spectral energy in each group at time t.

    Levels cannot decide whether a group really contributed: each ODF band is
    normalized by its own percentile, so a band holding nothing but beater-click
    leak peaks as high as a band holding a hat. The *share* of the hit's energy
    is comparable across bands and across loudness. Measured on the synthetic
    grooves (tools/probe_share.py): hits with no cymbal give a high share under
    0.005 in rock/funk and under 0.13 in metal (crash tails), while hits with a
    cymbal start at 0.08.
    """
    f = feat.frame_of(t)
    per = {group: sum(float(feat.band_power[b][f]) ** 2 for b in bands)
           for group, bands in GROUP_BANDS.items()}
    total = sum(per.values())
    if total <= 0:
        return {group: 0.0 for group in per}
    return {group: v / total for group, v in per.items()}


def _resolve_cluster(feat, cluster, voice_share):
    """Best candidate per surviving group for one hit.

    The loudest group always survives: something was certainly struck there.
    Another group survives only if it holds at least voice_share of the hit's
    energy, otherwise it is leak -- the kick's click in the high band, or a
    snare-like mid peak on a kick-plus-hat hit, which is exactly what made the
    absolute-level rule drop quiet hats while a phantom snare ate the kick.
    """
    best = {}
    for t, group, level, prom in cluster:
        if group not in best or level > best[group][2]:
            best[group] = (t, group, level, prom)
    top = max(best, key=lambda g: best[g][2])
    times = sorted(c[0] for c in cluster)
    share = group_shares(feat, times[len(times) // 2])
    return [
        _make_onset(feat, t, level, prom, group)
        for group, (t, _g, level, prom) in best.items()
        if group == top or share.get(group, 0.0) >= voice_share
    ]
