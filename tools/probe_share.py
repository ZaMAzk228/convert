"""Is the high-band share separable between "a hat is playing" and "it is not"?

    python tools/probe_share.py [pattern ...]

Voice selection needs one number that says whether a group really contributed
to a hit. This measures, at every ground-truth hit of a real groove, the
fraction of energy in the high group, split by whether a cymbal/hat is part of
that hit. If the two distributions overlap, no threshold on this feature can
work and the detector must not rely on it; if they separate, the gap gives the
threshold directly.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drum2midi import synth
from drum2midi.features import BANDS, compute_features

CYMBAL = {"closed_hat", "open_hat", "crash"}


def group_of(band_name):
    lo, hi = BANDS[band_name]
    mid = (lo + hi) / 2.0
    return "low" if mid < 400 else ("mid" if mid < 3000 else "high")


def shares(feat, t):
    per = {"low": 0.0, "mid": 0.0, "high": 0.0}
    for band, _range in BANDS.items():
        e = float(feat.band_power[band][feat.frame_of(t)])
        per[group_of(band)] += e * e
    total = sum(per.values())
    return {k: v / total for k, v in per.items()} if total > 0 else per


def report(pattern, bpm, bars=2):
    x, sr, truth = synth.render(pattern, bpm=bpm, bars=bars, seed=3)
    feat = compute_features(x, sr)
    with_hat, without = [], []
    for t, voices in sorted(_per_time(truth).items()):
        sh = shares(feat, t)["high"]
        (with_hat if voices & CYMBAL else without).append(sh)

    def q(vals):
        if not vals:
            return "n=  0"
        a = np.array(vals)
        return (f"n={len(a):3d} p10={np.percentile(a, 10):.3f} "
                f"med={np.median(a):.3f} p90={np.percentile(a, 90):.3f}")

    print(f"{pattern:6s} {bpm:5.0f}  hat  {q(with_hat)}")
    print(f"{'':6s} {'':5s}  none {q(without)}")


def _per_time(truth):
    out = {}
    for voice, ts in truth.items():
        for t in ts:
            key = round(t, 3)
            out.setdefault(key, set()).add(voice)
    return out


def main():
    patterns = sys.argv[1:] or ["rock", "funk", "metal"]
    for pattern in patterns:
        for bpm in (90, 120, 150):
            report(pattern, bpm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
