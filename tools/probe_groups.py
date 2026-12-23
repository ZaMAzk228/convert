"""Spectral share of each group at a hit: the quantity voice selection needs.

    python tools/probe_groups.py

Absolute levels are useless here: they depend on mix loudness, and the ODF is
normalized per band so a band holding nothing but noise still peaks near 1.0.
What is stable is the *fraction* of a hit's energy falling in each group. A
lone kick puts almost everything in the low group, so a high-group peak there
is beater-click leak; a kick struck together with a hat puts a real share in
the high group. Selection therefore thresholds the share, not the level.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drum2midi import synth
from drum2midi.features import BANDS, compute_features

HITS = ["kick", "snare", "closed_hat", "open_hat", "crash", "low_tom", "high_tom"]
COMBOS = [("kick", "closed_hat"), ("kick", "snare"), ("snare", "closed_hat"),
          ("kick", "snare", "closed_hat"), ("snare", "crash")]


def group_of(band_name):
    """Which onset group a feature band belongs to (see onset.GROUPS)."""
    lo, hi = BANDS[band_name]
    mid = (lo + hi) / 2.0
    return "low" if mid < 400 else ("mid" if mid < 3000 else "high")


def shares(feat, t):
    """Energy fraction per group at time t (linear power, sums to 1)."""
    per = {"low": 0.0, "mid": 0.0, "high": 0.0}
    for band, _band_range in BANDS.items():
        e = float(feat.band_power[band][feat.frame_of(t)])
        per[group_of(band)] += e * e
    total = sum(per.values())
    if total <= 0:
        return per
    return {k: v / total for k, v in per.items()}


def render(specs):
    y = np.zeros(int(3.0 * synth.SR))
    for t, voice in specs:
        s = synth.VOICE_SYNTH[voice]()
        i0 = int(t * synth.SR)
        y[i0:i0 + len(s)] += s[: len(y) - i0]
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * 0.9
    return y.astype("float32")


def show(label, specs, t=0.5):
    feat = compute_features(render(specs), synth.SR)
    s = shares(feat, t)
    print(f"{label:28s} low={s['low']:.2f} mid={s['mid']:.2f} high={s['high']:.2f}")


def main():
    print("signal                       energy share per group")
    for voice in HITS:
        show(voice, [(0.5, voice)])
    print()
    for combo in COMBOS:
        show("+".join(combo), [(0.5, v) for v in combo])
    print("\nA group yields a voice only if its share clears a floor; the")
    print("loudest group of a hit always yields one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
