"""Does the sustain measure still separate hats/cymbals when hits are dense?

    python tools/probe_sustain.py

Sustain is the only cue distinguishing a closed hat from an open one from a
cymbal, and it needs a look-ahead. If the next hit lands inside that window the
cue is contaminated, so this prints the measured values at several densities
instead of guessing a threshold.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drum2midi import synth
from drum2midi.features import compute_features
from drum2midi.onset import detect_onsets

CASES = [
    ("closed sparse", "closed", 1.0),
    ("closed 8th@120", "closed", 0.5),
    ("closed 16th@150", "closed", 0.1),
    ("open sparse", "open", 1.0),
    ("open 8th@120", "open", 0.5),
    ("open 16th@150", "open", 0.1),
    ("crash 8th@120", "crash", 0.5),
    ("crash sparse", "crash", 1.6),
]


def make(kind, gap, count=6):
    y = np.zeros(int((count * gap + 2.0) * synth.SR))
    for i in range(count):
        if kind == "closed":
            s = synth.hat(dur=0.06, open_=False)
        elif kind == "open":
            s = synth.hat(dur=0.5, open_=True)
        else:
            s = synth.crash(dur=1.6)
        i0 = int((0.5 + i * gap) * synth.SR)
        y[i0:i0 + len(s)] += s[: len(y) - i0]
    peak = np.max(np.abs(y))
    return (y / peak * 0.9).astype("float32")


def main():
    print(f"{'case':17s} {'n':>2s} {'high_decay':>26s} {'body_decay':>22s}")
    for label, kind, gap in CASES:
        y = make(kind, gap)
        feat = compute_features(y, synth.SR)
        ons = detect_onsets(feat)
        hd = ", ".join(f"{o.high_decay:.2f}" for o in ons[:5])
        bd = ", ".join(f"{o.body_decay:.2f}" for o in ons[:5])
        print(f"{label:17s} {len(ons):2d} {hd:>26s} {bd:>22s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
