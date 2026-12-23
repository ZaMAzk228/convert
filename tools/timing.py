"""Measure attack-time accuracy of the onset detector on isolated hits.

    python tools/timing.py

Renders single hits at known times, spaced far apart so nothing overlaps, and
reports the signed error distribution. A systematic offset here is a bug, not
musical feel, and it is the first thing to fix because every downstream metric
inherits it.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drum2midi import synth
from drum2midi.features import compute_features
from drum2midi.onset import detect_onsets

VOICES = ["kick", "snare", "closed_hat", "open_hat", "low_tom", "mid_tom",
          "high_tom", "crash"]


def build(voice, times, sr):
    y = np.zeros(int((times[-1] + 2.0) * sr))
    for t in times:
        s = synth.VOICE_SYNTH[voice]()
        i0 = int(t * sr)
        y[i0:i0 + len(s)] += s[: len(y) - i0]
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * 0.9
    return y.astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spacing", type=float, default=1.5)
    ap.add_argument("--count", type=int, default=6)
    args = ap.parse_args()

    all_err = []
    print(f"{'voice':11s} {'n':>3s} {'med_ms':>8s} {'mean_ms':>8s} {'p95_ms':>8s}")
    for voice in VOICES:
        times = [0.4 + i * args.spacing for i in range(args.count)]
        y = build(voice, times, synth.SR)
        feat = compute_features(y, synth.SR)
        ons = detect_onsets(feat)
        if len(ons) != len(times):
            print(f"{voice:11s} detected {len(ons)} of {len(times)}")
        errs = []
        for t in times:
            if not ons:
                continue
            o = min(ons, key=lambda x: abs(x.time - t))
            if abs(o.time - t) < 0.20:
                errs.append((o.time - t) * 1000.0)
        if not errs:
            print(f"{voice:11s}   0    --       --        --")
            continue
        e = np.array(errs)
        all_err += list(e)
        print(f"{voice:11s} {len(e):3d} {np.median(e):8.2f} {e.mean():8.2f} "
              f"{np.percentile(np.abs(e), 95):8.2f}")
    e = np.array(all_err)
    print(f"\nOVERALL  n={len(e)}  median={np.median(e):.2f}ms  "
          f"mean={e.mean():.2f}ms  median_abs={np.median(np.abs(e)):.2f}ms  "
          f"max_abs={np.abs(e).max():.2f}ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
