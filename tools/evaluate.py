"""Evaluate the pipeline against synthetic ground truth.

    python tools/evaluate.py [--patterns rock,funk,metal] [--bpms 90,120,150]

Prints per-pattern per-voice precision/recall/F1 plus grid-offset stats, so
any parameter change shows up as a number instead of a vibe.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drum2midi import synth
from drum2midi.metrics import match, offset_stats, per_voice_report
from drum2midi.pipeline import Params, analyze


def run(pattern, bpm, bars, jitter, seed, params, verbose):
    x, sr, truth = synth.render(pattern, bpm=bpm, bars=bars,
                                jitter_ms=jitter, seed=seed)
    analysis = analyze((x, sr), params=params)
    gt_all = sorted(t for ts in truth.values() for t in ts)
    pairs, fp, fn = match([e.time for e in analysis.events], gt_all)
    rep = per_voice_report(analysis.events, truth)
    overall = rep["ALL"]
    line = (f"{pattern:6s} {bpm:5.0f}  bpm={analysis.grid.bpm:5.1f}  "
            f"ev={len(analysis.events):3d}/{len(gt_all):3d}  "
            f"P={overall['precision']:.2f} R={overall['recall']:.2f} "
            f"F1={overall['f1']:.2f}  "
            f"off={offset_stats(pairs)}")
    print(line)
    weak = {k: v for k, v in rep.items() if k != "ALL" and v["f1"] < 0.95}
    if weak:
        print("       weak: " + ", ".join(
            f"{k} F1={v['f1']:.2f} (tp{v['tp']} fp{v['fp']} fn{v['fn']})"
            for k, v in sorted(weak.items())))
        if verbose:
            for k, v in sorted(weak.items()):
                print(f"       {k}: gt={[round(t,3) for t in truth.get(k, [])]}")
    return overall["f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", default="rock,funk,metal")
    ap.add_argument("--bpms", default="90,120,150")
    ap.add_argument("--bars", type=int, default=4)
    ap.add_argument("--jitter", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bpm-mode", choices=["given", "auto"], default="given")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    scores = []
    for pattern in args.patterns.split(","):
        for bpm in [float(b) for b in args.bpms.split(",")]:
            p = Params(bpm=None if args.bpm_mode == "auto" else bpm)
            scores.append(run(pattern, bpm, args.bars, args.jitter,
                              args.seed, p, args.verbose))
    print(f"\nmean F1 = {sum(scores)/len(scores):.3f}  min F1 = {min(scores):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def gay(x,y):
    return a,bars