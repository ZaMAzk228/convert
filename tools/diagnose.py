"""Where do the missing notes come from: detection, voice selection, or class?

    python tools/diagnose.py --pattern metal --bpm 120 --bars 1

For every ground-truth hit it prints the strongest raw candidate of each
spectral group nearby, with the numbers the selector actually looks at:
normalized ODF level, prominence and the hit's energy share. That distinguishes
"the group never fired" from "it fired but was filtered" from "it survived but
was classified as the wrong voice", which all need different fixes.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drum2midi import synth
from drum2midi.classify import classify_all, consolidate
from drum2midi.features import BANDS, compute_features
from drum2midi.onset import GROUPS, detect_onsets, _pick_peaks


def group_of(band_name):
    lo, hi = BANDS[band_name]
    mid = (lo + hi) / 2.0
    return "low" if mid < 400 else ("mid" if mid < 3000 else "high")


def shares(feat, t):
    """Energy fraction per group at time t (linear power, sums to 1)."""
    per = {"low": 0.0, "mid": 0.0, "high": 0.0}
    for band, _range in BANDS.items():
        e = float(feat.band_power[band][feat.frame_of(t)])
        per[group_of(band)] += e * e
    total = sum(per.values())
    return {k: v / total for k, v in per.items()} if total > 0 else per


def group_env(feat, name):
    """The per-group ODF the detector peaks on."""
    for gname, a, b in GROUPS:
        if gname == name:
            return feat.band_flux[a:b].max(axis=0)
    raise KeyError(name)


def raw_peaks(feat, threshold_factor=1.30, min_prominence=0.06, min_gap_ms=35.0):
    """Per-group peak list as the detector sees it, before voice selection."""
    hop_s = feat.hop / feat.sr
    return {name: _pick_peaks(group_env(feat, name), hop_s, threshold_factor,
                              200.0, min_prominence, min_gap_ms)
            for name, _a, _b in GROUPS}


def nearest(feat, peaks, t, tol):
    """(frame, prominence, |dt|) of the closest peak, or None outside tol."""
    if not peaks:
        return None
    i, prom = min(peaks, key=lambda p: abs(feat.times[p[0]] - t))
    dt = abs(float(feat.times[i]) - t)
    return (i, prom, dt) if dt <= tol else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="metal")
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--bars", type=int, default=1)
    ap.add_argument("--tol", type=float, default=0.035)
    args = ap.parse_args()

    x, sr, truth = synth.render(args.pattern, bpm=args.bpm, bars=args.bars, seed=3)
    feat = compute_features(x, sr)
    ons = detect_onsets(feat)
    voices = classify_all(ons)
    kept_on, kept_voice = consolidate(ons, voices, window_ms=35.0)
    peaks = raw_peaks(feat)

    print(f"pattern={args.pattern} bpm={args.bpm} raw_group_peaks="
          + " ".join(f"{k}:{len(v)}" for k, v in peaks.items())
          + f" onsets={len(ons)} kept={len(kept_on)}")

    used = set()
    stats = {"ok": 0, "filtered": 0, "undetected": 0, "wrong": 0}
    for t, want in sorted((t, v) for v, ts in truth.items() for t in ts):
        kept_hit = [i for i, o in enumerate(kept_on)
                    if abs(o.time - t) <= args.tol and kept_voice[i] == want]
        if kept_hit:
            used.update(kept_hit)
            stats["ok"] += 1
            continue

        near = [(i, o) for i, o in enumerate(ons) if abs(o.time - t) <= args.tol]
        found = {g: nearest(feat, peaks[g], t, args.tol) for g in ("low", "mid", "high")}
        share = shares(feat, t)
        detail = " ".join(
            f"{g}={'-' if found[g] is None else format(found[g][0], 'd')}"
            f"/lv={0.0 if found[g] is None else float(group_env(feat, g)[found[g][0]]):.2f}"
            f"/sh={share[g]:.2f}" for g in ("low", "mid", "high"))

        if near:
            stats["wrong"] += 1
            got = ", ".join(f"{voices[i]}({ons[i].group})" for i, _o in near)
            print(f"  WRONG     t={t:6.3f} want={want:11s} got={got}")
        elif any(found.values()):
            stats["filtered"] += 1
            print(f"  FILTERED  t={t:6.3f} want={want:11s} {detail}")
        else:
            stats["undetected"] += 1
            print(f"  UNDETECT  t={t:6.3f} want={want:11s} {detail}")

    fp = [(kept_on[i].time, kept_voice[i]) for i in range(len(kept_on)) if i not in used]
    print(f"\nmatched={stats['ok']} wrong_voice={stats['wrong']} "
          f"filtered={stats['filtered']} undetected={stats['undetected']} "
          f"false_pos={len(fp)}")
    for t, v in fp:
        share = shares(feat, t)
        print(f"  FALSE     t={t:6.3f} {v:11s} "
              + " ".join(f"{g}:{share[g]:.2f}" for g in ("low", "mid", "high")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
