"""Quality metrics: per-voice detection F1 and grid-offset statistics."""
import numpy as np


def match(detected_times, reference_times, tol_s=0.035):
    """Greedy 1:1 matching of detected to reference times within tolerance.

    Returns (matched_pairs, false_positives, false_negatives).
    """
    det = sorted(detected_times)
    ref = sorted(reference_times)
    used = [False] * len(det)
    pairs = []
    misses = 0
    for r in ref:
        best, best_j = None, -1
        for j, d in enumerate(det):
            if used[j]:
                continue
            if abs(d - r) <= tol_s and (best is None or abs(d - r) < best):
                best, best_j = abs(d - r), j
        if best_j >= 0:
            used[best_j] = True
            pairs.append((det[best_j], r))
        else:
            misses += 1
    fps = len(det) - sum(used)
    return pairs, fps, misses


def prf(detected, reference, tol_s=0.035):
    pairs, fp, fn = match(detected, reference, tol_s)
    tp = len(pairs)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3)}


def offset_stats(pairs):
    """Signed/absolute timing error stats in ms from matched pairs."""
    if not pairs:
        return {}
    d = np.array([(det - ref) * 1000.0 for det, ref in pairs])
    return {
        "median_abs_ms": round(float(np.median(np.abs(d))), 2),
        "p95_abs_ms": round(float(np.percentile(np.abs(d), 95)), 2),
        "mean_signed_ms": round(float(d.mean()), 2),
    }


def per_voice_report(events, reference_by_voice, tol_s=0.035, use_final=True):
    """F1 per voice comparing detected events against ground-truth times."""
    det_by_voice = {}
    for e in events:
        det_by_voice.setdefault(e.voice, []).append(
            e.final_time() if use_final else e.time)
    report = {}
    all_det, all_ref = [], []
    for voice in set(list(det_by_voice) + list(reference_by_voice)):
        det = det_by_voice.get(voice, [])
        ref = reference_by_voice.get(voice, [])
        all_det += det
        all_ref += ref
        report[voice] = prf(det, ref, tol_s)
    report["ALL"] = prf(all_det, all_ref, tol_s)
    return report


def grid_f1(event_times, grid_times, tol_s=0.01):
    """How well detected events land on a reference grid (for synth tests)."""
    return prf(event_times, grid_times, tol_s)
