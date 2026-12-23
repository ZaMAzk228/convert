"""End-to-end pipeline: audio path -> Analysis -> MIDI."""
from .audio import load_audio
from .classify import classify_all, consolidate, velocities
from .features import compute_features
from .midi_out import analysis_to_midi
from .model import Analysis
from .onset import detect_onsets
from .quantize import quantize
from .tempo import build_grid, estimate_tempo


class Params:
    """Tunable knobs for one conversion run.

    Defaults are the values measured on the synthetic stand (tools/evaluate.py);
    keep them in sync with the detector defaults in onset.py.
    """

    def __init__(self, bpm=None, subdivision=4, threshold_factor=1.30,
                 min_gap_ms=35.0, tolerance=0.45, swing=0.5, velocity="energy",
                 min_velocity=35, max_velocity=120, min_prominence=0.06,
                 voice_share=0.05, max_soft_velocity=None):
        self.bpm = bpm
        self.subdivision = subdivision
        self.threshold_factor = threshold_factor
        self.min_gap_ms = min_gap_ms
        self.tolerance = tolerance
        self.swing = swing
        self.velocity = velocity
        self.min_velocity = min_velocity
        self.max_velocity = max_velocity
        self.min_prominence = min_prominence
        self.voice_share = voice_share
        # Optional: drop hits quieter than this velocity. Off by default,
        # because velocity is relative within a voice, so a floor here removes
        # the softest hits of every part rather than only noise.
        self.max_soft_velocity = max_soft_velocity


def analyze(path_or_audio, sr=None, params=None):
    """Run the full pipeline. Accepts a file path or a (samples, sr) tuple."""
    params = params or Params()
    if isinstance(path_or_audio, str):
        x, sr = load_audio(path_or_audio)
    else:
        x, sr = path_or_audio

    feat = compute_features(x, sr)
    onsets = detect_onsets(
        feat,
        min_gap_ms=params.min_gap_ms,
        threshold_factor=params.threshold_factor,
        min_prominence=params.min_prominence,
        voice_share=params.voice_share,
    )
    grid, step = build_grid(feat, bpm=params.bpm, subdivision=params.subdivision)
    voices = classify_all(onsets)
    onsets, voices = consolidate(onsets, voices, window_ms=params.min_gap_ms)
    vels = velocities(onsets, voices, mode=params.velocity,
                      vmin=params.min_velocity, vmax=params.max_velocity)
    events = quantize(onsets, voices, vels, grid, step,
                      tolerance=params.tolerance, swing=params.swing)

    n_before_filter = len(events)
    if params.max_soft_velocity is not None:
        events = [e for e in events if e.velocity >= params.max_soft_velocity]

    meta = {
        "detected_bpm": estimate_tempo(feat),
        "used_bpm": grid.bpm,
        "n_onsets": len(onsets),
        "n_events": len(events),
        "n_events_before_filter": n_before_filter,
        "duration": float(feat.times[-1]),
    }
    return Analysis(events=events, grid=grid, duration=meta["duration"], meta=meta)


def analyze_to_midi(path, out_midi, map_path=None, params=None):
    analysis = analyze(path, params=params)
    analysis_to_midi(analysis, out_midi, map_path=map_path)
    return analysis
