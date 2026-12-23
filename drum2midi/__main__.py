"""CLI: drum2midi input.wav -o out.mid [--bpm 120] [--map maps/...json]"""
import argparse
import json
import sys
import os

from .midi_out import default_map_path
from .pipeline import Params, analyze
from .midi_out import analysis_to_midi

def build_parser():
    p = argparse.ArgumentParser(prog="drum2midi",
                                description="Drum stem audio -> MIDI for Addictive Drums 2")
    p.add_argument("input", help="wav/mp3/flac of a drum stem")
    p.add_argument("-o", "--out", default=None, help="output .mid path")
    p.add_argument("--bpm", type=float, default=None,
                   help="track BPM; if omitted it is estimated")
    p.add_argument("--map", dest="map_path", default=None,
                   help="note map JSON (default: Addictive Drums 2)")
    p.add_argument("--grid", type=int, default=4, choices=[2, 4, 8],
                   help="grid resolution per beat: 2=8ths, 4=16ths, 8=32nds")
    p.add_argument("--swing", type=float, default=0.5,
                   help="0.5=straight, 0.6=triplet shuffle for off-beat 8ths")
    p.add_argument("--velocity", choices=["energy", "flat"], default="energy")
    p.add_argument("--min-velocity", type=int, default=35,
                   help="minimum MIDI velocity for an event")
    p.add_argument("--max-soft-velocity", type=int, default=40,
                   help="drop events quieter than this (ghost notes)")
    p.add_argument("--tolerance", type=float, default=0.45,
                   help="drop events farther than this fraction of a grid step")
    p.add_argument("--report", action="store_true", help="print JSON analysis report")
    p.add_argument("--debug-plot", action="store_true",
                   help="show debug plot of waveform, onsets, grid, and events")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    params = Params(bpm=args.bpm, subdivision=args.grid, swing=args.swing,
                    velocity=args.velocity, min_velocity=args.min_velocity,
                    max_soft_velocity=args.max_soft_velocity, tolerance=args.tolerance)
    analysis = analyze(args.input, params=params)
    out = args.out or (args.input.rsplit(".", 1)[0] + ".mid")
    analysis_to_midi(analysis, out, map_path=args.map_path or default_map_path())

    m = analysis.meta
    bpm_msg = f"(detected {m['detected_bpm']:.1f})" \
        if args.bpm is None else "(user-provided)"
    event_filter_msg = ""
    if m['n_events_before_filter'] > m['n_events']:
        event_filter_msg = (f" (filtered {m['n_events_before_filter'] - m['n_events']} "
                            f"soft events < {params.max_soft_velocity})")

    print(f"bpm={analysis.grid.bpm:.1f} {bpm_msg} onsets={m['n_onsets']} "
          f"events={m['n_events']}{event_filter_msg} -> {out}")

    if args.report:
        report = {
            "grid": {"bpm": analysis.grid.bpm, "first_beat": analysis.grid.first_beat},
            "by_voice": {v: len(e) for v, e in analysis.by_voice().items()},
            "events": [
                {"t": round(e.final_time(), 4), "voice": e.voice,
                 "vel": e.velocity, "err_ms": round(e.error_ms, 1)}
                for e in analysis.events
            ],
        }
        json.dump(report, sys.stdout, ensure_ascii=False, indent=1)

    if args.debug_plot:
        # Lazy import matplotlib to avoid dependency if not needed
        import matplotlib.pyplot as plt
        from drum2midi.visualize import plot_analysis
        
        # Re-run analysis to get features, as 'analyze' only returns Analysis object
        # This is a temporary measure, ideally 'analyze' would return features too
        from drum2midi.audio import load_audio
        from drum2midi.features import compute_features
        
        if isinstance(args.input, str):
            x, sr = load_audio(args.input)
        else:
            # This case shouldn't happen with CLI, but for completeness
            x, sr = args.input

        feat = compute_features(x, sr)
        plot_analysis(x, sr, feat, analysis, params)
        plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(main())
