import matplotlib.pyplot as plt
import numpy as np

from .model import VOICES

VOICE_COLORS = {
    "kick": "#CC3311",
    "snare": "#EE7733",
    "closed_hat": "#FFCC33",
    "open_hat": "#FFEE66",
    "low_tom": "#BBBBBB",
    "mid_tom": "#999999",
    "high_tom": "#777777",
    "crash": "#009988",
}

def plot_analysis(x, sr, feat, analysis, params):
    """Generates a debug plot of waveform, onsets, grid, and events."""
    fig, ax = plt.subplots(figsize=(15, 8))
    times = np.arange(len(x)) / sr

    # Plot waveform
    ax.plot(times, x, color='lightgray', alpha=0.8, label='Waveform')

    # Plot onset strength curve
    onset_strength_times = feat.times
    ax.plot(onset_strength_times, feat.flux, color='blue', alpha=0.7, label='Onset Strength')

    # Plot detected onsets (before classification/quantization)
    onset_times = [o.time for o in analysis.meta['initial_onsets']]
    ax.vlines(onset_times, ymin=-0.2, ymax=0.2, color='red', linestyle='--', alpha=0.6,
               label='Detected Onsets (raw)')

    # Plot grid lines
    grid_times = np.arange(analysis.grid.first_beat, times[-1], analysis.grid.period / params.subdivision)
    ax.vlines(grid_times, ymin=-1.0, ymax=1.0, color='gray', linestyle=':', alpha=0.5, label='Grid')

    # Plot classified and quantized events
    for voice, events_by_voice in analysis.by_voice().items():
        event_times = [e.final_time() for e in events_by_voice]
        ax.plot(event_times, np.ones(len(event_times)) * 0.5, 'o',
                color=VOICE_COLORS.get(voice, '#332288'), markersize=8, label=voice)

    ax.set_title(f"Drum2MIDI Analysis - BPM: {analysis.grid.bpm:.1f}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude / Onset Strength")
    ax.set_xlim(0, times[-1])
    ax.set_ylim(-1.1, 1.1) # Adjust y-limits as needed
    ax.legend(loc='upper right')
    plt.tight_layout()

