"""MIDI file writing for Addictive Drums 2 (per-voice tracks, channel 10)."""
import json
import os

import mido

TPB = 480  # ticks per beat


def load_map(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    channel = int(data.get("channel", 10))
    notes = {k: int(v) for k, v in data["notes"].items()}
    return channel, notes


def default_map_path():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(here, "maps", "addictive_drum_2.json")


def analysis_to_midi(analysis, out_path, map_path=None, note_len_beats=0.25):
    """Write an Analysis to a type-1 MIDI file. Returns out_path."""
    channel, notes = load_map(map_path or default_map_path())
    grid = analysis.grid
    beat_ticks = TPB

    def tick(t):
        return int(round((t - grid.first_beat) / grid.period * beat_ticks))

    midi = mido.MidiFile(type=1, ticks_per_beat=TPB)

    tempo = mido.MidiTrack()
    tempo.name = "Tempo"
    tempo.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(grid.bpm), time=0))
    midi.tracks.append(tempo)

    by_voice = analysis.by_voice()
    for voice in sorted(by_voice):
        note = notes.get(voice)
        if note is None:
            continue
        track = mido.MidiTrack()
        track.name = voice
        track.append(mido.Message("program_change", program=0, channel=channel, time=0))
        events = sorted(by_voice[voice], key=lambda e: e.final_time())
        last = 0
        for e in events:
            on = max(tick(e.final_time()), 0)
            off = on + max(int(round(note_len_beats * beat_ticks)), 1)
            track.append(mido.Message("note_on", note=note, velocity=int(e.velocity),
                                      channel=channel, time=on - last))
            track.append(mido.Message("note_off", note=note, velocity=0,
                                      channel=channel, time=off - on))
            last = off
        midi.tracks.append(track)

    midi.save(out_path)
    return out_path
