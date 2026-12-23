"""Data model shared across the pipeline."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Classifier voices. Note numbers live in the map JSON, not here.
VOICES = (
    "kick",
    "snare",
    "closed_hat",
    "open_hat",
    "low_tom",
    "mid_tom",
    "high_tom",
    "crash",
)


@dataclass
class Onset:
    """A detected attack with its spectral snapshot."""
    time: float            # seconds
    strength: float        # ODF value at the peak
    low: float = 0.0       # band energies, log-scaled, normalized 0..1
    low_mid: float = 0.0
    high_mid: float = 0.0
    high: float = 0.0
    centroid: float = 0.0  # spectral centroid, Hz
    flatness: float = 0.0
    flatness_low: float = 0.0   # 0..1 within 30-400 Hz (tonal vs noisy body)
    flatness_high: float = 0.0  # 0..1 within 2.5-11 kHz (noise vs metallic)
    low_peak_hz: float = 0.0   # dominant frequency in 30-350 Hz
    # energy decay ratios measured a bit after the attack
    low_decay: float = 0.0
    high_decay: float = 0.0     # +5..+55ms: closed hat 0.01, open 0.38, crash 0.9
    body_decay: float = 0.0   # sustain of low+low_mid: snare 0.2, kick/tom >0.5
    # which spectral group fired: "low", "mid" or "high"
    group: str = "mid"
    prominence: float = 0.0    # ODF height above the adaptive baseline


@dataclass
class Event:
    onset: Onset
    voice: str
    velocity: int = 100
    time: Optional[float] = None          # raw detected time (== onset.time)
    quantized_time: Optional[float] = None
    position: Optional[float] = None      # in beats, relative to first_beat
    error_ms: float = 0.0                 # offset from grid position

    def final_time(self) -> float:
        return self.quantized_time if self.quantized_time is not None else self.time


@dataclass
class Grid:
    bpm: float
    first_beat: float       # seconds of beat 0
    straightened: bool = False
    period: float = 0.0     # beat period, seconds (filled by factory)

    def __post_init__(self):
        if self.period <= 0:
            self.period = 60.0 / self.bpm

    def position(self, t: float) -> float:
        return (t - self.first_beat) / self.period

    def time(self, position: float) -> float:
        return self.first_beat + position * self.period

    def duration(self, n_beats: float) -> int:
        return int(round(n_beats * self.period / (60.0 / self.bpm) * 480))


@dataclass
class Analysis:
    events: List[Event]
    grid: Grid
    duration: float
    meta: Dict = field(default_factory=dict)

    def by_voice(self) -> Dict[str, List[Event]]:
        out: Dict[str, List[Event]] = {}
        for e in self.events:
            out.setdefault(e.voice, []).append(e)
        return out
