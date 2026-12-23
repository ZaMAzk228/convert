"""Spectral features for onset detection and per-voice classification.

Everything is derived from one STFT so timings across features agree exactly.
"""
import numpy as np

from .audio import frame_signal

# Analysis constants. sr=22050 keeps the top ~11 kHz which is plenty for drums.
N_FFT = 2048
HOP = 256
FMIN, FMAX = 30.0, 11000.0

# Frequency bands used to separate drum voices (Hz).
BANDS = {
    "low": (30.0, 120.0),       # kick body, floor tom
    "low_mid": (120.0, 400.0),  # snare body, rack toms
    "high_mid": (400.0, 3000.0),  # snare rattle, attack
    "high": (3000.0, 11000.0),  # hats, cymbals, stick click
}


class Features:
    """Container for a computed feature set with frame<->second helpers."""

    def __init__(self, sr, hop, times, bands, flux, centroid, flatness, rms):
        self.sr = sr
        self.hop = hop
        self.times = times          # (n_frames,) frame centers in seconds
        self.bands = bands          # dict name -> (n_frames,) log-energy
        # dict name -> (n_frames,) linear band amplitude, kept because shares
        # of a hit's energy must be computed on linear values, not on the
        # log-scaled per-band maxima in `bands`.
        self.band_power = {}
        self.flux = flux            # (n_frames,) onset strength
        self.centroid = centroid    # (n_frames,) Hz
        self.flatness = flatness    # (n_frames,) 0..1, full range
        self.rms = rms              # (n_frames,) broadband log-energy
        # filled in by compute_features
        self.flatness_high = np.zeros(len(times))
        self.flatness_low = np.zeros(len(times))
        self.low_peak_hz = np.zeros(len(times))
        self.band_flux = np.zeros((0, len(times)))
        self.env_fast = np.zeros(len(times))
        self.env_lo = np.zeros(len(times))
        self.env_hi = np.zeros(len(times))

    @property
    def n_frames(self):
        return len(self.times)

    def frame_of(self, t):
        return int(np.clip(np.searchsorted(self.times, t), 0, self.n_frames - 1))

    def indices(self, ts):
        """Frame indices for an array of times (nearest frame, clipped)."""
        idx = np.searchsorted(self.times, np.asarray(ts))
        idx = np.clip(idx, 1, self.n_frames - 1)
        before, after = self.times[idx - 1], self.times[idx]
        take_before = np.abs(ts - before) <= np.abs(after - ts)
        return np.where(take_before, idx - 1, idx)

    def at(self, arr, t):
        return float(arr[self.frame_of(t)])

    def band_at(self, name, t):
        return float(self.bands[name][self.frame_of(t)])


def _hz_to_bins(freqs, lo, hi):
    return (freqs >= lo) & (freqs < hi)


def _normalize(x, floor=1e-12):
    m = np.max(x)
    return x / (m + floor) if m > floor else x


def compute_features(x, sr, n_fft=N_FFT, hop=HOP):
    """Full feature extraction from a mono signal."""
    frames = frame_signal(x, n_fft, hop)
    window = np.hanning(n_fft).astype("float32")
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) + 1e-9  # (n_frames, n_bins)
    power = spec ** 2

    n_frames = spec.shape[0]
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # Per-band log energy (amplitude), normalized per band to 0..1.
    bands = {}
    band_power = {}
    for name, (lo, hi) in BANDS.items():
        mask = _hz_to_bins(freqs, lo, hi)
        e = np.sqrt(power[:, mask].sum(axis=1))
        bands[name] = _normalize(np.log1p(e))
        band_power[name] = e

    # Onset strength: multi-band half-rectified spectral flux.
    # Each band is normalized by its own level before the bands are combined,
    # otherwise a loud kick/snare raises the whole envelope and quiet hats
    # fall below the detection threshold. Taking the max across bands keeps a
    # hat-only transient as visible as a kick-only one.
    odf, band_flux = _multiband_flux(power, freqs)

    # Spectral centroid and flatness over the full range.
    full = _hz_to_bins(freqs, FMIN, FMAX)
    p = power[:, full]
    f = freqs[full]
    total = p.sum(axis=1) + 1e-9
    centroid = (p * f).sum(axis=1) / total
    geo = np.exp(np.log(p + 1e-12).mean(axis=1))
    ari = p.mean(axis=1) + 1e-12
    flatness = geo / ari

    rms = _normalize(np.log1p(np.sqrt(power[:, full].sum(axis=1))))

    # Flatness per band group (diagnostics; band-limited noise reads as tonal
    # on a global measure, which is why the classifier uses centroid instead).
    hi_mask = _hz_to_bins(freqs, 2500.0, min(11000.0, sr / 2 - 1))
    lo_mask = _hz_to_bins(freqs, 30.0, 400.0)
    flatness_high = _flatness(power[:, hi_mask])
    flatness_low = _flatness(power[:, lo_mask])

    times = (np.arange(n_frames) * hop) / float(sr)

    feats = Features(sr, hop, times, bands, odf, centroid, flatness, rms)
    feats.band_power = band_power
    feats.flatness_high = flatness_high
    feats.flatness_low = flatness_low
    feats.low_peak_hz = _low_pitch(x, sr, hop, n_frames)
    feats.band_flux = band_flux
    feats.env_fast = _fast_envelope(x, n_frames, hop, sr)
    feats.env_lo, feats.env_hi = _band_envelopes(x, sr, n_frames, hop)
    return feats


def _block_mean_abs(seg, sr, hop, n_frames, band, btype):
    """Rectified, band-limited envelope averaged per hop block.

    Deliberately not an STFT quantity: a centered transform spreads a decay
    over its whole window, so any sustain measurement beyond ~half a window
    reads the *next* hit instead of the tail of the current one.
    """
    from scipy.signal import butter, sosfilt

    nyq = sr / 2.0
    if btype == "band":
        sos = butter(4, np.asarray(band, dtype=float) / nyq, btype="band", output="sos")
    else:
        sos = butter(4, float(np.mean(band)) / nyq, btype=btype, output="sos")
    xf = sosfilt(sos, seg)
    return _fast_envelope(np.abs(xf), n_frames, hop, sr, smooth_ms=2.0)

def _band_envelopes(x, sr, n_frames, hop):
    """Fast low-pass and high-pass envelopes for sustain measurements."""
    return (_block_mean_abs(x, sr, hop, n_frames, (20.0, 160.0), "band"),
            _block_mean_abs(x, sr, hop, n_frames, (3500.0, min(11000.0, sr / 2 - 100)), "band"))


def _fast_envelope(x, n_frames, hop, sr, smooth_ms=4.0):
    """Short-time energy per hop, without STFT window smearing.

    Used for attack timing: a centered STFT window spreads an instantaneous
    attack over ~one window length, which biases onset times by tens of ms.
    """
    n = len(x)
    idx = np.arange(n_frames) * hop
    start = np.clip(idx, 0, n)
    end = np.clip(idx + hop, 0, n)
    csum = np.concatenate([[0.0], np.cumsum(np.abs(x.astype("float64")))])
    env = (csum[end] - csum[start]) / np.maximum(end - start, 1)
    k = max(1, int(round(smooth_ms / 1000.0 * sr / hop)))
    if k > 1:
        env = np.convolve(env, np.ones(k) / k, mode="same")
    return env


# Log-spaced groups for the onset detector: low drums, snare region, hats.
FLUX_BANDS = 9


def _multiband_flux(power, freqs, n_bands=FLUX_BANDS, fmin=FMIN, fmax=FMAX):
    """Per-band spectral flux, each normalized, combined with a max."""
    nyq = float(freqs[-1])
    edges = np.geomspace(fmin, min(fmax, nyq), n_bands + 1)
    fluxes = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = _hz_to_bins(freqs, lo, hi)
        if mask.sum() == 0:
            continue
        e = np.sqrt(power[:, mask].sum(axis=1))
        loge = np.log1p(e)
        d = np.clip(np.diff(loge, axis=0, prepend=loge[:1]), 0, None)
        ref = np.percentile(d, 99) if d.max() > 0 else 1.0
        fluxes.append(d / (ref + 1e-12))
    if not fluxes:
        return np.zeros(power.shape[0]), np.zeros((0, power.shape[0]))
    stacked = np.stack(fluxes)
    return stacked.max(axis=0), stacked


def _flatness(p, eps=1e-12):
    geo = np.exp(np.log(p + eps).mean(axis=1))
    return geo / (p.mean(axis=1) + eps)


def _low_pitch(x, sr, hop, n_frames, win=1024, n_fft=4096, lo=35.0, hi=350.0):
    """Dominant low-band frequency per frame, with finer frequency resolution.

    A kick sits at 40-80 Hz and toms at 90-200 Hz, which is a small gap at
    these frequencies, so the pitch pass uses zero padding (bin ~5.4 Hz) and
    parabolic peak interpolation. Callers sample it a few tens of ms after the
    attack, where the pitch has settled and the transient click is gone.
    """
    frames = frame_signal(x, win, hop)
    if frames.shape[0] < n_frames:  # safety for very short inputs
        frames = np.pad(frames, ((0, n_frames - frames.shape[0]), (0, 0)))
    frames = frames[:n_frames]
    spec = np.abs(np.fft.rfft(frames * np.hanning(win), n=n_fft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = (freqs >= lo) & (freqs <= hi)
    band = spec[:, mask]
    bf = freqs[mask]
    if band.shape[1] < 3:
        return np.zeros(n_frames)
    k = np.clip(np.argmax(band, axis=1), 1, band.shape[1] - 2)
    # parabolic interpolation on log-magnitude for sub-bin accuracy
    rows = np.arange(band.shape[0])
    a = np.log(band[rows, k - 1] + 1e-12)
    b = np.log(band[rows, k] + 1e-12)
    c = np.log(band[rows, k + 1] + 1e-12)
    denom = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = 0.5 * (a - c) / denom
    shift = np.where(np.isfinite(shift) & (np.abs(denom) > 1e-9), shift, 0.0)
    return np.interp(k + np.clip(shift, -1.0, 1.0), np.arange(len(bf)), bf)
