"""Audio loading and short-time Fourier transform helpers."""
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path, target_sr=22050):
    """Read wav/mp3/flac (libsndfile), mix to mono, resample, peak-normalize."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    x = data.mean(axis=1)
    if sr != target_sr:
        from math import gcd
        g = gcd(int(sr), int(target_sr))
        x = resample_poly(x, target_sr // g, sr // g).astype("float32")
        sr = target_sr
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1e-9:
        x = x * (0.99 / peak)
    return np.ascontiguousarray(x, dtype="float32"), sr


def frame_signal(x, n_fft, hop):
    """Frame a 1-D signal; frame i is centered on sample i*hop (librosa style)."""
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad + n_fft), mode="constant")
    n_frames = 1 + (len(xp) - n_fft) // hop
    stride = xp.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(n_frames, n_fft), strides=(stride * hop, stride)
    )
    return np.ascontiguousarray(frames)
