"""Packet-loss concealment and quality measures for 20 ms frames at 16 kHz.

PLC is a simplified pitch-repetition concealer in the spirit of ITU-T G.711
Appendix I: continue the last pitch period, fade out over consecutive losses,
cross-fade back into real audio. Real Opus PLC is better; the same concealer is
used for every policy, so comparisons stay fair.
"""
import wave

import numpy as np

SR = 16000
FRAME = 320  # 20 ms
XFADE = 80   # 5 ms
HIST = 3 * FRAME


def load_wav(path):
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return x.astype(np.float64) / 32768.0


def pitch_period(hist):
    """Best lag in 2.5-15 ms by normalised autocorrelation of the last 20 ms."""
    seg = hist[-FRAME:]
    best, best_c = FRAME // 2, -1.0
    for lag in range(40, 241, 2):
        a, b = seg, hist[-FRAME - lag:-lag]
        den = np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12
        c = np.dot(a, b) / den
        if c > best_c:
            best, best_c = lag, c
    return best


def conceal(hist, n_lost, period=None):
    """Synthesize one frame continuing hist; n_lost = 1 for first lost frame."""
    p = period or pitch_period(hist)
    tail = hist[-p:]
    out = np.resize(tail, FRAME + XFADE)  # cyclic continuation (extra for cross-fade)
    g0 = max(0.0, 1.0 - 0.25 * (n_lost - 1))
    g1 = max(0.0, 1.0 - 0.25 * n_lost)
    return out * np.linspace(g0, g1, FRAME + XFADE), p


def decode(x, received):
    """Rebuild audio given per-frame availability (bool array)."""
    n = min(len(received), len(x) // FRAME)
    y = np.zeros(n * FRAME)
    hist = np.zeros(HIST)
    n_lost, period, carry = 0, None, None
    for i in range(n):
        if received[i]:
            fr = x[i * FRAME:(i + 1) * FRAME].copy()
            if carry is not None:  # fade from concealment back into real audio
                w = np.linspace(0, 1, XFADE)
                fr[:XFADE] = (1 - w) * carry[:XFADE] + w * fr[:XFADE]
            n_lost, period, carry = 0, None, None
        else:
            n_lost += 1
            c, period = conceal(hist, n_lost, period if n_lost > 1 else None)
            fr, carry = c[:FRAME], c[FRAME:]
        y[i * FRAME:(i + 1) * FRAME] = fr
        hist = np.concatenate((hist[FRAME:], fr))
    return y


_WIN = np.hanning(FRAME)


def frame_spectra_db(sig, n):
    f = sig[: n * FRAME].reshape(n, FRAME) * _WIN
    return 10 * np.log10(np.abs(np.fft.rfft(f, 512, axis=1)) ** 2 + 1e-7)


def lsd_per_frame(ref, out, n):
    """Log-spectral distance (dB) per frame: phase-insensitive, not perceptual."""
    d = frame_spectra_db(ref, n) - frame_spectra_db(out, n)
    return np.sqrt(np.mean(d * d, axis=1))


def active_frames(ref, n, floor_db=-45):
    e = 10 * np.log10(np.mean(ref[: n * FRAME].reshape(n, FRAME) ** 2, axis=1) + 1e-12)
    return e > e.max() + floor_db
