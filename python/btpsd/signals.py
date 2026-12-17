"""Synthetic test signals (all *synthetic*; none is a recording and none is the paper's data).

Every generator returns a float array scaled to a peak of ``peak`` (default
0.9 of full scale) so that it can be quantised directly to a Q1.(wl-1) word.
"""

from __future__ import annotations

import numpy as np

__all__ = ["white", "pink", "ar2_lowpass", "sines_in_noise", "qpc", "eeg_like", "scale_peak", "SIGNALS",
           "cpc", "eeg_cubic", "iid", "emg_like", "EMG_BAND", "eog_like", "EOG_CUTOFF", "cubic_nonlinear", "KURTOSIS",
           "SKEWNESS"]


def scale_peak(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x * (peak / np.max(np.abs(x)))


def white(n: int, seed: int = 0, peak: float = 0.9) -> np.ndarray:
    return scale_peak(np.random.default_rng(seed).standard_normal(n), peak)


def pink(n: int, seed: int = 0, peak: float = 0.9) -> np.ndarray:
    """1/f noise by spectral shaping of white noise."""
    w = np.random.default_rng(seed).standard_normal(n)
    W = np.fft.rfft(w)
    f = np.arange(len(W), dtype=float)
    f[0] = 1.0
    return scale_peak(np.fft.irfft(W / np.sqrt(f), n), peak)


def ar2_lowpass(n: int, seed: int = 0, peak: float = 0.9, pole_r: float = 0.97, pole_w: float = 0.35) -> np.ndarray:
    """Narrow-band AR(2) process (steep spectrum: strong dynamic range)."""
    from scipy import signal

    w = np.random.default_rng(seed).standard_normal(n + 512)
    a = [1.0, -2 * pole_r * np.cos(pole_w), pole_r**2]
    return scale_peak(signal.lfilter([1.0], a, w)[512:], peak)


def sines_in_noise(n: int, freqs=(0.05, 0.12, 0.31), amps=(1.0, 0.5, 0.25), snr_db: float = 20.0,
                   seed: int = 0, peak: float = 0.9) -> np.ndarray:
    """Sum of sinusoids (normalised frequencies, cycles/sample) plus white noise."""
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    s = sum(a * np.cos(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f, a in zip(freqs, amps))
    p = np.mean(s**2)
    noise = rng.standard_normal(n) * np.sqrt(p / 10 ** (snr_db / 10))
    return scale_peak(s + noise, peak)


def qpc(n: int, f1: float = 0.0625, f2: float = 0.203125, coupled: bool = True, snr_db: float = 25.0,
        seed: int = 0, peak: float = 0.9, block: int = 512):
    """Quadratic-phase-coupling test signal (synthetic).

    ``x = cos(2 pi f1 t + p1) + cos(2 pi f2 t + p2) + cos(2 pi (f1+f2) t + p3)`` plus white noise.
    The phases are redrawn independently every ``block`` samples (piecewise constant), so that
    non-overlapping segments of length ``block`` are independent realisations: for ``coupled=True``
    ``p3 = p1 + p2`` (phase-locked), otherwise ``p3`` is independent.  A stationary signal with fixed
    phases would give a bicoherence of 1 in both cases.  Defaults are bin-centred for
    FFT sizes that divide 512.  Returns ``(x, (f1, f2, f1 + f2))``.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    nb = -(-n // block)
    ph = rng.uniform(0, 2 * np.pi, (nb, 3))
    if coupled:
        ph[:, 2] = ph[:, 0] + ph[:, 1]
    P = np.repeat(ph, block, axis=0)[:n]
    s = (np.cos(2 * np.pi * f1 * t + P[:, 0]) + np.cos(2 * np.pi * f2 * t + P[:, 1])
         + np.cos(2 * np.pi * (f1 + f2) * t + P[:, 2]))
    noise = rng.standard_normal(n) * np.sqrt(np.mean(s**2) / 10 ** (snr_db / 10))
    return scale_peak(s + noise, peak), (f1, f2, f1 + f2)


def eeg_like(n: int, fs: float = 256.0, seed: int = 0, peak: float = 0.9) -> np.ndarray:
    """Synthetic EEG-flavoured signal: 1/f background + 10 Hz alpha + 20 Hz beta, sampled at ``fs``."""
    t = np.arange(n) / fs
    bg = pink(n, seed, peak=1.0)
    rng = np.random.default_rng(seed + 1)
    x = bg + 0.6 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28)) + 0.25 * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 6.28))
    return scale_peak(x, peak)


def eeg_coupled(n: int, fs: float = 256.0, seed: int = 0, peak: float = 0.9, block: int = 512, f_alpha: float = 10.0) -> np.ndarray:
    """Synthetic EEG-flavoured signal with harmonic phase coupling: 1/f background + alpha tone + its phase-locked
    second harmonic (``p2 = 2 p1``) + a weaker independent beta tone.

    The alpha phase is redrawn every ``block`` samples (so non-overlapping 512-sample segments are independent
    realisations); within a block the harmonic stays locked, which produces a bispectrum peak at
    ``(f_alpha, f_alpha)`` in bins.  Synthetic, not a recording.
    """
    rng = np.random.default_rng(seed + 7)
    t = np.arange(n) / fs
    nb = -(-n // block)
    p1 = np.repeat(rng.uniform(0, 2 * np.pi, nb), block)[:n]
    p3 = np.repeat(rng.uniform(0, 2 * np.pi, nb), block)[:n]
    x = (pink(n, seed, peak=1.0) + 0.7 * np.cos(2 * np.pi * f_alpha * t + p1) + 0.5 * np.cos(2 * np.pi * 2 * f_alpha * t + 2 * p1)
         + 0.25 * np.cos(2 * np.pi * 1.5 * f_alpha * t + p3))
    return scale_peak(x, peak)


# ---------------------------------------------------------------------------------------------------------------
# fourth-order test signals (used by btpsd.trispectrum; synthetic, none is a recording)
# ---------------------------------------------------------------------------------------------------------------
def cpc(n: int, bins=(56, 40, 20), coupled: bool = True, snr_db: float = 25.0, seed: int = 0, peak: float = 0.9,
        block: int = 512, nfft: int = 512):
    """Cubic-phase-coupling test signal (synthetic).

    ``x = sum_i cos(2 pi f_i t + p_i)``, ``i = 1..3``, plus ``cos(2 pi (f1 + f2 + f3) t + p4)`` and white noise, with
    ``f_i = bins[i] / nfft``.  The phases are redrawn every ``block`` samples; ``coupled=True`` locks
    ``p4 = p1 + p2 + p3``, otherwise ``p4`` is independent.  With the default bins (56, 40, 20 and 116 of 512) no tone
    sits at the sum or difference of two others; the one frequency triad, 20 + 20 = 40, has independent phases.  So no
    phase is locked at second order, the bispectrum has nothing to show and the coupling is visible only at fourth order.  Returns ``(x, (b1, b2, b3, b1 + b2 + b3))`` in bins.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    nb = -(-n // block)
    ph = rng.uniform(0, 2 * np.pi, (nb, 4))
    if coupled:
        ph[:, 3] = ph[:, 0] + ph[:, 1] + ph[:, 2]
    P = np.repeat(ph, block, axis=0)[:n]
    b = tuple(int(v) for v in bins) + (int(sum(bins)),)
    s = sum(np.cos(2 * np.pi * b[i] / nfft * t + P[:, i]) for i in range(4))
    noise = rng.standard_normal(n) * np.sqrt(np.mean(s**2) / 10 ** (snr_db / 10))
    return scale_peak(s + noise, peak), b


def eeg_cubic(n: int, fs: float = 256.0, seed: int = 0, peak: float = 0.9, block: int = 512, f_alpha: float = 10.0) -> np.ndarray:
    """Synthetic EEG-flavoured signal with a cubic harmonic coupling: 1/f background + alpha tone + its phase-locked
    *third* harmonic (``p3 = 3 p1``) + a weaker independent beta tone at 1.5 x alpha.

    The alpha phase is redrawn every ``block`` samples.  An arch-shaped (non-sinusoidal) rhythm carries such odd
    harmonics; the lock shows as a trispectrum peak at ``(f_alpha, f_alpha, f_alpha)`` and, with no second harmonic,
    as nothing in the bispectrum.  Synthetic, not a recording.
    """
    rng = np.random.default_rng(seed + 11)
    t = np.arange(n) / fs
    nb = -(-n // block)
    p1 = np.repeat(rng.uniform(0, 2 * np.pi, nb), block)[:n]
    pb = np.repeat(rng.uniform(0, 2 * np.pi, nb), block)[:n]
    x = (pink(n, seed, peak=1.0) + 0.7 * np.cos(2 * np.pi * f_alpha * t + p1) + 0.35 * np.cos(2 * np.pi * 3 * f_alpha * t + 3 * p1)
         + 0.25 * np.cos(2 * np.pi * 1.5 * f_alpha * t + pb))
    return scale_peak(x, peak)


#: excess kurtosis (fourth cumulant over variance squared) of the i.i.d. distributions of :func:`iid`
KURTOSIS = {"gaussian": 0.0, "laplace": 3.0, "uniform": -1.2, "exponential": 6.0}
#: skewness (third cumulant over variance^1.5) of the same distributions
SKEWNESS = {"gaussian": 0.0, "laplace": 0.0, "uniform": 0.0, "exponential": 2.0}


def iid(n: int, dist: str = "laplace", seed: int = 0, sigma: float = 0.12) -> np.ndarray:
    """Independent, identically distributed noise with zero mean and standard deviation ``sigma`` (no peak scaling,
    so the cumulants are known: c2 = sigma^2, c4 = KURTOSIS[dist] * sigma^4)."""
    rng = np.random.default_rng(seed)
    if dist == "gaussian":
        w = rng.standard_normal(n)
    elif dist == "laplace":
        w = rng.laplace(0.0, 1.0 / np.sqrt(2.0), n)
    elif dist == "uniform":
        w = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), n)
    elif dist == "exponential":
        w = rng.exponential(1.0, n) - 1.0
    else:
        raise ValueError(f"unknown distribution {dist!r}")
    return sigma * w


#: pass band of :func:`emg_like`, Hz (sampling rate 1 024 Hz)
EMG_BAND = (20.0, 180.0)


def emg_like(n: int, seed: int = 0, sigma: float = 0.1, fs: float = 1024.0, band=EMG_BAND, order: int = 2,
             dist: str = "laplace"):
    """Synthetic EMG-flavoured signal: i.i.d. Laplacian noise through a Butterworth band-pass (a *linear*
    non-Gaussian process).  Symmetric, so its bispectrum is zero; heavy-tailed, so its trispectrum is not.

    Returns ``(x, (b, a))``: the record and the filter, so that the true trispectrum
    ``c4_w H(f1) H(f2) H(f3) H*(f1 + f2 + f3)`` can be evaluated (see :func:`btpsd.trispectrum.trispectrum_linear`).
    """
    from scipy import signal

    b, a = signal.butter(order, [band[0] / (fs / 2), band[1] / (fs / 2)], btype="bandpass")
    w = iid(n + 2048, dist, seed=seed, sigma=1.0)
    x = signal.lfilter(b, a, w)[2048:]
    return sigma * x, (b, a)


#: corner of the low-pass of :func:`eog_like`, Hz (sampling rate 256 Hz)
EOG_CUTOFF = 12.0


def eog_like(n: int, seed: int = 0, sigma: float = 0.1, fs: float = 256.0, cutoff: float = EOG_CUTOFF, order: int = 2):
    """Synthetic EOG-flavoured signal: centred exponential (one-sided, skewed) i.i.d. noise through a Butterworth
    low-pass (a *linear* non-Gaussian process whose bispectrum is ``c3_w H(f1) H(f2) H*(f1 + f2)`` and whose
    trispectrum is ``c4_w H(f1) H(f2) H(f3) H*(f1 + f2 + f3)``).  Returns ``(x, (b, a))``.  Synthetic."""
    from scipy import signal

    b, a = signal.butter(order, cutoff / (fs / 2))
    w = iid(n + 2048, "exponential", seed=seed, sigma=1.0)
    return sigma * signal.lfilter(b, a, w)[2048:], (b, a)


def cubic_nonlinear(n: int, seed: int = 0, a3: float = 0.6, sigma: float = 0.1, fs: float = 1024.0, band=EMG_BAND,
                    order: int = 2) -> np.ndarray:
    """A Gaussian band-pass process ``z`` through the memoryless cubic ``y = z + a3 z^3 / var(z)``: non-Gaussian and
    *non-linear*, so its normalised trispectrum is not constant (compare :func:`emg_like`).  Synthetic."""
    from scipy import signal

    b, a = signal.butter(order, [band[0] / (fs / 2), band[1] / (fs / 2)], btype="bandpass")
    z = signal.lfilter(b, a, np.random.default_rng(seed).standard_normal(n + 2048))[2048:]
    z = z / z.std()
    y = z + a3 * z**3
    return sigma * y / y.std()


SIGNALS = {
    "white": white,
    "pink": pink,
    "ar2": ar2_lowpass,
    "sines": sines_in_noise,
    "eeg_like": eeg_like,
    "eeg_coupled": eeg_coupled,
}
