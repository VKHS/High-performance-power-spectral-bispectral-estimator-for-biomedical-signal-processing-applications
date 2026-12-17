"""Trispectrum (fourth-order cumulant spectrum): symmetries and principal domain, direct and indirect estimators,
tricoherence, the trispectrum of a linear process, and a bit-accurate direct estimator on the radix-8 memory FFT.

The trispectrum is not part of the paper; this module extends the paper's PSD (second order) and bispectrum (third
order) by one order, in the same arithmetic.  Definitions, on an ``N``-point DFT grid with ``k4 = k1 + k2 + k3`` (mod N)::

    c4(t1, t2, t3) = E[x(n) x(n+t1) x(n+t2) x(n+t3)]
                     - c2(t1) c2(t3 - t2) - c2(t2) c2(t3 - t1) - c2(t3) c2(t2 - t1)          (zero-mean x)
    T(f1, f2, f3)  = sum_{t1, t2, t3} c4(t1, t2, t3) exp(-j 2 pi (f1 t1 + f2 t2 + f3 t3))

    direct     T(k1, k2, k3) = cum_s[X1, X2, X3, X4*] / sum_n w(n)^4,      X_i = X_s(k_i), X4 = X_s(k4)
               cum = m4 - m12 m34 - m13 m24 - m14 m23,   m4 = <X1 X2 X3 X4*>,  m12 = <X1 X2>,  m34 = <X3 X4*>, ...
               (<.> = average over the segments s; the three pair products remove the Gaussian part)
    tricoherence   t2(k1, k2, k3) = |sum_s X1 X2 X3 X4*|^2 / (sum_s |X1 X2 X3|^2  sum_s |X4|^2)     in [0, 1]
    normalised     |T|^2 / (S1 S2 S3 S4),   S = PSD (density, same window)

With the window's fourth power in the denominator, the direct estimate of i.i.d. noise is flat at its fourth cumulant
``c4(0, 0, 0) = E[x^4] - 3 sigma^4`` for every window.  For a linear process ``x = h * w`` driven by i.i.d. ``w``,
``T = c4_w H(f1) H(f2) H(f3) H*(f1 + f2 + f3)`` and the normalised trispectrum is the constant ``gamma4^2`` (the
squared excess kurtosis of ``w``).

Symmetry.  For a real signal ``T`` is invariant under the 24 permutations of ``(k1, k2, k3, -k4)`` and conjugated by
``k -> -k``: a group of 48.  The inner principal domain ``k1 >= k2 >= |k3|, k1 + k2 + k3 <= N/2`` holds one point of
every orbit whose four frequencies sum to zero without wrapping (about N^3/72 points); the orbits where the fourth
frequency wraps past N/2 (about N^3/144) are zero for a stationary record sampled above its Nyquist rate.
:func:`inner_domain`, :func:`symmetry_images`, :func:`orbit_count` and :func:`inner_uniqueness` compute and check this.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import gcd

import numpy as np

from .cordic import PAPER_TOL, default_rom
from .fixedpoint import rshift, saturate
from .r8fft import r8fft_fixed, to_fixed
from .reference import frame_signal, get_window
from .windows import spectral_kernel

__all__ = [
    "inner_domain",
    "inner_count",
    "symmetry_images",
    "group_matrices",
    "orbit_count",
    "bispectrum_orbit_count",
    "bispectrum_inner_count",
    "inner_uniqueness",
    "segment_dfts",
    "cumulant_terms",
    "trispectrum_direct",
    "tricoherence",
    "normalised_trispectrum",
    "psd_density",
    "fourth_order_cumulant",
    "trispectrum_indirect",
    "trispectrum_linear",
    "TrispecConfig",
    "trispectrum_fixed",
    "trispectrum_fixed_to_float",
    "slice_points",
    "diagonal_points",
]


# ---------------------------------------------------------------------------------------------------------------
# symmetry group and principal domain
# ---------------------------------------------------------------------------------------------------------------
def inner_domain(n: int, f_max: int | None = None) -> np.ndarray:
    """Points ``(k1, k2, k3)`` of the inner principal domain, as an ``(P, 3)`` int array in lexicographic order.

    ``k1 >= k2 >= |k3|`` and ``k1 + k2 + k3 <= n // 2``; with ``f_max``, also ``k1 < f_max``.  ``k3`` may be negative.
    """
    half = n // 2
    top = half if f_max is None else min(half, f_max - 1)
    out = []
    for k1 in range(top + 1):
        k2 = np.arange(k1 + 1)
        for kk2 in k2:
            hi = min(int(kk2), half - k1 - int(kk2))
            if hi < -int(kk2):
                continue
            k3 = np.arange(-int(kk2), hi + 1)
            blk = np.empty((len(k3), 3), dtype=np.int64)
            blk[:, 0] = k1
            blk[:, 1] = kk2
            blk[:, 2] = k3
            out.append(blk)
    return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.int64)


def inner_count(n: int, f_max: int | None = None) -> int:
    """Number of points of :func:`inner_domain` (closed-form loop, no arrays)."""
    half = n // 2
    top = half if f_max is None else min(half, f_max - 1)
    tot = 0
    for k1 in range(top + 1):
        for k2 in range(k1 + 1):
            hi = min(k2, half - k1 - k2)
            if hi >= -k2:
                tot += hi + k2 + 1
    return tot


def group_matrices() -> list[tuple[np.ndarray, bool]]:
    """The 48 elements of the symmetry group as ``(A, conj)``: ``k' = A k`` (mod n), ``conj`` when T is conjugated.

    ``A = s P E`` with ``E`` the map ``k -> (k1, k2, k3, -(k1 + k2 + k3))``, ``P`` one of the 24 selections of three of
    the four entries in some order, and ``s = +1`` or ``-1`` (the sign change conjugates the trispectrum of a real signal).
    """
    E = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]], dtype=np.int64)
    out = []
    for s in (1, -1):
        for p in permutations(range(4)):
            out.append((s * E[list(p[:3])], s == -1))
    return out


def symmetry_images(k, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Images of points ``k`` (``(..., 3)``) under the 48 group elements: ``(images (48, ..., 3) mod n, conj (48,))``."""
    k = np.asarray(k, dtype=np.int64)
    imgs, conj = [], []
    for A, c in group_matrices():
        imgs.append(np.einsum("ij,...j->...i", A, k) % n)
        conj.append(c)
    return np.stack(imgs), np.array(conj)


def _kernel_size(M: np.ndarray, n: int) -> int:
    """Number of solutions of ``M k = 0 (mod n)`` for an integer square matrix (Smith normal form)."""
    A = [list(map(int, row)) for row in M]
    r = len(A)
    c = len(A[0])
    diag = []
    t = 0
    while t < min(r, c):
        # pivot: smallest non-zero entry in the remaining block
        piv = None
        for i in range(t, r):
            for j in range(t, c):
                if A[i][j] != 0 and (piv is None or abs(A[i][j]) < abs(A[piv[0]][piv[1]])):
                    piv = (i, j)
        if piv is None:
            break
        i, j = piv
        A[t], A[i] = A[i], A[t]
        for row in A:
            row[t], row[j] = row[j], row[t]
        done = False
        while not done:
            done = True
            for i in range(t + 1, r):  # clear the column
                q = A[i][t] // A[t][t]
                if q:
                    A[i] = [a - q * b for a, b in zip(A[i], A[t])]
                if A[i][t] != 0:
                    A[t], A[i] = A[i], A[t]
                    done = False
            for j in range(t + 1, c):  # clear the row
                q = A[t][j] // A[t][t]
                if q:
                    for row in A:
                        row[j] -= q * row[t]
                if A[t][j] != 0:
                    for row in A:
                        row[t], row[j] = row[j], row[t]
                    done = False
            if done:  # the pivot must divide the rest of the block
                for i in range(t + 1, r):
                    for j in range(t + 1, c):
                        if A[i][j] % A[t][t] != 0:
                            A[t] = [a + b for a, b in zip(A[t], A[i])]
                            done = False
                            break
                    if not done:
                        break
        diag.append(abs(A[t][t]))
        t += 1
    diag += [0] * (c - len(diag))
    size = 1
    for d in diag:
        size *= n if d == 0 else gcd(d, n)
    return size


def orbit_count(n: int) -> int:
    """Exact number of orbits of the 48-element group on the ``n^3`` grid (Burnside: mean number of fixed points)."""
    I3 = np.eye(3, dtype=np.int64)
    fixed = sum(_kernel_size(A - I3, n) for A, _ in group_matrices())
    assert fixed % 48 == 0
    return fixed // 48


def bispectrum_orbit_count(n: int) -> int:
    """Exact number of orbits of the 12-element bispectrum group (permutations of (k1, k2, -k3), sign) on ``n^2``."""
    E = np.array([[1, 0], [0, 1], [-1, -1]], dtype=np.int64)
    I2 = np.eye(2, dtype=np.int64)
    fixed = 0
    for s in (1, -1):
        for p in permutations(range(3)):
            fixed += _kernel_size(s * E[list(p[:2])] - I2, n)
    assert fixed % 12 == 0
    return fixed // 12


def bispectrum_inner_count(n: int) -> int:
    """Points of the bispectrum's inner triangle ``0 <= k2 <= k1, k1 + k2 <= n/2``."""
    half = n // 2
    return sum(min(k1, half - k1) + 1 for k1 in range(half + 1) if half - k1 >= 0)


def inner_uniqueness(n: int, chunk: int = 200_000) -> dict:
    """Check that no orbit has two points in the inner domain: every image of an inner point that is again inner must
    be the point itself.  Returns ``{"points": P, "clashes": number of (point, image) pairs that break it}``."""
    pts = inner_domain(n)
    half = n // 2
    clashes = 0
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk]
        imgs, _ = symmetry_images(p, n)
        sig = np.where(imgs > half, imgs - n, imgs)  # signed representatives in (-n/2, n/2]
        a, b, c = sig[..., 0], sig[..., 1], sig[..., 2]
        inner = (a >= b) & (b >= np.abs(c)) & (a + b + c <= half) & (a + b + c >= 0)
        same = (imgs == (p % n)[None]).all(axis=-1)
        clashes += int((inner & ~same).sum())
    return {"points": int(len(pts)), "clashes": clashes}


def slice_points(f3: int, f_max: int) -> np.ndarray:
    """All ``(k1, k2, f3)`` with ``0 <= k1, k2 < f_max`` (a full 2-D slice, not reduced by the symmetry)."""
    g1, g2 = np.meshgrid(np.arange(f_max), np.arange(f_max), indexing="ij")
    return np.stack([g1.ravel(), g2.ravel(), np.full(g1.size, f3)], axis=1).astype(np.int64)


def diagonal_points(f_max: int) -> np.ndarray:
    """The plane ``k1 = k2 = f``, ``k3 = g`` for ``0 <= f, g < f_max`` (the slice through the cubic-harmonic line)."""
    g1, g3 = np.meshgrid(np.arange(f_max), np.arange(f_max), indexing="ij")
    return np.stack([g1.ravel(), g1.ravel(), g3.ravel()], axis=1).astype(np.int64)


# ---------------------------------------------------------------------------------------------------------------
# floating-point estimators
# ---------------------------------------------------------------------------------------------------------------
def segment_dfts(x, L: int = 512, hop: int | None = None, window: str = "hann", nfft: int | None = None):
    """Windowed DFTs of the segments of the mean-removed record: ``(F (S, nfft) complex, sum w^2, sum w^4)``."""
    hop = L // 2 if hop is None else hop
    nfft = nfft or L
    x = np.asarray(x, dtype=float)
    frames = frame_signal(x - x.mean(), L, hop)
    w = get_window(window, L)
    return np.fft.fft(frames * w, n=nfft, axis=-1), float(np.sum(w**2)), float(np.sum(w**4))


def _gather(F, pts, nfft):
    k = np.asarray(pts, dtype=np.int64)
    k1, k2, k3 = k[:, 0] % nfft, k[:, 1] % nfft, k[:, 2] % nfft
    k4 = (k[:, 0] + k[:, 1] + k[:, 2]) % nfft
    return F[:, k1], F[:, k2], F[:, k3], F[:, k4]


def cumulant_terms(F, pts, chunk: int = 32768) -> dict[str, np.ndarray]:
    """Segment averages at ``pts`` (``k4 = k1 + k2 + k3``): ``m4``, the six pair moments and ``cum``; also the sums
    needed by the tricoherence (``n123 = <|X1 X2 X3|^2>``, ``n4 = <|X4|^2>``)."""
    nfft = F.shape[1]
    pts = np.asarray(pts, dtype=np.int64)
    names = ("m4", "m12", "m34", "m13", "m24", "m14", "m23", "n123", "n4")
    out = {k: np.empty(len(pts), dtype=complex) for k in names}
    for s in range(0, len(pts), chunk):
        X1, X2, X3, X4 = _gather(F, pts[s:s + chunk], nfft)
        c4 = np.conj(X4)
        p123 = X1 * X2 * X3
        out["m4"][s:s + chunk] = np.mean(p123 * c4, axis=0)
        out["m12"][s:s + chunk] = np.mean(X1 * X2, axis=0)
        out["m34"][s:s + chunk] = np.mean(X3 * c4, axis=0)
        out["m13"][s:s + chunk] = np.mean(X1 * X3, axis=0)
        out["m24"][s:s + chunk] = np.mean(X2 * c4, axis=0)
        out["m14"][s:s + chunk] = np.mean(X1 * c4, axis=0)
        out["m23"][s:s + chunk] = np.mean(X2 * X3, axis=0)
        out["n123"][s:s + chunk] = np.mean(np.abs(p123) ** 2, axis=0)
        out["n4"][s:s + chunk] = np.mean(np.abs(X4) ** 2, axis=0)
    out["cum"] = out["m4"] - out["m12"] * out["m34"] - out["m13"] * out["m24"] - out["m14"] * out["m23"]
    return out


def trispectrum_direct(x, pts=None, L: int = 512, hop: int | None = None, window: str = "hann", nfft: int | None = None,
                       f_max: int = 64, moment: bool = False):
    """Direct (FFT) trispectrum at ``pts`` (default: the inner domain with ``k1 < f_max``): ``(pts, T)``.

    ``T = cum / sum w^4`` (``moment=True``: the fourth moment ``m4 / sum w^4``, without the Gaussian correction).
    """
    nfft = nfft or L
    pts = inner_domain(nfft, f_max) if pts is None else np.asarray(pts, dtype=np.int64)
    F, _, s4 = segment_dfts(x, L, hop, window, nfft)
    t = cumulant_terms(F, pts)
    return pts, (t["m4"] if moment else t["cum"]) / s4


def tricoherence(x, pts=None, L: int = 512, hop: int | None = None, window: str = "hann", nfft: int | None = None,
                 f_max: int = 64):
    """Squared tricoherence in [0, 1] (Kim & Powers form, as :func:`btpsd.bispectrum.bicoherence`): ``(pts, t2)``."""
    nfft = nfft or L
    pts = inner_domain(nfft, f_max) if pts is None else np.asarray(pts, dtype=np.int64)
    F, _, _ = segment_dfts(x, L, hop, window, nfft)
    t = cumulant_terms(F, pts)
    den = np.real(t["n123"]) * np.real(t["n4"])
    return pts, np.where(den > 0, np.abs(t["m4"]) ** 2 / np.where(den > 0, den, 1.0), 0.0)


def psd_density(F, s2: float) -> np.ndarray:
    """PSD density ``<|X|^2> / sum w^2`` of the segment DFTs (same scale as the trispectrum: c2(0) = mean over bins)."""
    return np.mean(np.abs(F) ** 2, axis=0) / s2


def normalised_trispectrum(x, pts=None, L: int = 512, hop: int | None = None, window: str = "hann",
                           nfft: int | None = None, f_max: int = 64):
    """``|T|^2 / (S1 S2 S3 S4)`` at ``pts``: ``(pts, value)``; constant (``gamma4^2``) for a linear process."""
    nfft = nfft or L
    pts = inner_domain(nfft, f_max) if pts is None else np.asarray(pts, dtype=np.int64)
    F, s2, s4 = segment_dfts(x, L, hop, window, nfft)
    t = cumulant_terms(F, pts)
    S = psd_density(F, s2)
    k = pts % nfft
    k4 = pts.sum(axis=1) % nfft
    den = S[k[:, 0]] * S[k[:, 1]] * S[k[:, 2]] * S[k4]
    return pts, np.abs(t["cum"] / s4) ** 2 / den


def fourth_order_cumulant(x, maxlag: int = 8, L: int = 512, hop: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Segment-averaged fourth-order cumulant ``c4[t1, t2, t3]`` of the mean-removed segments, lags ``-maxlag..maxlag``.

    Moments are averaged over the samples where all four factors lie inside a segment (as
    :func:`btpsd.bispectrum.third_order_cumulant`); returns ``(lags, c4)`` with ``c4`` of shape ``(2M+1,) * 3``.
    """
    hop = L // 2 if hop is None else hop
    frames = frame_signal(np.asarray(x, dtype=float), L, hop)
    frames = frames - frames.mean(axis=1, keepdims=True)
    M = maxlag
    lags = np.arange(-M, M + 1)

    def mom(ts):
        lo = max(0, *(-t for t in ts))
        hi = min(L, *(L - t for t in ts))
        prod = frames[:, lo:hi]
        for t in ts:
            prod = prod * frames[:, lo + t:hi + t]
        return prod.mean()

    c2 = {t: mom((t,)) for t in range(-2 * M, 2 * M + 1)}
    c4 = np.zeros((2 * M + 1,) * 3)
    for i1, t1 in enumerate(lags):
        for i2, t2 in enumerate(lags):
            if t2 < t1:
                continue
            for i3, t3 in enumerate(lags):
                if t3 < t2:
                    continue
                v = mom((t1, t2, t3)) - c2[t1] * c2[t3 - t2] - c2[t2] * c2[t3 - t1] - c2[t3] * c2[t2 - t1]
                for a, b, c in set(permutations((i1, i2, i3))):
                    c4[a, b, c] = v
    return lags, c4


def trispectrum_indirect(x, pts, maxlag: int = 8, L: int = 512, hop: int | None = None, nfft: int = 512,
                         lag_window: str = "parzen") -> np.ndarray:
    """Indirect trispectrum at ``pts``: fourth-order cumulant -> lag window on the six lag differences -> 3-D DFT.

    ``lag_window='rect'`` keeps every lag up to ``maxlag`` unweighted (no bias for a process whose cumulant is shorter).
    """
    from scipy import signal as sg

    M = maxlag
    lags, c4 = fourth_order_cumulant(x, maxlag, L, hop)
    if lag_window == "rect":
        d = lambda t: (np.abs(t) <= M).astype(float)  # noqa: E731
    else:
        pw = sg.get_window("parzen", 2 * M + 1, fftbins=False)
        d = lambda t: np.where(np.abs(t) <= M, pw[np.clip(t + M, 0, 2 * M)], 0.0)  # noqa: E731
    t1, t2, t3 = np.meshgrid(lags, lags, lags, indexing="ij")
    W = d(t1) * d(t2) * d(t3) * d(t2 - t1) * d(t3 - t1) * d(t3 - t2)
    c = (c4 * W).ravel()
    k = np.asarray(pts, dtype=float)
    out = np.empty(len(k), dtype=complex)
    tt = np.stack([t1.ravel(), t2.ravel(), t3.ravel()], axis=1).astype(float)
    for s in range(0, len(k), 4096):
        ph = np.exp(-2j * np.pi * (k[s:s + 4096] @ tt.T) / nfft)
        out[s:s + 4096] = ph @ c
    return out


def trispectrum_linear(b, a, c4w: float, pts, nfft: int) -> np.ndarray:
    """True trispectrum ``c4w H(f1) H(f2) H(f3) H*(f1 + f2 + f3)`` of ``x = (b/a) * w`` with i.i.d. ``w`` (c4 = ``c4w``)."""
    from scipy import signal

    _, H = signal.freqz(b, a, worN=nfft, whole=True)
    k = np.asarray(pts, dtype=np.int64)
    k1, k2, k3 = k[:, 0] % nfft, k[:, 1] % nfft, k[:, 2] % nfft
    k4 = k.sum(axis=1) % nfft
    return c4w * H[k1] * H[k2] * H[k3] * np.conj(H[k4])


# ---------------------------------------------------------------------------------------------------------------
# bit-accurate direct estimator on the radix-8 memory FFT
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TrispecConfig:
    """``intermediate``: fraction bits kept in the partial products ``P12`` and ``P123``.

    ``"narrow"`` rounds both back to the ``wl - 1`` fraction bits of the spectrum, as the bispectrum engine rounds
    its ``P12``; ``"wide"`` keeps ``P12`` exact and rounds ``P123`` to ``2 (wl - 1)`` fraction bits.
    """

    wl: int = 14
    rounding: str = "round"
    window: str = "hann"
    hop: int = 256  # 512-sample segments, 50 % overlap
    win_frac: int = 10
    rom_tol: float = PAPER_TOL
    avg_shift: int | None = None
    intermediate: str = "wide"

    @property
    def frac(self) -> int:
        if self.intermediate == "narrow":
            return self.wl - 1
        if self.intermediate == "wide":
            return 2 * (self.wl - 1)
        raise ValueError(f"intermediate must be 'narrow' or 'wide', not {self.intermediate!r}")


def _fixed_spectra(x, cfg: TrispecConfig):
    """Integer spectra ``(Fr, Fi)`` of the 512-sample segments: memory FFT (scale 1/512) then the frequency-domain
    window with integer taps, exactly as :func:`btpsd.bispectrum.bispectrum_fixed`."""
    wl = cfg.wl
    x = np.asarray(x, dtype=float)
    re, _ = to_fixed(x - x.mean(), wl, cfg.rounding)
    frames = frame_signal(re, 512, cfg.hop)
    rom = default_rom(cfg.rom_tol)
    Fr, Fi = r8fft_fixed(frames, np.zeros_like(frames), rom, wl, cfg.rounding)
    if cfg.window.lower() not in ("rect", "rectangular", "boxcar"):
        accr = np.zeros_like(Fr)
        acci = np.zeros_like(Fi)
        for d, c in spectral_kernel(cfg.window).items():
            ci = int(np.floor(c * (1 << cfg.win_frac) + 0.5))
            accr = accr + ci * np.roll(Fr, d, axis=-1)
            acci = acci + ci * np.roll(Fi, d, axis=-1)
        Fr = saturate(rshift(accr, cfg.win_frac, cfg.rounding), wl)
        Fi = saturate(rshift(acci, cfg.win_frac, cfg.rounding), wl)
    return Fr, Fi


def trispectrum_fixed(x, pts, cfg: TrispecConfig | None = None, chunk: int = 8192) -> dict:
    """Bit-accurate fourth-order accumulators at ``pts`` on 512-sample segments.

    Per segment and point, with ``b = cfg.frac`` fraction bits kept in the partial products:
    ``P12 = round(F1 F2 / 2^(2 (wl-1) - b))``, ``P123 = round(P12 F3 / 2^(wl-1))`` (complex, real and imaginary parts
    rounded separately), ``M4 = P123 conj(F4)`` exact; the six pair products (``F1 F2``, ``F3 conj(F4)``, ``F1 F3``,
    ``F2 conj(F4)``, ``F1 conj(F4)``, ``F2 F3``) exact.  Everything is summed over the segments in wide registers and
    shifted right by ``avg_shift`` (default ``ceil(log2 S)``).  Returns the integer registers
    ``{"m4", "m12", ...: (re, im)}`` with ``S``, ``shift``, ``frac`` and ``bits`` (the widest register in use).
    """
    cfg = cfg or TrispecConfig()
    wl, rnd, fb = cfg.wl, cfg.rounding, cfg.frac
    Fr, Fi = _fixed_spectra(x, cfg)
    S = Fr.shape[0]
    shift = int(np.ceil(np.log2(S))) if cfg.avg_shift is None else cfg.avg_shift
    pts = np.asarray(pts, dtype=np.int64)
    names = ("m4", "m12", "m34", "m13", "m24", "m14", "m23")
    acc = {k: (np.empty(len(pts), dtype=np.int64), np.empty(len(pts), dtype=np.int64)) for k in names}
    widest = 0

    def cmul(ar, ai, br, bi):
        return ar * br - ai * bi, ar * bi + ai * br

    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk]
        k1, k2, k3 = p[:, 0] % 512, p[:, 1] % 512, p[:, 2] % 512
        k4 = p.sum(axis=1) % 512
        ar, ai, br, bi = Fr[:, k1], Fi[:, k1], Fr[:, k2], Fi[:, k2]
        cr, ci, dr, di = Fr[:, k3], Fi[:, k3], Fr[:, k4], -Fi[:, k4]  # d = conj(F4)
        qr, qi = cmul(ar, ai, br, bi)
        pr, pi_ = rshift(qr, 2 * (wl - 1) - fb, rnd), rshift(qi, 2 * (wl - 1) - fb, rnd)
        tr, ti = cmul(pr, pi_, cr, ci)
        tr, ti = rshift(tr, wl - 1, rnd), rshift(ti, wl - 1, rnd)
        terms = {"m4": cmul(tr, ti, dr, di), "m12": (qr, qi), "m34": cmul(cr, ci, dr, di), "m13": cmul(ar, ai, cr, ci),
                 "m24": cmul(br, bi, dr, di), "m14": cmul(ar, ai, dr, di), "m23": cmul(br, bi, cr, ci)}
        for k, (vr, vi) in terms.items():
            sr, si = vr.sum(axis=0), vi.sum(axis=0)
            widest = max(widest, int(np.abs(sr).max(initial=0)).bit_length() + 1, int(np.abs(si).max(initial=0)).bit_length() + 1)
            acc[k][0][s:s + chunk] = rshift(sr, shift, rnd)
            acc[k][1][s:s + chunk] = rshift(si, shift, rnd)
    assert widest <= 63, f"a register needs {widest} bits"
    return {**acc, "S": S, "shift": shift, "bits": widest, "wl": wl, "frac": fb}


def trispectrum_fixed_to_float(res: dict, window: str = "hann", moment: bool = False) -> np.ndarray:
    """Scale the registers of :func:`trispectrum_fixed` to :func:`trispectrum_direct` (L = nfft = 512, same window).

    A register ``R`` holds ``sum_s v / 2^shift``; in units of the FFT output ``F / 2^(wl-1)`` the mean pair product is
    ``R 2^shift / (S 2^(2 wl - 2))`` and the mean fourth-order product ``R 2^shift / (S 2^(frac + wl - 1))``; the FFT
    output is the DFT scaled by 1/512.  The Gaussian correction is formed once per record from the pair registers, in
    double precision.
    """
    wl, S, sh, fb = res["wl"], res["S"], res["shift"], res["frac"]
    unit = (2.0**sh) / (S * 2.0 ** (2 * wl - 2))
    m = {k: (res[k][0] + 1j * res[k][1]).astype(complex) * unit for k in ("m12", "m34", "m13", "m24", "m14", "m23")}
    m["m4"] = (res["m4"][0] + 1j * res["m4"][1]).astype(complex) * (2.0**sh) / (S * 2.0 ** (fb + wl - 1))
    cum = m["m4"] if moment else m["m4"] - m["m12"] * m["m34"] - m["m13"] * m["m24"] - m["m14"] * m["m23"]
    s4 = float(np.sum(get_window(window, 512) ** 4))
    return cum * 512.0**4 / s4
