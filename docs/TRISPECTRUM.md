# Higher-order spectra: the bispectrum and the trispectrum

The paper's estimator computes the power spectrum (second order) and the bispectrum (third order) of EEG, EOG and EMG
signals with a memory-based FFT. This guide goes one order further, to the **trispectrum**: what it is, what it shows
that the power spectrum and the bispectrum cannot, how it is estimated from the same FFT, what its symmetry saves, what
fixed-point arithmetic it needs, and what a hardware engine for it would cost. Everything here is this repository's
model on synthetic signals (`python/btpsd/trispectrum.py`, `results/hos_*.csv`, `data/synthetic`). Section 6 is a design
sketch whose cycles, memory and throughput are projected from the measured bispectrum engine, and is labelled as such.
Figure sheets: `docs/figures/fig38` to `fig45`.

Contents: 1 the family of spectra · 2 estimating the trispectrum · 3 symmetry and the principal domain ·
4 demonstrations · 5 word length · 6 a trispectrum engine (projected) · 7 the synthetic data set and the smoke test ·
8 reproducing · references.

## 1. From the power spectrum to the trispectrum

For a zero-mean stationary signal x(n), the cumulants of order 2, 3 and 4 are

```
c2(t)          = E[x(n) x(n+t)]
c3(t1, t2)     = E[x(n) x(n+t1) x(n+t2)]
c4(t1, t2, t3) = E[x(n) x(n+t1) x(n+t2) x(n+t3)]
                 - c2(t1) c2(t3-t2) - c2(t2) c2(t3-t1) - c2(t3) c2(t2-t1)
```

and the spectra of order 2, 3 and 4 are their Fourier transforms, the polyspectra of Brillinger (1965):

```
P(f)            = sum_t            c2(t)          exp(-j 2 pi f t)
B(f1, f2)       = sum_{t1,t2}      c3(t1, t2)     exp(-j 2 pi (f1 t1 + f2 t2))
T(f1, f2, f3)   = sum_{t1,t2,t3}   c4(t1, t2, t3) exp(-j 2 pi (f1 t1 + f2 t2 + f3 t3))
```

In terms of the Fourier components X(f) of the signal, each spectrum averages a product whose frequencies add up to
zero: P(f) averages X(f) X\*(f), B(f1, f2) averages X(f1) X(f2) X\*(f1 + f2), and T(f1, f2, f3) averages
X(f1) X(f2) X(f3) X\*(f1 + f2 + f3) **minus the three products of pairs** that a Gaussian signal would also produce. The
fourth cumulant is the fourth moment with the Gaussian part taken off; that is why T needs the correction and B does not
(for a zero-mean signal the third moment is already the third cumulant).

What each order sees (sheet `fig38`):

| | power spectrum | bispectrum | trispectrum |
|---|---|---|---|
| a Gaussian signal | its whole content | zero | zero |
| a symmetric non-Gaussian signal (Laplacian, uniform: EMG-like) | power only | **zero** | non-zero |
| i.i.d. noise | flat, c2 | flat, c3 = skewness x sigma^3 | flat, c4 = excess kurtosis x sigma^4 |
| a linear process x = h \* w, w i.i.d. | sigma^2 \|H(f)\|^2 | c3_w H(f1) H(f2) H\*(f1+f2) | c4_w H(f1) H(f2) H(f3) H\*(f1+f2+f3) |
| phase coupling | not visible | quadratic: f1 + f2 = f3 with p3 = p1 + p2 | cubic: f1 + f2 + f3 = f4 with p4 = p1 + p2 + p3 |
| a harmonic of a rhythm at f | a line at 2f or 3f | a locked 2nd harmonic: peak at (f, f) | a locked 3rd harmonic: peak at (f, f, f) |

Two of these rows are the reason to go to fourth order in biomedical signals. A symmetric heavy-tailed signal, the usual
model of surface EMG, has a bispectrum of zero whatever its shape; its non-Gaussianity shows only from the fourth order
on. And a waveform with odd harmonics (an arch-shaped rhythm, a clipped signal) locks its third harmonic to its
fundamental: the bispectrum, which pairs frequencies two at a time, misses it, the trispectrum sees it at (f, f, f).

The flat levels of i.i.d. noise are the cumulants themselves, so the four laws of `data/synthetic` separate cleanly
(sheet `fig38` (d), 64-point segments, 40 960 samples per law):

<!-- hos-table: levels -->
| law | skewness | skewness of the record | bispectrum level / sigma^3 | excess kurtosis | kurtosis of the record | trispectrum level / sigma^4 |
|---|---:|---:|---:|---:|---:|---:|
| gaussian | 0.0 | 0.00 | -0.00 | 0.0 | 0.01 | 0.04 |
| laplace | 0.0 | -0.06 | -0.04 | 3.0 | 3.06 | 3.08 |
| uniform | 0.0 | 0.00 | -0.00 | -1.2 | -1.20 | -1.20 |
| exponential | 2.0 | 1.97 | 1.92 | 6.0 | 5.71 | 5.43 |

<!-- /hos-table -->

The bispectrum measures the skewed exponential law only; the trispectrum measures all three non-Gaussian laws, with
the sign of their excess kurtosis (the uniform law is flatter than a Gaussian, so its level is negative). The level
tracks the record's own kurtosis: 5.43 for an exponential record whose sample kurtosis is 5.71 against the law's 6.

## 2. Estimating the trispectrum from the FFT

`btpsd.trispectrum` estimates T the way the paper estimates B, from the windowed DFTs X_s(k) of overlapping segments
s = 1..S of the mean-removed record (k4 = k1 + k2 + k3, indices modulo N):

```
m4  = < X1 X2 X3 X4* >                         < . > = average over the segments
m12 = < X1 X2 >,  m34 = < X3 X4* >,  m13 = < X1 X3 >,  m24 = < X2 X4* >,  m14 = < X1 X4* >,  m23 = < X2 X3 >
T(k1, k2, k3) = ( m4 - m12 m34 - m13 m24 - m14 m23 ) / sum_n w(n)^4
```

The bracket is the fourth-order sample cumulant of the four DFT values. Dividing by the window's fourth power makes the
level of i.i.d. noise equal to c4 for every window (rectangular, Hann, Hamming alike). The three pair products are
negligible except where two of the four frequencies cancel, on the planes k1 + k2 = 0, k1 + k3 = 0, k2 + k3 = 0 (in the
principal domain: the face k3 = -k2). There the fourth moment holds the product of two power spectra, many times the
cumulant, and the correction removes it (sheet `fig39` (e)).

```python
from btpsd import trispectrum as T, signals
x, (b, a) = signals.emg_like(40960)                           # Laplacian noise through a band-pass, synthetic
pts, Tk = T.trispectrum_direct(x, L=64, hop=32, window="hann", f_max=16)   # inner domain, k1 < 16
truth = T.trispectrum_linear(b, a, 3 * 0.1**4, pts, 64)       # c4_w H1 H2 H3 H4*
pts, t2 = T.tricoherence(x, L=512, f_max=64)                  # in [0, 1]
```

Other functions: `fourth_order_cumulant` and `trispectrum_indirect` (cumulants over lags, a lag window on the six lag
differences, a 3-D DFT), `normalised_trispectrum` (|T|^2 / S1 S2 S3 S4, constant for a linear process; its plug-in
estimate is biased upward by the estimator's variance), `trispectrum_fixed` (bit-accurate, section 5).

**Tricoherence.** As the repository's bicoherence, the tricoherence is the squared magnitude of the averaged product over
the product of the averaged powers, |sum_s X1 X2 X3 X4\*|^2 / (sum_s |X1 X2 X3|^2 · sum_s |X4|^2), which lies in [0, 1]: 1 for
a quartet of frequencies whose phases are locked, about 1/S for independent phases. On the planes where frequencies pair
up it is near 1 for any strong line, coupling or not, so those planes are left out of every tricoherence map here.

**Variance.** From the same record the trispectrum estimate is noisier than the bispectrum estimate, and the gap grows
with the frequency resolution: finer resolution means longer segments, fewer of them, and many more points (N^3/48
against N^2/12). Error against the closed form of two linear processes, 40 960 samples each (sheet `fig41` (c)):

<!-- hos-table: resolution -->
| process | spectrum | L = 32 | L = 64 | L = 128 | L = 256 | L = 512 |
|---|---|---:|---:|---:|---:|---:|
| eog_like | bispectrum | 0.0111 | 0.0374 | 0.0289 | 0.128 | 0.505 |
| eog_like | trispectrum | 0.0492 | 0.164 | 0.442 | 3.27 | 18.4 |
| emg_like | trispectrum | 0.301 | 0.409 | 1.26 | 8.12 | 57.8 |
| segments |  | 2 559 | 1 279 | 639 | 319 | 159 |

<!-- /hos-table -->

At 64-point segments the trispectrum of the EOG-like process is within 0.16 of its closed form; at the hardware's 512
points the same record leaves an error eighteen times the signal. A trispectrum at 512-point resolution needs far longer
records than the bispectrum, or averaging over neighbouring points; the coupling demonstrations below are not affected,
because a locked quartet of lines stands far above the variance.

## 3. Symmetry and the principal domain

For a real signal T is unchanged by the 24 orderings of the four frequencies (f1, f2, f3, -(f1 + f2 + f3)) and turns into its
complex conjugate when all signs flip: a group of 48 symmetries, against the bispectrum's 12. One cell of the frequency
cube determines the rest. The **inner principal domain** used here is

```
f1 >= f2 >= |f3|,   f1 + f2 + f3 <= 1/2        (frequencies in cycles per sample)
```

a tetrahedron with vertices 0, A = (1/2, 0, 0), B = (1/6, 1/6, 1/6) and C = (1/2, 1/2, -1/2), volume 1/72 of the cube. Its
face 0-A-C is the Gaussian face f3 = -f2. It holds one point of every orbit whose four frequencies add up to zero without
wrapping past the Nyquist frequency; the remaining orbits (volume 1/144) need the fourth frequency to alias, and for a
stationary record sampled above its Nyquist rate the trispectrum is zero there, as the bispectrum is in its outer
triangle. Sheet `fig39` (b) shows the symmetry at work: one cubic coupling, recorded and estimated on the whole 64^3 grid,
appears away from the Gaussian planes at exactly its 48 images (tricoherence above 0.5; 0.06 at most anywhere else), one of
them inside the tetrahedron.

The counts are exact: Burnside's lemma gives the number of orbits (the mean number of points each of the 48 symmetries
leaves fixed, from the Smith normal form of each map), enumeration gives the inner domain. `orbit_count` agrees with a
brute-force enumeration of the orbits for N = 8, 12, 16, 20 and 24, and `inner_uniqueness` confirms that no orbit has two
points in the inner domain for N = 16, 32, 64 and 512 (`python/tests/test_trispectrum.py`, smoke test).

<!-- hos-table: counts -->
| N | power spectrum | bispectrum, inner | bispectrum, all | trispectrum, inner | trispectrum, all | trispectrum, outer |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 5 | 9 | 10 | 24 | 29 | 5 |
| 16 | 9 | 25 | 30 | 111 | 145 | 34 |
| 32 | 17 | 81 | 102 | 648 | 897 | 249 |
| 64 | 33 | 289 | 374 | 4 367 | 6 273 | 1 906 |
| 128 | 65 | 1 089 | 1 430 | 31 944 | 46 849 | 14 905 |
| 256 | 129 | 4 225 | 5 590 | 244 111 | 361 985 | 117 874 |
| 512 | 257 | 16 641 | 22 102 | 1 908 168 | 2 845 697 | 937 529 |
| 1024 | 513 | 66 049 | 87 894 | 15 088 527 | 22 566 913 | 7 478 386 |

<!-- /hos-table -->

At the paper's N = 512 a trispectrum has 2 845 697 independent points, 129 times the bispectrum's 22 102 and 11 073 times
the power spectrum's 257.

## 4. Demonstrations

All records are those of `data/synthetic` (section 7), so every map can be recomputed from the CSV.

**Phase coupling** (sheet `fig40`). `qpc_coupled` and `qpc_uncoupled` carry the same three lines (bins 32, 104 and 136 of
512) and have the same power spectrum; only in the first is the third phase the sum of the other two. `cpc_coupled` and
`cpc_uncoupled` carry four lines (bins 56, 40, 20 and 116), the fourth phase locked to the sum of the other three in the
first record; no phase is locked at second order (their one frequency triad, 20 + 20 = 40, has independent phases). The
bicoherence finds the quadratic lock at (104, 32); it shows nothing for the cubic one, which the tricoherence finds at
(56, 40, 20). With the phases redrawn every 512 samples and 512-sample
segments aligned with them, the coherence at the coupling point stays at 1 for the locked records and falls as 1/K with
the number K of segments for the others (mean of ten seeds):

<!-- hos-table: coupling -->
| record | statistic | point | K = 4 | K = 16 | K = 128 |
|---|---|---|---:|---:|---:|
| qpc_coupled | bicoherence | (104, 32) | 0.9999 | 0.9998 | 0.9998 |
| qpc_uncoupled | bicoherence | (104, 32) | 0.2726 | 0.0626 | 0.0024 |
| cpc_coupled | tricoherence | (56, 40, 20) | 0.9998 | 0.9997 | 0.9997 |
| cpc_uncoupled | tricoherence | (56, 40, 20) | 0.2779 | 0.0444 | 0.0089 |
| eeg_coupled | bicoherence | (20, 20) | 0.9885 | 0.9891 | 0.9923 |
| eeg_cubic | tricoherence | (20, 20, 20) | 0.9735 | 0.9775 | 0.9843 |

<!-- /hos-table -->

The EEG-like pair makes the same point with a rhythm: `eeg_coupled` locks the second harmonic of a 10 Hz alpha line and
lights the bispectrum at (20, 20) (bins of 512 at 256 Hz), `eeg_cubic` locks the third harmonic and lights the
trispectrum at (20, 20, 20), each estimator blind to the other's lock.

**Closed forms** (sheet `fig41`). The EOG-like record is centred exponential noise through a low-pass, a skewed linear
process whose bispectrum and trispectrum are both known; the EMG-like record is Laplacian noise through a band-pass,
symmetric, so its bispectrum is zero and its trispectrum is c4_w H(f1) H(f2) H(f3) H\*(f1+f2+f3). The estimates of 40 960
samples in 64-point segments reproduce both maps (table of section 2).

**Atlas** (sheet `fig42`, the trispectrum counterpart of the bispectrum atlas `fig13`). Four records, three windows, the
fixed-point model at WL = 14 against floating point. The rectangular window keeps bin-centred lines in single bins; Hann
and Hamming spread each line over three bins, as their frequency-domain kernels say (the paper's Table 4), so a coupling
peak becomes a 3 x 3 patch.

## 5. Word length: one more factor

The bispectrum engine forms P12 = F1 F2, rounds it back to the spectrum's WL bits, and multiplies by F3\* exactly. Taken
over unchanged, the trispectrum would round twice: P12 and P123 = P12 F3 back to WL bits each (**narrow**). The products
of two or three weak spectral values then round to zero, and the estimate is lost. Keeping the partial products at
2 (WL - 1) fraction bits, P12 exact and P123 rounded once to 2 WL bits (**wide**), restores it. SNR of the bit-accurate
model against floating point, complex, inner domain with k1 < 64, Hann window (sheet `fig43`):

<!-- hos-table: sqnr -->
| record | estimator | WL = 10 | WL = 12 | WL = 14 | WL = 16 | WL = 18 |
|---|---|---:|---:|---:|---:|---:|
| qpc_coupled | bispectrum | 23.0 | 32.4 | 42.8 | 49.8 | 55.6 |
| qpc_coupled | trispectrum, narrow | -3.2 | 2.8 | 16.1 | 28.2 | 37.2 |
| qpc_coupled | trispectrum, wide | 35.9 | 51.3 | 53.7 | 53.5 | 53.6 |
| cpc_coupled | bispectrum | 8.2 | 15.0 | 22.1 | 29.8 | 39.8 |
| cpc_coupled | trispectrum, narrow | -4.6 | -4.7 | 4.2 | 18.6 | 29.1 |
| cpc_coupled | trispectrum, wide | 30.0 | 45.2 | 55.5 | 57.7 | 57.5 |
| eeg_coupled | bispectrum | 16.4 | 28.5 | 37.5 | 47.2 | 56.6 |
| eeg_coupled | trispectrum, narrow | -4.1 | -0.2 | 9.8 | 20.7 | 29.5 |
| eeg_coupled | trispectrum, wide | 27.5 | 40.4 | 51.1 | 56.6 | 56.9 |
| eeg_cubic | bispectrum | 10.1 | 19.2 | 30.6 | 41.0 | 51.6 |
| eeg_cubic | trispectrum, narrow | -2.7 | 2.3 | 12.0 | 22.7 | 31.6 |
| eeg_cubic | trispectrum, wide | 32.9 | 48.4 | 55.0 | 56.6 | 56.9 |
| emg_like | bispectrum | 0.0 | 0.0 | 2.2 | 11.5 | 22.8 |
| emg_like | trispectrum, narrow | -6.4 | -6.3 | -6.3 | -6.3 | -6.0 |
| emg_like | trispectrum, wide | -6.3 | 9.4 | 30.6 | 41.8 | 44.1 |
| pink | bispectrum | 21.3 | 33.7 | 43.5 | 54.7 | 65.9 |
| pink | trispectrum, narrow | 4.0 | 13.3 | 22.5 | 32.0 | 40.1 |
| pink | trispectrum, wide | 31.6 | 51.3 | 59.2 | 72.7 | 74.5 |

<!-- /hos-table -->

At WL = 12 the wide datapath reaches 40.4 to 51.3 dB on the coupled and EEG-like records, the narrow one -4.7 to 2.8 dB;
at WL = 16 the narrow one is still 18.6 to 28.2 dB. The wide registers cost bits: the widest accumulator in use at
WL = 12 holds 27 bits against the bound 3 WL + log2 S = 42 for 64 segments. The broadband, low-level EMG-like record needs
WL = 14 even with wide products (30.6 dB). For the coupled and EEG-like records the wide curves level off between 53 and
58 dB from WL = 16 on: that is the accuracy of the memory FFT itself, whose twiddle rotations meet the paper's 0.01 rad
tolerance. With a 0.001 rad tolerance the cubic-coupling record reaches 65.9 dB at WL = 18 instead of 57.5 dB.

## 6. A trispectrum engine on the memory-based FFT (projected)

Not implemented in RTL. Sheet `fig44` (a) sketches it in the sequential style of `rtl/bispectrum_engine.v`: the FFT
memory's unload port feeds the five-tap frequency-domain window; the windowed spectrum, bins 0 to 3B, goes into two RAM
copies so that two operands are read per cycle; a domain walker steps through k1 >= k2 >= |k3| below a band B and forms
k4 = k1 + k2 + k3; a product chain forms P12, P123 and M4 = P123 F4\* (wide); an accumulator RAM keeps one complex
register per point, and pair moments are kept only for the band |k2 + k3| <= 2 around the Gaussian face; the cumulant
correction, the division by sum w^4 and the tricoherence are formed once per record.

The projection takes from the measured bispectrum engine (Icarus Verilog run of `bsp_wl12_hann_r1`, nextpnr on an ECP5,
`results/hw_*`): 4 cycles per point, 16 cycles per bin in the window stage, 51.48 MHz. A trispectrum point needs three
products instead of two, so 6 cycles per point (projected). Accumulators of 3 WL + log2 S = 42 bits per component at
WL = 12 and 64 frames:

<!-- hos-table: engine -->
| engine | band (bins) | points | accumulator bits | memory (Mbit) | DP16KD (18 kbit) | cycles per frame | frames/s | EEG channels at 256 Hz | basis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| trispectrum | 16 | 1 496 | 42 | 0.13 | 7 | 9 744 | 5 283 | 5 283 | projected |
| bispectrum | 16 | 256 | 34 | 0.02 | 1 | 1 536 | 33 516 | 33 520 | projected |
| trispectrum | 32 | 11 440 | 42 | 0.96 | 53 | 70 176 | 734 | 734 | projected |
| bispectrum | 32 | 1 024 | 34 | 0.07 | 4 | 5 120 | 10 055 | 10 050 | measured |
| trispectrum | 64 | 89 440 | 42 | 7.51 | 408 | 539 712 | 95 | 95 | projected |
| bispectrum | 64 | 4 096 | 34 | 0.28 | 16 | 18 432 | 2 793 | 2 793 | projected |
| trispectrum | 128 | 649 703 | 42 | 54.58 | 2961 | 3 904 360 | 13 | 13 | projected |
| bispectrum | 128 | 16 384 | 34 | 1.11 | 61 | 69 632 | 739 | 739 | projected |

<!-- /hos-table -->

A band of 32 bins (16 Hz at a 256 Hz sampling rate: delta to alpha) costs 11 440 points, 0.96 Mbit of accumulators
(53 of the LFE5U-85F's 208 block RAMs of 18 kbit) and 70 176 cycles per frame: one engine keeps up with 734 EEG channels
(projected). A band of 64 bins needs 7.51 Mbit, twice the device's block RAM, and serves 95 channels; the full band of 128
bins needs 54.6 Mbit. Where the bispectrum engine is limited by its schedule, a trispectrum engine is limited by its
accumulator memory: a band that covers the rhythms of interest, a coarser frequency grid, or slices of the cube.

## 7. The synthetic data set and the smoke test

`data/synthetic` holds the records of every demonstration above, their ground truth, reference values and golden
outputs (sheet `fig45`; details in `data/synthetic/README.md`):

<!-- hos-table: dataset -->
| record | fs (Hz) | what is known | skewness | excess kurtosis |
|---|---:|---|---:|---:|
| `cpc_coupled` | - | four tones, the fourth phase-locked to the sum of the other three: cubic phase coupling, none at second order | -0.04 | +0.38 |
| `cpc_uncoupled` | - | the same tones with independent phases | -0.04 | -0.23 |
| `cubic_nonlinear` | 1024 | symmetric and non-linear: zero bispectrum, non-zero trispectrum | +1.01 | +21.62 |
| `eeg_coupled` | 256 | 1/f background, 10 Hz alpha and its phase-locked second harmonic, an independent 15 Hz tone | +0.56 | -0.51 |
| `eeg_cubic` | 256 | 1/f background, 10 Hz alpha and its phase-locked third harmonic, an independent 15 Hz tone | -0.02 | -0.20 |
| `emg_like` | 1024 | symmetric heavy-tailed linear process: zero bispectrum, known trispectrum | -0.01 | +0.68 |
| `eog_like` | 256 | skewed linear process: bispectrum and trispectrum both known in closed form | +0.71 | +0.78 |
| `iid_exponential` | - | i.i.d. exponential noise: flat bispectrum c3 and flat trispectrum c4 | +2.01 | +5.89 |
| `iid_gaussian` | - | i.i.d. gaussian noise: flat bispectrum c3 and flat trispectrum c4 | -0.03 | +0.01 |
| `iid_laplace` | - | i.i.d. laplace noise: flat bispectrum c3 and flat trispectrum c4 | +0.04 | +3.25 |
| `iid_uniform` | - | i.i.d. uniform noise: flat bispectrum c3 and flat trispectrum c4 | -0.01 | -1.19 |
| `pink` | - | Gaussian: bispectrum and trispectrum zero | -0.01 | -0.19 |
| `qpc_coupled` | - | three tones, the third phase-locked to the sum of the first two: quadratic phase coupling | +0.81 | -0.50 |
| `qpc_uncoupled` | - | the same tones with independent phases: no coupling, the same power spectrum | +0.16 | -0.56 |

<!-- /hos-table -->

* `records.csv`: 14 records of 16 384 samples, six decimals; the references are computed from the stored values;
* `bispectrum_reference.csv`, `trispectrum_reference.csv`: B with the bicoherence and T with the tricoherence at fixed
  points (grids plus the designed coupling points and points on the Gaussian face), 512- and 64-point segments, three
  windows, and the closed form where one exists;
* `bispectrum_golden_wl12.csv`, `trispectrum_golden_wl12.csv`: the integer registers of `bispectrum_fixed` and
  `trispectrum_fixed` (WL = 12, Hann, wide), what a hardware implementation of either estimator must reproduce bit for bit;
* `manifest.json`: generator calls, seeds, sampling rates, ground truth, filter coefficients, the stored records'
  statistics and the SHA-256 of each file.

The smoke test (`make smoke`) gained four checks: `bispectrum_theory` (quadratic coupling, a linear skewed process
against its closed form, the level of exponential noise, symmetry), `trispectrum_theory` (cubic coupling, a linear process,
the level of Laplacian noise, Burnside against enumeration, uniqueness of the inner domain, invariance of the estimate
under the 48 symmetries), `trispectrum_model` (bit-accurate against floating point, wide against narrow, the peak at the
coupled point) and `synthetic_dataset` (the files of `data/synthetic` are what the generator makes today).

## 8. Reproducing

```
make hos                                      # experiments, data set, figures, tables (a few minutes)
python python/scripts/run_hos_experiments.py  # results/hos_*.csv and results/hos_provenance.json
python python/scripts/gen_synthetic.py        # data/synthetic (--check compares and writes nothing)
python python/scripts/make_hos_figures.py     # docs/figures/fig38 to fig45
python python/scripts/make_hos_tables.py      # the tables of this guide and the plots of the README
python -m pytest python/tests/test_trispectrum.py
```

## References

* A. Khalili Sadaghiani, B. Forouzandeh, *High-performance power spectral/bispectral estimator for biomedical signal
  processing applications using novel memory-based FFT processor*, Integration, the VLSI Journal 99 (2024) 102241,
  [doi:10.1016/j.vlsi.2024.102241](https://doi.org/10.1016/j.vlsi.2024.102241).
* D. R. Brillinger, *An introduction to polyspectra*, The Annals of Mathematical Statistics 36 (1965) 1351-1374,
  [doi:10.1214/aoms/1177699896](https://doi.org/10.1214/aoms/1177699896): polyspectra as Fourier transforms of
  cumulants, their vanishing for Gaussian series, and those of linear processes.
