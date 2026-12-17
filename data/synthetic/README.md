# Synthetic data set: records with a known answer for the bispectrum and the trispectrum

Fourteen synthetic records, each built so that its bispectrum and trispectrum are known in advance, with the reference
values of this repository's floating-point estimators and the integer outputs of its bit-accurate models. Use them to
test another implementation of either estimator (software, HLS, RTL, Model Composer), or to see what the estimators do
with a known input. None of the records is a recording and none is the paper's data.

Everything except this README is written by `python python/scripts/gen_synthetic.py` (`make synthetic`) from
`python/btpsd/synthetic.py`; `python python/scripts/gen_synthetic.py --check` and the smoke-test check `synthetic_dataset`
regenerate the set and compare it with these files. Sheet `docs/figures/fig45_synthetic_dataset` draws it, and
`docs/TRISPECTRUM.md` (section 7) lists the records with their statistics.

## The records

| Record | What is known by construction |
|---|---|
| `qpc_coupled` | lines at bins 32, 104 and 136 of 512, the third phase locked to the sum of the first two: a bispectrum peak at (104, 32) |
| `qpc_uncoupled` | the same lines with independent phases: the same power spectrum, no coupling |
| `cpc_coupled` | lines at bins 56, 40, 20 and 116, the fourth phase locked to the sum of the other three; no phase locked at second order (the one frequency triad, 20 + 20 = 40, has independent phases): a trispectrum peak at (56, 40, 20), nothing in the bispectrum |
| `cpc_uncoupled` | the same lines with independent phases |
| `eeg_coupled` | 1/f background, a 10 Hz alpha line and its phase-locked second harmonic, an independent 15 Hz line (256 Hz): a bispectrum peak at (20, 20) |
| `eeg_cubic` | the same with the third harmonic locked instead: a trispectrum peak at (20, 20, 20), nothing in the bispectrum |
| `eog_like` | centred exponential i.i.d. noise through a 2nd-order Butterworth low-pass at 12 Hz (256 Hz): a skewed linear process, bispectrum and trispectrum in closed form |
| `emg_like` | Laplacian i.i.d. noise through a 2nd-order Butterworth band-pass 20 to 180 Hz (1 024 Hz): symmetric, so the bispectrum is zero; the trispectrum in closed form |
| `cubic_nonlinear` | a Gaussian band-pass process through z + 0.6 z^3: symmetric and non-linear |
| `pink` | Gaussian 1/f noise: bispectrum and trispectrum zero |
| `iid_gaussian`, `iid_laplace`, `iid_uniform`, `iid_exponential` | i.i.d. noise with sigma = 0.12: flat bispectrum c3 = skewness x sigma^3 and flat trispectrum c4 = excess kurtosis x sigma^4 (skewness 0, 0, 0, 2; excess kurtosis 0, 3, -1.2, 6) |

The phases of the coupling records are redrawn every 512 samples, so 512-sample segments aligned with the blocks are
independent realisations; a stationary record with fixed phases would give a coherence of 1 whether locked or not. With
segments aligned to the blocks (hop 512) the coherence at a locked point is close to 1 (`docs/TRISPECTRUM.md`, section 6);
the reference files use hop 256, as the hardware, so half of their segments straddle two blocks and the locked points
come out at 0.58 to 0.86, the unlocked ones below 0.06.

## Files

| File | Content |
|---|---|
| `records.csv` | column `n` and one column per record, 16 384 samples each, six decimals |
| `bispectrum_reference.csv` | `record, segment, window, f1, f2, b_re, b_im, b_abs, bicoherence, theory_re, theory_im` |
| `trispectrum_reference.csv` | `record, segment, window, k1, k2, k3, t_re, t_im, t_abs, tricoherence, theory_re, theory_im` |
| `bispectrum_golden_wl12.csv` | `record, f1, f2, b_re, b_im`: the integer registers of `btpsd.bispectrum.bispectrum_fixed` |
| `trispectrum_golden_wl12.csv` | `record, k1, k2, k3`, then `m4, m12, m34, m13, m24, m14, m23` (real and imaginary parts): the integer registers of `btpsd.trispectrum.trispectrum_fixed` |
| `manifest.json` | generator calls and seeds, sampling rates, ground truth, filter coefficients, statistics of the stored records, the segment counts and shifts of the golden runs, SHA-256 of every file |

**Reference values.** Computed from the records *as stored* (after rounding to six decimals), so they are reproducible
from the CSV alone:

* segments of 512 samples with hop 256 (the FFT of the hardware), and of 64 samples with hop 32: one eighth of the
  frequency resolution, eight times as many segments, estimates that settle near the closed forms;
* windows `rect`, `hann`, `hamming`, periodic (DFT-even); the record's mean removed;
* `B = <F1 F2 F3*> / sum w^3` and `T = (<F1 F2 F3 F4*> - <F1 F2><F3 F4*> - <F1 F3><F2 F4*> - <F1 F4*><F2 F3>) / sum w^4`,
  with `F` the windowed DFT of a segment and `< >` the average over the segments: i.i.d. noise gives c3 and c4 for every
  window;
* bicoherence and tricoherence: squared magnitude of the summed product over the product of the summed powers, in [0, 1];
* `theory_*`: the true value where the record has one (linear and i.i.d. records, and zero for `pink`), on the same scale;
* points: at 512 a grid plus the designed coupling points and, for the trispectrum, points on the Gaussian face
  k3 = -k2 (where the pair terms matter); at 64 the same grid one eighth as fine. Frequencies are DFT bins of the segment;
  trispectrum points lie in the inner principal domain k1 >= k2 >= |k3|.

**Golden outputs.** WL = 12, Hann window, rounding, 512-sample segments with hop 256, the memory FFT of the paper (ROM
tolerance 0.01 rad), the frequency-domain window with 10 fraction bits; the trispectrum with wide partial products
(`TrispecConfig(wl=12, intermediate="wide")`). The bispectrum model takes the record as it is; the trispectrum model
removes its mean before quantising. Every register is the sum over the segments shifted right by `shift` (in
`manifest.json`). An implementation that follows the arithmetic contract of `docs/TRISPECTRUM.md` (section 5) and
`docs/ARCHITECTURE.md` reproduces these integers bit for bit.

```python
import sys; sys.path.insert(0, "python")
from btpsd import synthetic as SY, trispectrum as T
rec = SY.read_records("data/synthetic")                            # dict of numpy arrays
pts, t2 = T.tricoherence(rec["cpc_coupled"], L=512, f_max=64)
```
