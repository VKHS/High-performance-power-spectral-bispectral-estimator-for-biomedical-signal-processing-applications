# Memory-based radix-8 FFT power spectral and bispectral estimator

[![ci](https://github.com/VKHS/High-performance-power-spectral-bispectral-estimator-for-biomedical-signal-processing-applications/actions/workflows/ci.yml/badge.svg)](https://github.com/VKHS/High-performance-power-spectral-bispectral-estimator-for-biomedical-signal-processing-applications/actions/workflows/ci.yml) [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.vlsi.2024.102241-blue)](https://doi.org/10.1016/j.vlsi.2024.102241) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Author of this repository: Abdolvahab Khalili Sadaghiani ([ORCID 0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768)).

Bit-accurate Python models, a reference RTL implementation, golden test vectors and figures for the estimator published in

> A. Khalili Sadaghiani, B. Forouzandeh, *High-performance power spectral/bispectral estimator for biomedical signal
> processing applications using novel memory-based FFT processor*, Integration, the VLSI Journal 99 (2024) 102241,
> [doi:10.1016/j.vlsi.2024.102241](https://doi.org/10.1016/j.vlsi.2024.102241).

The design computes a 1024-bin power spectrum from overlapping 512-sample chunks of EEG, EOG or EMG signals with one
memory-based radix-8 FFT, a 6-tap fractional-delay merge of the chunk spectra, a frequency-domain window and a
sum-of-odds squarer, and a direct bispectrum `B(f1, f2) = F(f1) F(f2) F*(f1 + f2)` from the same FFT core.

**Status.** The Python model is tested (660 tests). The RTL is simulated: `make -C sim all` compiles it with Icarus
Verilog (`iverilog -g2005 -Wall`) and runs nine self-checking testbenches, which match the golden vectors of the model bit
for bit: six for the estimator (rotator 9216 vectors, butterfly 2048, squarer 1024, FFT 4 chunks, PSD 1024 bins, bispectrum
32 x 32 bins) and three for the Model Composer pack (record-and-replay wrapper, test-signal generator, in-fabric self-test).
The PSD and bispectrum inputs end in full-scale, hard-clipped segments, on which the butterfly clamp fires inside the
top-level runs. GitHub Actions repeats the simulation on every push, and `make matrix` (CI job `rtl-matrix`) runs both top levels for 25 further configurations (word length 10 to 16, the four windows, rounding and truncation, serial and multiplier squarer), all bit-exact to the model.
The RTL is also synthesised for Xilinx 7-series cells with Yosys (23 configurations), placed and routed on a Lattice ECP5
with nextpnr (12 runs), and the synthesised FFT core passes its testbench at gate level; clock cycles and the switching
activity of every net were measured in simulation (section [Hardware analysis](#hardware-analysis), `docs/HARDWARE.md`).
`docs/TRISPECTRUM.md` takes the estimator one order further, to the trispectrum, with a model in the repository's
arithmetic, a bit-accurate version on the memory-based FFT and a synthetic data set with known answers (`data/synthetic`;
section [Higher-order spectra](#higher-order-spectra-the-bispectrum-and-the-trispectrum)).
Forty-five figure sheets are drawn from the models, from the Verilog sources, from the simulation traces and from the
hardware runs; the 32 figures of the paper are included with a manifest.
`docs/FFT.md` explains the 512-point FFT down to its block diagram, `docs/MODEL_COMPOSER.md` drives the estimator from
Simulink signal sources in Vitis Model Composer and from a signal generator inside the fabric, and `make smoke` checks
the whole repository in seconds (about four minutes more when Icarus Verilog is installed and runs the testbenches). Not done: simulation with another simulator, running the MATLAB, Simulink and Vivado
simulator parts of the Model Composer pack (there is no MATLAB or Vivado where this repository was written), Vivado
synthesis and timing on the paper's Artix-7, power. The numbers of the paper are quoted as *paper*; everything measured
here is *model*, *RTL simulation* or a *hardware run* of the open-source tools, and uses synthetic signals.

| Part | Where | State |
|---|---|---|
| Floating-point references, fixed-point models, schedule model | `python/btpsd/` | tested |
| Reference RTL (rotator, butterfly, FFT core, PSD and bispectrum engines) | `rtl/` | simulated (Icarus Verilog), lint-clean; synthesised (Yosys, 7-series cells), routed block by block (nextpnr, ECP5), FFT core simulated at gate level |
| Hardware analysis: resources per block, word-length sweep, routed timing and critical paths, clock cycles, switching activity, a crossbar experiment | `docs/HARDWARE.md`, `results/hw_*`, `fig32` to `fig37` | `make hw` (about two hours; synthesis alone seven minutes); CI job `hw-synth` resynthesises and simulates the netlist |
| Testbenches and golden vectors | `tb/`, `sim/` | 9 of 9 pass (`make sim`, CI; the wrapper testbench runs on the sources and on the bundle); 25 of 25 configurations (`make matrix`, CI) |
| Higher-order spectra: the trispectrum explained, estimated (direct, indirect, bit-accurate), its symmetry and principal domain, coupling and closed-form demonstrations, word length, an engine sketch | `docs/TRISPECTRUM.md`, `python/btpsd/trispectrum.py`, `results/hos_*`, `fig38` to `fig45` | model tested; the engine is projected from the measured bispectrum engine, not implemented |
| Synthetic data set: 14 records with known answers, bispectrum and trispectrum references, integer golden outputs | `data/synthetic/` (`data/synthetic/README.md`) | regenerated and compared by `make smoke` |
| Smoke test: files, generated sources, vectors, models, higher-order spectra, synthetic data set, Model Composer pack, lint, testbenches, figures | `python/scripts/smoke_test.py`, `make smoke` | CI job `smoke`; the Vivado simulator script `sim/xsim_smoke.sh` is not executed |
| Experiments (model on synthetic signals; RTL simulation data with provenance) | `results/` (`results/README.md`) | `make experiments` |
| Figure sheets, 45 (architecture, RTL, simulation, windows, PSD examples, bispectra, FFT, spectral study, Model Composer, hardware analysis, higher-order spectra) | `docs/figures/` (`docs/figures/README.md`) | `make figures`; byte-identical on re-runs |
| The 512-point FFT: mathematics, address map, block diagram, pass snapshots, twiddles, fixed-point accuracy | `docs/FFT.md`, `docs/figures/fig24` to `fig28` | model, Verilog, simulation traces |
| Model Composer pack: Black Box wrapper, Simulink bench with signal-generator sources, in-fabric test-signal generator and self-test | `modelcomposer/`, `docs/MODEL_COMPOSER.md`, `fig30`, `fig31` | Verilog simulated (Icarus), cycles equal the model's prediction; MATLAB, Simulink and Vivado simulator parts not executed |
| The 32 figures of the paper, with the counterpart sheet of each | `docs/paper_figures/` | manifest and rights note in its `README.md` |
| Notes on the paper (findings, candidate errata) | `docs/PAPER_NOTES.md` | |
| Paper-to-code map: sections, equations (1)-(32), tables 1-10, figures 1-32 | `docs/PAPER_TO_CODE.md` | complete |
| The ten tables of the paper, as printed | `data/` | all ten present, loaders and tests |
| Architecture, arithmetic contract, differences from the paper | `docs/ARCHITECTURE.md` | |

## Quick start

```bash
pip install -r requirements.txt     # numpy, scipy, matplotlib, pillow, pytest (tested with numpy 2.5, scipy 1.18, Python 3.13)
make test          # unit tests of the model and of the RTL transliteration
make lint          # structural check of the Verilog
make smoke         # whole-repository check in seconds; with Icarus Verilog installed it also runs the testbenches (about four minutes)
make sim           # RTL testbenches (Icarus Verilog); prints TB_RESULT: PASS/FAIL per testbench
make matrix        # both top levels against the model for 25 configurations (Icarus Verilog; about ten minutes on a CI runner)
make experiments   # results/*.csv from the models (about half a minute)
make figures       # docs/figures/* (45 sheets; fig19, fig20, fig23, fig31, fig32 to fig36 and fig38 to fig45 read results/ or data/) and the README's large plots
make hw            # synthesis, place and route, gate-level simulation, cycles, switching activity (Yosys, nextpnr, Icarus Verilog)
make hos           # higher-order spectra: experiments, the synthetic data set, fig38 to fig45, tables (a few minutes)
```

```python
import sys; sys.path.insert(0, "python")
from btpsd import estimator as E, bispectrum as B, signals as sg
from btpsd.metrics import sqnr_db

x = sg.pink(20480, seed=0)                                    # synthetic test signal
res = E.psd_fixed(x, E.HwConfig(wl=12, window="hann"))        # bit-accurate hardware model, 12-bit words
print(sqnr_db(E.psd_exact_welch(x, window="hann"), res.to_float()))

x2, _ = sg.qpc(512 * 8, coupled=True, seed=0)                 # quadratic phase coupling at (f1, f2)
re, im, S, shift = B.bispectrum_fixed(x2, B.BispecConfig(wl=12, max_bin=32))
Bxy = B.bispectrum_hw_to_float(re, im, 12, S, shift)          # 32 x 32 bispectrum, analytic scale

from btpsd import trispectrum as T
x3, _ = sg.cpc(512 * 32, coupled=True, seed=0)                # cubic phase coupling at (56, 40, 20)
pts, t2 = T.tricoherence(x3, L=512, f_max=64)                 # inner principal domain, k1 < 64
cfg = T.TrispecConfig(wl=12)                                  # bit-accurate, wide partial products
Txyz = T.trispectrum_fixed_to_float(T.trispectrum_fixed(x3, pts, cfg), "hann")
```

The Vivado script `fpga/synth_ooc.tcl` (untested) produces out-of-context utilisation and timing reports.

## Signal generators and Vitis Model Composer

`modelcomposer/` wraps the estimator as a Black Box for AMD Vitis Model Composer (formerly System Generator for DSP) and
feeds it from Simulink signal sources (Signal Generator, Sine Wave with Random Number, Chirp Signal, From Workspace) through
Gateway In blocks. Because a Black Box has no back-pressure, `bt_psd_mc` records the samples and replays them into
`bt_psd_top`. A small generator written in Verilog (`sig_gen.v`: phase accumulator, sine table, LFSR noise) does the same
job inside the fabric, so the estimator can be exercised in the Vivado simulator or on a board without MATLAB. The guide
`docs/MODEL_COMPOSER.md` has the block-by-block bench, the Black Box interface, the AMD DDS Compiler recipe, the expected
spectrum and the clock cycles to `done` (predicted by the model and equal to what the simulation prints).

```bash
python3 python/scripts/export_mc_stimulus.py --source tone   # a stimulus file and the expected spectrum words
make -C sim sg st mc mcb                                     # generator, self-test and wrapper testbenches (Icarus Verilog)
bash sim/xsim_smoke.sh sg st mc mcb                          # the same in the Vivado simulator (not executed here)
```

```matlab
>> addpath('modelcomposer/matlab'); mdl = bt_mc_build('sine'); res = bt_mc_run(mdl);   % in MATLAB started through Model Composer
```

What was run: the Verilog (Icarus Verilog, in CI) and the Python tools. What was not: the MATLAB scripts, Simulink, Model
Composer and the Vivado simulator, because none of them is available where this repository was written; the guide lists
what is established and what is not.

## Results

The two blocks below are never compared digit by digit: the paper's records are not available here, and its SQNR
formula and test signals are not fully specified (`docs/PAPER_NOTES.md`, section 2.3).

**Paper-reported** (Table 9, Artix-7, WL = 10; reproduced here as `data/paper_table9_fpga_comparison.csv`)

| Design | DSP | LUT | FF | Throughput | Frequency | Power | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Proposed estimator | 0 | 4834 | 4420 | 205 Msps (R = 0.88) | 232 MHz | 191 mW | 1252 cycles |

**Measured in this repository** (model on synthetic signals, 5 seeds, `results/`; the RTL rows are cycle counts and pass/fail results from the Icarus Verilog testbenches)

| Quantity | Value |
|---|---|
| 512-point FFT, RTL pipeline (rotator 4, butterfly 10, loop latency 12) | 196 issue cycles + 11 = 207 cycles, 4 stall cycles (schedule model); the testbench measures 207 cycles from the start edge to `done`, 209 per chunk in the FFT phase of the PSD and bispectrum top levels |
| Bispectrum engine, 32 x 32 bins (RTL simulation) | 5219 cycles per frame (FSM count 5216), plus 209 for the FFT |
| PSD segment engine (RTL simulation, serial squarer, vectors with a full-scale tail) | 115 462 cycles for 3 segments, 38.5 k per segment, of which 7.3 k are squarer cycles on average; a sequential reference engine, not comparable to the overlapped design of the paper |
| Constant-rotator ROM, tolerance 0.01 rad | 129 entries, maximum angle error 0.0097 rad, 7.6 adders per rotation on average, 512-point FFT SNR 46.6 dB at WL = 16 |
| Odd-bin accuracy of the 6-tap merge | 11.7 dB (analytic bound 11.74 dB); Table 3 of the paper reports 50.08 dB |
| PSD SQNR against the exact Welch average, WL = 10 / 12 / 16 | white 15.4 / 23.9 / 23.5 dB; pink 28.4 / 31.9 / 29.0 dB; EEG-like 28.7 / 40.0 / 44.2 dB |
| Bispectrum magnitude SQNR (coupled signal), WL = 10 / 12 / 14 / 16 / 18 | 22.7 / 34.6 / 43.1 / 52.2 / 59.6 dB |
| Serial sum-of-odds squarer, squarer pairs needed for R = 0.88 | 1.0 to 1.6 at WL = 10, 44 to 96 at WL = 16 |
| RTL against the model, 25 configurations (RTL simulation, `fig23`) | all bit-exact: PSD (16) and bispectrum (9) top levels at WL = 10 to 16, four windows, ROUND = 1 and 0, serial and multiplier squarer; with rounding the vectors reach the butterfly clamp 4 (PSD) and 13 (bispectrum) times |
| Periodic windows, equivalent noise bandwidth (bins) and peak sidelobe, rectangular / Hann / Hamming / Blackman (`fig21`) | 1.000 / 1.500 / 1.363 / 1.727 and -13.3 / -31.5 / -42.7 / -58.1 dB; the frequency-domain kernels of 1 / 3 / 3 / 5 bins are exact |
| PSD at WL = 10 on the 5120-sample records of `fig22`: SQNR against the float Welch average, EEG-like / AR(2) narrow-band / white | 27.8 / 18.1 / 12.9 dB; one LSB of the PSD word is -21.6 dB, so low-power bins quantise to zero (119 and 200 of 513 bins for the first two signals) |
| Model Composer wrapper, clock cycles to `done`: RTL simulation / model prediction (`results/rtl_mc_cycles.csv`) | PSD record, 4 chunks: 120 396 / 120 396; the same with a sample every third cycle: 124 492 / 124 492; self-test record, from reset: 109 545 / 109 545 |

Reading the table: from WL = 14 the PSD SQNR is set by the merge, not by the word length, because six taps keep
about 93 % of the interpolation kernel energy. `docs/PAPER_NOTES.md` explains this, lists what the paper leaves open,
and lists fifteen candidate errata with the printed and the expected form (one of them: the window panels of the paper's
Figs. 13-15 are drawn with symmetric windows, whose frequency-domain kernel is not the exact 3- or 5-bin kernel of Eq. 13).

## Hardware analysis

The reference RTL was put through open-source hardware flows (`docs/HARDWARE.md` explains every run; results, reports
and logs are in `results/hw_*` and `results/hw/`, with tools, versions, commands and hashes in
`results/hw_provenance.json`):

* **synthesis** for Xilinx 7-series cells with Yosys 0.33, hierarchy kept so that every cell is charged to its block:
  both top levels at WL = 10 to 16, both again with the multipliers in LUTs, and the FFT core alone at WL = 8 to 16
  (23 configurations, `make hw-synth`);
* **place and route** on a Lattice ECP5 (LFE5U-85F) with nextpnr-ecp5 0.6, block by block (12 runs, `make hw-pnr`);
* **gate-level simulation** of the synthesised FFT core (8 762 Xilinx cells) on its RTL testbench: bit-exact to the
  golden vectors, 207 clock cycles per transform, as the RTL (`make hw-gatesim`, and CI job `hw-synth` on every push);
* **clock cycles** of ten configurations, the **state timeline** and the **bit toggles of every net** of the PSD,
  bispectrum and FFT testbench runs, measured with Icarus Verilog 12.0 (`make hw-cycles hw-activity`);
* an **experiment**: the FFT core's bank crossbar written as multiplexers, simulated, synthesised and routed like the
  reference (`make hw-xbar`; the RTL in `rtl/` is not changed).

The paper's own figures come from its Vivado implementation on an Artix-7 (Table 9, drawn in `fig37`, power included)
and stay apart from these runs, which estimate no power.

<!-- hw-table: summary -->
| WL = 12 | PSD top level | bispectrum top level |
|---|---:|---:|
| LUTs / flip-flops / DSP48E1 / BRAM36 (Yosys `synth_xilinx`, 7-series cells) | 16 400 / 3 134 / 128 / 2 | 8 527 / 1 698 / 72 / 3.5 |
| the same with the multipliers in LUTs (`-nodsp`): LUTs / MUXF7, MUXF8 | 68 544 / 18 527 | 38 715 / 10 425 |
| routed Fmax on an ECP5 (LFE5U-85F, speed 6): FFT core / engine | 40.9 / 51.7 MHz (serial squarer), 52.4 MHz (multiplier) | 40.9 / 51.5 MHz |
| clock cycles per input sample, pipeline full (simulation) | 76.6 (serial squarer), 60.4 (multiplier) | 23.2 |
| input samples per second at the slower block's Fmax (derived, upper bound) | 534 k (serial), 677 k (multiplier) | 1 763 k |
| bit toggles per clock cycle over the testbench run (simulation; clock not counted) | 619 | 310 |
<!-- /hw-table -->

What the runs show:

1. **The rotators hold the multipliers**: 120 of the 128 DSP48E1 of the PSD top level. With the multipliers mapped to
   LUTs, the rotators take 53 500 LUTs instead of 3 180: the reference RTL multiplies by ROM coefficients, where the
   paper's rotators shift and add (DSP 0 in Table 9).
2. **The FFT core's bank crossbar costs what its word width says.** Its indexed part-selects (`x[k·W +: W]`) become
   shifters whose size swings from 1 080 LUTs at WL = 8 to 7 462 at WL = 14 and back to 1 928 at WL = 16, and on the
   ECP5 one of their index products, mapped to an 18 × 18 multiplier, lies on the core's critical path (24.4 ns at
   WL = 12, 72 % of it routing). Written as plain multiplexers (an experiment: same results and clock cycles in all three
   testbenches), the crossbar grows steadily with the word length, the core at WL = 12 needs 5 084 LUTs instead of 7 879,
   and its routed Fmax rises from 40.9 to 54.6 MHz (at WL = 16, where the original selects are plain shifts, the
   variant is the slower one).
3. **The engines take the clock cycles, not the FFT**: 209 cycles per 512-point transform against 38 487 per segment
   of the PSD engine (97 % of a run), which works one filter tap per three cycles; the serial squarer adds 10 cycles per
   bin at WL = 12 and 116 at WL = 16. With the pipeline full that is 76.6 clock cycles per input sample (serial
   squarer), 60.4 (multiplier squarer) and 23.2 for the bispectrum, where the paper's overlapped design reports 0.88
   samples per cycle.
4. **The FFT datapath switches while its outputs are not used**: 96 % of the rotators' bit toggles in a PSD run fall
   while the engine reads the spectra out of the FFT memory, at two thirds to three quarters of their rate during the
   transforms; nothing holds the butterfly's inputs still when the core is idle.
5. **The PSD top level does not fit the largest ECP5** as written: its two FFT cores alone need 202 of the 156
   18 × 18 multipliers of the LFE5U-85F.

The plots below are drawn large from the hardware sheets (all six sheets are in [Figures](#hardware-analysis-1)).

<!-- hw-panels -->

<img src="docs/figures/panels/fig32_a_psd_logic_map.png" width="750" alt="fig32 (a): where the LUTs of the PSD top level go, block by block (Yosys, 7-series cells, WL = 12; tile area = LUTs, hatched: LUT-RAM and shift registers)">\
`fig32` (a): where the LUTs of the PSD top level go, block by block (Yosys, 7-series cells, WL = 12; tile area = LUTs, hatched: LUT-RAM and shift registers)

<img src="docs/figures/panels/fig32_d_dsp_or_luts.png" width="752" alt="fig32 (d): LUTs per block with the multipliers on DSP48E1 slices and with -nodsp">\
`fig32` (d): LUTs per block with the multipliers on DSP48E1 slices and with -nodsp

<img src="docs/figures/panels/fig33_a_psd_luts_wl.png" width="690" alt="fig33 (a): LUTs of the PSD top level against word length, by block (×: multiplier squarer)">\
`fig33` (a): LUTs of the PSD top level against word length, by block (×: multiplier squarer)

<img src="docs/figures/panels/fig33_d_fft_crossbar.png" width="817" alt="fig33 (d): the FFT core alone at WL = 8 to 16; the crossbar block is a sawtooth, the same crossbar written as multiplexers (triangles) is not">\
`fig33` (d): the FFT core alone at WL = 8 to 16; the crossbar block is a sawtooth, the same crossbar written as multiplexers (triangles) is not

<img src="docs/figures/panels/fig34_a_fmax.png" width="714" alt="fig34 (a): maximum clock frequency of each routed block on an ECP5 (nextpnr; triangles: the multiplexer crossbar)">\
`fig34` (a): maximum clock frequency of each routed block on an ECP5 (nextpnr; triangles: the multiplexer crossbar)

<img src="docs/figures/panels/fig34_b_critical_path.png" width="754" alt="fig34 (b): the critical path of the FFT core at WL = 12, step by step">\
`fig34` (b): the critical path of the FFT core at WL = 12, step by step

<img src="docs/figures/panels/fig34_d_ecp5_share.png" width="657" alt="fig34 (d): share of the LFE5U-85F that the blocks use; the PSD top level needs 130 % of the 18 × 18 multipliers">\
`fig34` (d): share of the LFE5U-85F that the blocks use; the PSD top level needs 130 % of the 18 × 18 multipliers

<img src="docs/figures/panels/fig34_e_throughput.png" width="705" alt="fig34 (e): input samples per second at the routed clock (derived: measured cycles × routed Fmax)">\
`fig34` (e): input samples per second at the routed clock (derived: measured cycles × routed Fmax)

<img src="docs/figures/panels/fig35_a_psd_timeline.png" width="824" alt="fig35 (a): the states of one PSD run (WL = 12): the engine takes 97 % of the clock cycles">\
`fig35` (a): the states of one PSD run (WL = 12): the engine takes 97 % of the clock cycles

<img src="docs/figures/panels/fig35_e_engine_schedule.png" width="682" alt="fig35 (e): clock cycles per bin and segment of the PSD engine, by stage">\
`fig35` (e): clock cycles per bin and segment of the PSD engine, by stage

<img src="docs/figures/panels/fig35_f_cycles_per_sample.png" width="708" alt="fig35 (f): clock cycles per input sample with the pipeline full (derived from the measured states)">\
`fig35` (f): clock cycles per input sample with the pipeline full (derived from the measured states)

<img src="docs/figures/panels/fig36_a_psd_activity.png" width="854" alt="fig36 (a): toggles per clock cycle of each block over one PSD run, under its state lanes">\
`fig36` (a): toggles per clock cycle of each block over one PSD run, under its state lanes

<img src="docs/figures/panels/fig36_c_activity_by_state.png" width="788" alt="fig36 (c): toggles per clock cycle of each block in each state of the PSD run">\
`fig36` (c): toggles per clock cycle of each block in each state of the PSD run

<img src="docs/figures/panels/fig37_b_paper_power.png" width="672" alt="fig37 (b): power against throughput as printed in Table 9 of the paper (paper-reported, hollow marks)">\
`fig37` (b): power against throughput as printed in Table 9 of the paper (paper-reported, hollow marks)


<!-- /hw-panels -->

## Higher-order spectra: the bispectrum and the trispectrum

The paper estimates the power spectrum and the bispectrum. The **trispectrum** T(f1, f2, f3) is the next order: the
Fourier transform of the fourth-order cumulant. From the FFT it averages X(f1) X(f2) X(f3) X\*(f1 + f2 + f3) over the
segments and takes off the three products of pairs that a Gaussian signal also produces. Like the bispectrum it is zero
for a Gaussian signal; unlike the bispectrum it is not zero for a symmetric non-Gaussian signal (surface EMG is the usual
example), and it sees **cubic phase coupling**: four components with f1 + f2 + f3 = f4 and locked phases, such as the third
harmonic of a non-sinusoidal rhythm. `docs/TRISPECTRUM.md` explains the concept, the estimator, the symmetry and the
principal domain, the word length and a hardware engine; `python/btpsd/trispectrum.py` implements it in the repository's
arithmetic, with a bit-accurate version on the memory-based FFT; `data/synthetic` holds the test records with their
known answers, reference values and golden outputs; `make smoke` checks both orders against the theory.

What the model shows (synthetic signals; `results/hos_*.csv`):

1. **A coupling only the trispectrum sees.** Four lines, the fourth phase locked to the sum of the other three: tricoherence
   0.9997 at the coupled point over 128 segments, 0.0089 with independent phases. The locked and the unlocked record have
   the same power spectrum, and the bicoherence of neither has a peak: its largest value over the plane is 0.25 in both
   (32 segments of `data/synthetic`).
2. **Non-Gaussianity the bispectrum misses.** I.i.d. Laplacian and uniform noise have a bispectrum of zero (levels -0.04 and
   -0.00 of sigma^3) and trispectrum levels of 3.08 and -1.20 of sigma^4, their excess kurtosis 3 and -1.2.
3. **48 symmetries, one tetrahedron.** A cubic coupling estimated on the whole 64^3 cube appears at exactly its 48
   images. The inner principal domain f1 >= f2 >= |f3|, f1 + f2 + f3 <= 1/2 holds 1 908 168 of the 2 845 697
   independent points at N = 512 (the bispectrum has 22 102).
4. **One more rounding breaks the fixed point.** Rounding each partial product back to WL bits, as the bispectrum engine
   does, leaves -4.7 to 2.8 dB at WL = 12 on the coupled and EEG-like records; keeping the partial products at 2 WL bits
   gives 40.4 to 51.3 dB.
5. **A trispectrum engine is bound by its memory (projected).** Scaled from the measured bispectrum engine: a band of 32
   bins (16 Hz at 256 Hz) needs 11 440 points and 0.96 Mbit of accumulators and serves 734 EEG channels at 51.48 MHz;
   64 bins need 7.51 Mbit, about twice the block RAM of the LFE5U-85F.
6. **Resolution costs variance.** From the same 40 960 samples, the trispectrum of the EOG-like linear process is within
   0.16 (NMSE) of its closed form at 64-point segments; at 512-point segments the error is eighteen times the signal.

<!-- hos-panels -->

<img src="docs/figures/panels/fig38_d_iid_levels.png" width="662" alt="fig38 (d): flat levels of i.i.d. noise: the bispectrum sees only the skewed exponential law, the trispectrum every non-Gaussian one (bars: measured, black ticks: skewness and excess kurtosis)">\
`fig38` (d): flat levels of i.i.d. noise: the bispectrum sees only the skewed exponential law, the trispectrum every non-Gaussian one (bars: measured, black ticks: skewness and excess kurtosis)

<img src="docs/figures/panels/fig39_a_bispectrum_sectors.png" width="684" alt="fig39 (a): bicoherence of qpc_coupled over the whole (f1, f2) plane: one coupling, twelve images, one in each sector; blue: the inner and outer triangles">\
`fig39` (a): bicoherence of qpc_coupled over the whole (f1, f2) plane: one coupling, twelve images, one in each sector; blue: the inner and outer triangles

<img src="docs/figures/panels/fig39_b_trispectrum_images.png" width="573" alt="fig39 (b): tricoherence above 0.5 on the whole 64³ grid: exactly the 48 images of one cubic coupling; the ring marks the one inside the inner domain">\
`fig39` (b): tricoherence above 0.5 on the whole 64³ grid: exactly the 48 images of one cubic coupling; the ring marks the one inside the inner domain

<img src="docs/figures/panels/fig39_c_inner_domain.png" width="566" alt="fig39 (c): the inner principal domain of the trispectrum, a tetrahedron of volume 1/72; grey: the Gaussian face f3 = -f2">\
`fig39` (c): the inner principal domain of the trispectrum, a tetrahedron of volume 1/72; grey: the Gaussian face f3 = -f2

<img src="docs/figures/panels/fig39_d_points_vs_n.png" width="726" alt="fig39 (d): independent points per segment against the FFT size: N/2 + 1, about N²/12 and about N³/48">\
`fig39` (d): independent points per segment against the FFT size: N/2 + 1, about N²/12 and about N³/48

<img src="docs/figures/panels/fig40_b_bicoherence_qpc.png" width="667" alt="fig40 (b1): bicoherence of qpc_coupled: the quadratic coupling at (104, 32) and its mirror">\
`fig40` (b1): bicoherence of qpc_coupled: the quadratic coupling at (104, 32) and its mirror

<img src="docs/figures/panels/fig40_c_tricoherence_cpc.png" width="662" alt="fig40 (c1): tricoherence of cpc_coupled on the slice k3 = 20: the cubic coupling at (56, 40) and its mirror; the bispectrum of the same record shows nothing">\
`fig40` (c1): tricoherence of cpc_coupled on the slice k3 = 20: the cubic coupling at (56, 40) and its mirror; the bispectrum of the same record shows nothing

<img src="docs/figures/panels/fig40_d_slices.png" width="581" alt="fig40 (d): four slices of the tricoherence cube of cpc_coupled; only the slice k3 = 20 lights up">\
`fig40` (d): four slices of the tricoherence cube of cpc_coupled; only the slice k3 = 20 lights up

<img src="docs/figures/panels/fig40_e_detection.png" width="774" alt="fig40 (e): coherence at the coupling point against the number of segments: coupled stays at 1, uncoupled falls as 1/K">\
`fig40` (e): coherence at the coupling point against the number of segments: coupled stays at 1, uncoupled falls as 1/K

<img src="docs/figures/panels/fig41_c_resolution.png" width="733" alt="fig41 (c): error against the closed form for the same 40 960 samples: finer frequency resolution costs the trispectrum far more than the bispectrum">\
`fig41` (c): error against the closed form for the same 40 960 samples: finer frequency resolution costs the trispectrum far more than the bispectrum

<img src="docs/figures/panels/fig42_eeg_cubic_overview.png" width="668" alt="fig42: |T| of eeg_cubic on the slice k3 = 20, fixed-point model at WL = 14 (Hann window): the third harmonic&#x27;s lock at (20, 20)">\
`fig42`: |T| of eeg_cubic on the slice k3 = 20, fixed-point model at WL = 14 (Hann window): the third harmonic's lock at (20, 20)

<img src="docs/figures/panels/fig43_c_trispectrum_wl.png" width="709" alt="fig43 (c): bit-accurate trispectrum against floating point: narrow partial products (dotted, the bispectrum engine&#x27;s rounding) against wide ones">\
`fig43` (c): bit-accurate trispectrum against floating point: narrow partial products (dotted, the bispectrum engine's rounding) against wide ones

<img src="docs/figures/panels/fig44_d_channels.png" width="710" alt="fig44 (d): EEG channels at 256 Hz that one engine serves, against the band (trispectrum engine: projected)">\
`fig44` (d): EEG channels at 256 Hz that one engine serves, against the band (trispectrum engine: projected)

<img src="docs/figures/panels/fig45_b_reference_vs_theory.png" width="687" alt="fig45 (b): reference values of data/synthetic against the closed forms: 64-point segments settle on the diagonal, 512-point ones scatter">\
`fig45` (b): reference values of data/synthetic against the closed forms: 64-point segments settle on the diagonal, 512-point ones scatter


<!-- /hos-panels -->

## Figures

The 45 sheets in `docs/figures/` (PNG for reading, SVG for editing) are drawn by `python/scripts/make_*.py`; each one is
based on the model, on the Verilog sources, on the simulation traces or on the hardware runs, never on a mixture on one number
(`docs/figures/README.md` lists script and basis of every sheet). The paper's own figures are in `docs/paper_figures/`
(manifest and rights note in that folder's `README.md`).

The plots of signals, spectra and bispectra are shown a second time below their sheets, one plot per row and drawn
large with readable labels by `python/scripts/make_readme_panels.py` (`docs/figures/panels/`, same data and curves as the
sheet); the paper's figures of the recorded signals are shown the same way at the end. Click a figure to open it at full
resolution.

### Architecture and datapath

![System overview](docs/figures/fig01_system_overview.png)\
`fig01` system overview

Plots (b) and (c) of `fig01`, drawn large:

<img src="docs/figures/panels/fig01_b_psd.png" width="772" alt="fig01 (b): PSD of a synthetic record, the floating-point Welch average and the model at WL = 12">\
`fig01` (b): PSD of a synthetic record, the floating-point Welch average and the model at WL = 12

<img src="docs/figures/panels/fig01_c_bispectrum.png" width="569" alt="fig01 (c): |B(f1, f2)| in dB of the same kind of record, model at WL = 14">\
`fig01` (c): |B(f1, f2)| in dB of the same kind of record, model at WL = 14

![Memory FFT architecture](docs/figures/fig02_memory_fft_architecture.png)\
`fig02` memory-based FFT architecture

![Bank address map](docs/figures/fig09_bank_address_map.png)\
`fig09` conflict-free bank and row map

![FFT schedule](docs/figures/fig10_fft_schedule.png)\
`fig10` schedule, latency and the pass 0 to 1 stall

### Reference RTL

Structure read from the Verilog; timing and cycle counts from the Icarus Verilog simulation.

![RTL hierarchy](docs/figures/fig15_rtl_hierarchy.png)\
`fig15` module hierarchy and interfaces

![Top-level state machines](docs/figures/fig16_fsm_top_levels.png)\
`fig16` state machines of the top levels and the FFT core

![Engine state machines](docs/figures/fig17_fsm_engines.png)\
`fig17` state machines of the PSD and bispectrum engines

![Pipeline timing](docs/figures/fig18_pipeline_timing.png)\
`fig18` rotator and butterfly pipelines, write-back hazard and slack

![Interface timing](docs/figures/fig19_interface_timing.png)\
`fig19` simulated waveforms of the FFT core and the squarer

![Cycle budget](docs/figures/fig20_cycle_budget.png)\
`fig20` simulated cycles per state and per phase

![RTL configuration matrix](docs/figures/fig23_rtl_config_matrix.png)\
`fig23` the 25 simulated configurations of the two top levels, each bit-exact to the model

### Model results

Computed by the Python model on synthetic signals.

![Word-length study](docs/figures/fig12_wordlength_study.png)\
`fig12` word-length and error budget

![Bispectrum atlas](docs/figures/fig13_bispectrum_atlas.png)\
`fig13` 2-D bispectrum atlas, three windows

The twelve maps of `fig13`, drawn large (colour: |B(f1, f2)| in dB relative to the peak of the floating-point estimator with the same window; rings: the coupled bin pairs of the signal; SQNR: model against the floating-point estimator):

<img src="docs/figures/panels/fig13_eeg_overview.png" width="672" alt="fig13 EEG-like with a phase-locked harmonic: overview, Hann window">\
`fig13` EEG-like with a phase-locked harmonic: overview, Hann window

<img src="docs/figures/panels/fig13_eeg_rect.png" width="650" alt="fig13 EEG-like with a phase-locked harmonic: zoom, rectangular window">\
`fig13` EEG-like with a phase-locked harmonic: zoom, rectangular window

<img src="docs/figures/panels/fig13_eeg_hann.png" width="650" alt="fig13 EEG-like with a phase-locked harmonic: zoom, Hann window">\
`fig13` EEG-like with a phase-locked harmonic: zoom, Hann window

<img src="docs/figures/panels/fig13_eeg_hamming.png" width="650" alt="fig13 EEG-like with a phase-locked harmonic: zoom, Hamming window">\
`fig13` EEG-like with a phase-locked harmonic: zoom, Hamming window

<img src="docs/figures/panels/fig13_qpc_overview.png" width="672" alt="fig13 quadratic phase coupling: overview, Hann window">\
`fig13` quadratic phase coupling: overview, Hann window

<img src="docs/figures/panels/fig13_qpc_rect.png" width="656" alt="fig13 quadratic phase coupling: zoom, rectangular window">\
`fig13` quadratic phase coupling: zoom, rectangular window

<img src="docs/figures/panels/fig13_qpc_hann.png" width="656" alt="fig13 quadratic phase coupling: zoom, Hann window">\
`fig13` quadratic phase coupling: zoom, Hann window

<img src="docs/figures/panels/fig13_qpc_hamming.png" width="656" alt="fig13 quadratic phase coupling: zoom, Hamming window">\
`fig13` quadratic phase coupling: zoom, Hamming window

<img src="docs/figures/panels/fig13_pink_overview.png" width="672" alt="fig13 pink noise, no coupling: overview, Hann window">\
`fig13` pink noise, no coupling: overview, Hann window

<img src="docs/figures/panels/fig13_pink_rect.png" width="646" alt="fig13 pink noise, no coupling: zoom, rectangular window">\
`fig13` pink noise, no coupling: zoom, rectangular window

<img src="docs/figures/panels/fig13_pink_hann.png" width="646" alt="fig13 pink noise, no coupling: zoom, Hann window">\
`fig13` pink noise, no coupling: zoom, Hann window

<img src="docs/figures/panels/fig13_pink_hamming.png" width="646" alt="fig13 pink noise, no coupling: zoom, Hamming window">\
`fig13` pink noise, no coupling: zoom, Hamming window

![Window responses](docs/figures/fig21_window_responses.png)\
`fig21` the four windows: kernels, responses, figures of merit

![PSD examples](docs/figures/fig22_psd_examples.png)\
`fig22` records and WL = 10 PSD against the float Welch average

The records and PSDs of `fig22`, drawn large:

<img src="docs/figures/panels/fig22_a_record.png" width="803" alt="fig22 (a) EEG-like: the record">\
`fig22` (a) EEG-like: the record

<img src="docs/figures/panels/fig22_a_psd.png" width="815" alt="fig22 (a) EEG-like: PSD of the model at WL = 10 against the floating-point Welch average">\
`fig22` (a) EEG-like: PSD of the model at WL = 10 against the floating-point Welch average

<img src="docs/figures/panels/fig22_b_record.png" width="803" alt="fig22 (b) AR(2) narrow-band: the record">\
`fig22` (b) AR(2) narrow-band: the record

<img src="docs/figures/panels/fig22_b_psd.png" width="816" alt="fig22 (b) AR(2) narrow-band: PSD">\
`fig22` (b) AR(2) narrow-band: PSD

<img src="docs/figures/panels/fig22_c_record.png" width="803" alt="fig22 (c) white noise: the record">\
`fig22` (c) white noise: the record

<img src="docs/figures/panels/fig22_c_psd.png" width="815" alt="fig22 (c) white noise: PSD">\
`fig22` (c) white noise: PSD

### The FFT

Explained step by step in [`docs/FFT.md`](docs/FFT.md).

![FFT index space](docs/figures/fig24_fft_index_space.png)\
`fig24` index cubes, address digits, bank map, factorisation

![FFT pass snapshots](docs/figures/fig25_fft_pass_snapshots.png)\
`fig25` memory contents after the load and after each pass

![FFT core block diagram](docs/figures/fig26_fft_core_blocks.png)\
`fig26` block diagram of the FFT core at signal level, butterfly pipeline

![Twiddle atlas](docs/figures/fig27_twiddle_atlas.png)\
`fig27` twiddle factors of each pass, rotation counts, ROM error

![FFT accuracy](docs/figures/fig28_fft_accuracy.png)\
`fig28` fixed-point accuracy against word length, rounding and per-pass error

![Spectral study](docs/figures/fig29_spectral_study.png)\
`fig29` tone between bins, leakage, two-tone resolution, the hardware model against the exact Welch average

The plots of `fig29`, drawn large (the numbers in the cards of the sheet are not repeated here):

<img src="docs/figures/panels/fig29_a_tone_zoom.png" width="841" alt="fig29 (a) a tone between two bins: bins 276 to 326">\
`fig29` (a) a tone between two bins: bins 276 to 326

<img src="docs/figures/panels/fig29_a_tone_band.png" width="860" alt="fig29 (a) a tone between two bins: the whole one-sided band">\
`fig29` (a) a tone between two bins: the whole one-sided band

<img src="docs/figures/panels/fig29_b_leakage.png" width="792" alt="fig29 (b) leakage floor against tone position (solid: hardware, dashed: exact)">\
`fig29` (b) leakage floor against tone position (solid: hardware, dashed: exact)

<img src="docs/figures/panels/fig29_c_equal.png" width="714" alt="fig29 (c) resolving two tones of equal amplitude: valley depth between the peaks">\
`fig29` (c) resolving two tones of equal amplitude: valley depth between the peaks

<img src="docs/figures/panels/fig29_c_20db.png" width="718" alt="fig29 (c) resolving two tones, the second 20 dB lower: valley depth between the peaks">\
`fig29` (c) resolving two tones, the second 20 dB lower: valley depth between the peaks

<img src="docs/figures/panels/fig29_d_averaging.png" width="770" alt="fig29 (d) averaging: spread of the PSD estimate of white noise, Hann window">\
`fig29` (d) averaging: spread of the PSD estimate of white noise, Hann window

### Model Composer

Explained in [`docs/MODEL_COMPOSER.md`](docs/MODEL_COMPOSER.md).

![Model Composer bench](docs/figures/fig30_mc_test_bench.png)\
`fig30` the Simulink bench, how a run is checked, the Black Box interface

![Wrapper and generator](docs/figures/fig31_mc_wrapper_generator.png)\
`fig31` record-and-replay wrapper, predicted cycle timeline, in-fabric generator and its spectrum

Plots (d) and (e) of `fig31`, drawn large:

<img src="docs/figures/panels/fig31_d_record.png" width="850" alt="fig31 (d) the self-test record of the in-fabric generator (first 160 samples)">\
`fig31` (d) the self-test record of the in-fabric generator (first 160 samples)

<img src="docs/figures/panels/fig31_e_spectrum.png" width="836" alt="fig31 (e) its spectrum: exact Welch average, floating-point six-tap merge and the model&#x27;s words">\
`fig31` (e) its spectrum: exact Welch average, floating-point six-tap merge and the model's words

Also in `docs/figures/`: `fig03` radix-8 butterfly network, `fig04` segment merge, `fig05` six-tap filter, `fig06`
rotator, `fig07` window, squarer and accumulator, `fig08` bispectrum datapath, `fig11` fractional-delay kernels,
`fig14` bispectrum views.

### Hardware analysis

Drawn from the hardware runs (`docs/HARDWARE.md`); their plots are shown large in [Hardware analysis](#hardware-analysis).

![Resources per block](docs/figures/fig32_hw_floorplan.png)\
`fig32` where the logic goes: the LUTs of both top levels by block, each resource shared out, DSP slices or LUTs

![Resources against word length](docs/figures/fig33_hw_wordlength.png)\
`fig33` LUTs, flip-flops and DSP slices against word length, the FFT core's crossbar and the multiplexer experiment

![Routed timing](docs/figures/fig34_hw_timing.png)\
`fig34` routed Fmax on an ECP5, the critical path step by step, logic and routing, share of the device, throughput

![Clock cycles](docs/figures/fig35_hw_cycles.png)\
`fig35` state timelines, the PSD engine's cycles per bin, cycles per input sample

![Switching activity](docs/figures/fig36_hw_activity.png)\
`fig36` toggles per cycle of each block over the runs and per state, when the FFT blocks switch, RAM write ports

![Table 9 of the paper](docs/figures/fig37_paper_table9.png)\
`fig37` Table 9 of the paper, drawn (paper-reported values only)

### Higher-order spectra

Drawn from the model on the records of `data/synthetic` and from `results/hos_*.csv` (`docs/TRISPECTRUM.md`); their plots
are shown large in [Higher-order spectra](#higher-order-spectra-the-bispectrum-and-the-trispectrum).

![The family of spectra](docs/figures/fig38_hos_family.png)\
`fig38` moment, cumulant and spectrum of order 2, 3 and 4 side by side; the interacting frequencies; four i.i.d. laws and
their flat levels

![Symmetry and principal domains](docs/figures/fig39_hos_domains.png)\
`fig39` the 12 sectors of the bispectrum and the 48 images of a trispectral coupling, the inner tetrahedron, points per
segment against N, the Gaussian face

![Phase coupling](docs/figures/fig40_hos_coupling.png)\
`fig40` quadratic coupling in the bispectrum, cubic coupling in the trispectrum, slices of the cube, detection against the
number of segments, the EEG-like harmonics

![Closed forms](docs/figures/fig41_hos_closed_forms.png)\
`fig41` linear processes against their closed-form bispectrum and trispectrum, and the error against the frequency
resolution

![Trispectrum atlas](docs/figures/fig42_trispectrum_atlas.png)\
`fig42` trispectrum atlas of the fixed-point model: four records, three windows (the counterpart of `fig13`)

![Word length](docs/figures/fig43_hos_wordlength.png)\
`fig43` the paper's Table 10, the model's bispectrum and trispectrum against word length, register widths, where the narrow
datapath fails

![Trispectrum engine](docs/figures/fig44_trispectrum_engine.png)\
`fig44` a trispectrum engine on the memory-based FFT: block diagram and projected memory, cycles and channels

![Synthetic data set](docs/figures/fig45_synthetic_dataset.png)\
`fig45` the synthetic data set: the records, their references against the closed forms, coherence at the designed points,
the files

### Recorded signals from the paper

Figs. 18 to 20 and 24 to 32 of the paper: the recorded EEG-1, EOG-1 and EMG-1 signals, their PSDs and their bispectra
with the rectangular, Hann and Hamming windows, cut into their single plots (`docs/paper_figures/panels/`). They are the
paper's figures (paper-reported, not produced by this repository); the uncut figures and their rights note are in
`docs/paper_figures/`.

#### EEG-1

<img src="docs/paper_figures/panels/paperfig18_a_signal.jpg" width="880" alt="Paper Fig. 18: the recorded EEG-1 signal">\
Paper Fig. 18: the recorded EEG-1 signal

<img src="docs/paper_figures/panels/paperfig18_b_psd.jpg" width="880" alt="Paper Fig. 18: PSD of EEG-1: 64-bit floating-point periodogram, the proposed Blackman-Tukey estimator at WL = 10 and a floating-point ARMA(18,20) estimator">\
Paper Fig. 18: PSD of EEG-1: 64-bit floating-point periodogram, the proposed Blackman-Tukey estimator at WL = 10 and a floating-point ARMA(18,20) estimator

<img src="docs/paper_figures/panels/paperfig24_a_cumulant.jpg" width="640" alt="Paper Fig. 24: EEG-1, rectangular window: third-order cumulant">\
Paper Fig. 24: EEG-1, rectangular window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig24_b_magnitude.jpg" width="640" alt="Paper Fig. 24: EEG-1, rectangular window: bispectrum magnitude">\
Paper Fig. 24: EEG-1, rectangular window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig24_c_phase.jpg" width="640" alt="Paper Fig. 24: EEG-1, rectangular window: bispectrum phase">\
Paper Fig. 24: EEG-1, rectangular window: bispectrum phase

<img src="docs/paper_figures/panels/paperfig25_a_cumulant.jpg" width="640" alt="Paper Fig. 25: EEG-1, Hann window: third-order cumulant">\
Paper Fig. 25: EEG-1, Hann window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig25_b_magnitude.jpg" width="640" alt="Paper Fig. 25: EEG-1, Hann window: bispectrum magnitude">\
Paper Fig. 25: EEG-1, Hann window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig25_c_phase.jpg" width="640" alt="Paper Fig. 25: EEG-1, Hann window: bispectrum phase">\
Paper Fig. 25: EEG-1, Hann window: bispectrum phase

<img src="docs/paper_figures/panels/paperfig26_a_cumulant.jpg" width="640" alt="Paper Fig. 26: EEG-1, Hamming window: third-order cumulant">\
Paper Fig. 26: EEG-1, Hamming window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig26_b_magnitude.jpg" width="640" alt="Paper Fig. 26: EEG-1, Hamming window: bispectrum magnitude">\
Paper Fig. 26: EEG-1, Hamming window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig26_c_phase.jpg" width="640" alt="Paper Fig. 26: EEG-1, Hamming window: bispectrum phase">\
Paper Fig. 26: EEG-1, Hamming window: bispectrum phase

#### EOG-1

<img src="docs/paper_figures/panels/paperfig19_a_signal.jpg" width="880" alt="Paper Fig. 19: the recorded EOG-1 signal">\
Paper Fig. 19: the recorded EOG-1 signal

<img src="docs/paper_figures/panels/paperfig19_b_psd.jpg" width="880" alt="Paper Fig. 19: PSD of EOG-1: 64-bit floating-point periodogram, the proposed Blackman-Tukey estimator at WL = 10 and a floating-point ARMA(18,20) estimator">\
Paper Fig. 19: PSD of EOG-1: 64-bit floating-point periodogram, the proposed Blackman-Tukey estimator at WL = 10 and a floating-point ARMA(18,20) estimator

<img src="docs/paper_figures/panels/paperfig27_a_cumulant.jpg" width="640" alt="Paper Fig. 27: EOG-1, rectangular window: third-order cumulant">\
Paper Fig. 27: EOG-1, rectangular window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig27_b_magnitude.jpg" width="640" alt="Paper Fig. 27: EOG-1, rectangular window: bispectrum magnitude">\
Paper Fig. 27: EOG-1, rectangular window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig27_c_phase.jpg" width="640" alt="Paper Fig. 27: EOG-1, rectangular window: bispectrum phase">\
Paper Fig. 27: EOG-1, rectangular window: bispectrum phase

<img src="docs/paper_figures/panels/paperfig28_a_cumulant.jpg" width="640" alt="Paper Fig. 28: EOG-1, Hann window: third-order cumulant">\
Paper Fig. 28: EOG-1, Hann window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig28_b_magnitude.jpg" width="640" alt="Paper Fig. 28: EOG-1, Hann window: bispectrum magnitude">\
Paper Fig. 28: EOG-1, Hann window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig28_c_phase.jpg" width="640" alt="Paper Fig. 28: EOG-1, Hann window: bispectrum phase">\
Paper Fig. 28: EOG-1, Hann window: bispectrum phase

<img src="docs/paper_figures/panels/paperfig29_a_cumulant.jpg" width="640" alt="Paper Fig. 29: EOG-1, Hamming window: third-order cumulant">\
Paper Fig. 29: EOG-1, Hamming window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig29_b_magnitude.jpg" width="640" alt="Paper Fig. 29: EOG-1, Hamming window: bispectrum magnitude">\
Paper Fig. 29: EOG-1, Hamming window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig29_c_phase.jpg" width="640" alt="Paper Fig. 29: EOG-1, Hamming window: bispectrum phase">\
Paper Fig. 29: EOG-1, Hamming window: bispectrum phase

#### EMG-1

<img src="docs/paper_figures/panels/paperfig20_a_signal.jpg" width="880" alt="Paper Fig. 20: the recorded EMG-1 signal">\
Paper Fig. 20: the recorded EMG-1 signal

<img src="docs/paper_figures/panels/paperfig20_b_psd.jpg" width="880" alt="Paper Fig. 20: PSD of EMG-1: 64-bit floating-point periodogram, the proposed Blackman-Tukey estimator at WL = 10 and a floating-point ARMA(18,20) estimator">\
Paper Fig. 20: PSD of EMG-1: 64-bit floating-point periodogram, the proposed Blackman-Tukey estimator at WL = 10 and a floating-point ARMA(18,20) estimator

<img src="docs/paper_figures/panels/paperfig30_a_cumulant.jpg" width="640" alt="Paper Fig. 30: EMG-1, rectangular window: third-order cumulant">\
Paper Fig. 30: EMG-1, rectangular window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig30_b_magnitude.jpg" width="640" alt="Paper Fig. 30: EMG-1, rectangular window: bispectrum magnitude">\
Paper Fig. 30: EMG-1, rectangular window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig30_c_phase.jpg" width="640" alt="Paper Fig. 30: EMG-1, rectangular window: bispectrum phase">\
Paper Fig. 30: EMG-1, rectangular window: bispectrum phase

<img src="docs/paper_figures/panels/paperfig31_a_cumulant.jpg" width="640" alt="Paper Fig. 31: EMG-1, Hann window: third-order cumulant">\
Paper Fig. 31: EMG-1, Hann window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig31_b_magnitude.jpg" width="640" alt="Paper Fig. 31: EMG-1, Hann window: bispectrum magnitude">\
Paper Fig. 31: EMG-1, Hann window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig31_c_phase.jpg" width="640" alt="Paper Fig. 31: EMG-1, Hann window: bispectrum phase">\
Paper Fig. 31: EMG-1, Hann window: bispectrum phase

<img src="docs/paper_figures/panels/paperfig32_a_cumulant.jpg" width="640" alt="Paper Fig. 32: EMG-1, Hamming window: third-order cumulant">\
Paper Fig. 32: EMG-1, Hamming window: third-order cumulant

<img src="docs/paper_figures/panels/paperfig32_b_magnitude.jpg" width="640" alt="Paper Fig. 32: EMG-1, Hamming window: bispectrum magnitude">\
Paper Fig. 32: EMG-1, Hamming window: bispectrum magnitude

<img src="docs/paper_figures/panels/paperfig32_c_phase.jpg" width="640" alt="Paper Fig. 32: EMG-1, Hamming window: bispectrum phase">\
Paper Fig. 32: EMG-1, Hamming window: bispectrum phase

## Repository layout

```text
python/btpsd/        models: fixedpoint, windows, fdfilter, reference (Welch), cordic (rotator ROM), r8fft + schedule,
                     squarer, estimator (PSD), bispectrum, rtlmodel (transliteration of the RTL), vectors, signals,
                     metrics, paperdata, rtlparse (reads the Verilog), viz; fftstudy, spectralstudy (the studies behind
                     fig24 to fig29); mcmodel, siggen (Model Composer wrapper and test-signal generator); smoke;
                     hwreport (reads the Yosys and nextpnr reports); trispectrum (fourth order, principal domain,
                     bit-accurate), synthetic (the data set of data/synthetic)
python/tests/        660 tests: model, RTL transliteration, structure of the Verilog, simulation results, figure data,
                     configuration matrix, Model Composer pack and its guide, smoke test, the README's large plots,
                     the hardware runs, the higher-order spectra and the synthetic data set, the licence and the citation
python/scripts/      run_experiments; make_diagrams_a/b/c, make_plots, make_rtl_figures, make_sim_figures,
                     make_signal_figures, make_fft_figures, make_spectral_figures, make_mc_figures, make_hw_figures (the
                     figure sheets); make_readme_panels (the large single plots of this README); make_hw_tables;
                     run_hw_synth, run_hw_pnr, run_hw_gatesim, run_hw_cycles, run_hw_activity (+ vcd_activity.c),
                     run_hw_xbar_variant, hw_provenance (the hardware runs, docs/HARDWARE.md);
                     run_hos_experiments, make_hos_figures, make_hos_tables, gen_synthetic (higher-order spectra,
                     docs/TRISPECTRUM.md, data/synthetic);
                     run_rtl_matrix (25 configurations against the model); smoke_test;
                     ingest_ci_traces, ingest_ci_matrix (simulation output -> results/);
                     gen_mc, export_mc_stimulus, compare_mc_result (Model Composer pack);
                     measure_paper_window_stems; gen_cru_rom, gen_rtl, gen_vectors, extract_paper_tables
rtl/                 Verilog-2001 reference implementation (see rtl/README.md)
modelcomposer/       Black Box wrapper, in-fabric signal generator and self-test (hdl/), Simulink bench scripts (matlab/);
                     see its README.md and docs/MODEL_COMPOSER.md
tb/                  nine self-checking testbenches (six for the estimator, three for the Model Composer pack)
sim/                 Makefile for Icarus Verilog (all, matrix), xsim_smoke.sh for the Vivado simulator (not executed),
                     golden vectors (sim/vectors, see its README.md)
scripts/lint_rtl.py  structural check of the Verilog sources
fpga/                out-of-context Vivado synthesis script (untested; the open-source runs are in results/hw*)
data/                the ten tables of the paper as printed, values read from its figures, generated ROM tables;
                     synthetic/: 14 test records with known answers, references and golden outputs
results/             model experiments (provenance.json), RTL simulation data (rtl_*.csv, rtl_sim_provenance.json),
                     hardware runs (hw_*.csv, hw/: Yosys and nextpnr reports, logs, raw activity counts; hw_provenance.json),
                     higher-order spectra (hos_*.csv, hos_provenance.json)
docs/                ARCHITECTURE.md, FFT.md, HARDWARE.md, MODEL_COMPOSER.md, PAPER_NOTES.md, PAPER_TO_CODE.md, TRISPECTRUM.md,
                     figures/ (45 sheets; panels/: their plots drawn large), paper_figures/ (32; panels/: Figs. 18-20 and 24-32
                     cut into plots)
CITATION.cff         how to cite this repository (author: Abdolvahab Khalili Sadaghiani) and the article it implements
LICENSE              MIT License for the repository's own files (the article's figures in docs/paper_figures/ excepted)
legacy/              the original files of the repository, unchanged (legacy/README.md)
```

The original files of the repository are kept unchanged in `legacy/`; the maintained sources are the ones listed in
`rtl/README.md` and `python/btpsd/`.

## Further reading

1. `docs/ARCHITECTURE.md` - dataflow, arithmetic contract shared by model and RTL, FFT schedule, differences from the
   paper's overlapped design, verification map.
2. `docs/PAPER_NOTES.md` - findings on the paper's claims, SQNR definitions, squarer throughput, candidate errata.
3. `docs/PAPER_TO_CODE.md` - every section, equation, table and figure of the paper and where it lives here.
4. `docs/figures/README.md`, `docs/paper_figures/README.md` - the 45 sheets with their basis, the paper's 32 figures.
5. `results/README.md` - which file is model output, which is RTL simulation output, and how each is produced.
6. `rtl/README.md`, `sim/vectors/README.md`, `data/README.md` - RTL files, parameters, vector formats, tables.
7. `docs/FFT.md` - the 512-point memory-based FFT: mathematics, address map, block diagram, timing, twiddles, accuracy.
8. `docs/MODEL_COMPOSER.md`, `modelcomposer/README.md` - the Black Box, the Simulink bench, the signal generators, the
   expected results and the clock cycles; what was run and what was not.
9. `docs/HARDWARE.md` - the hardware runs: resources per block, the crossbar and its experiment, routed timing and
   critical paths, gate-level simulation, clock cycles, switching activity; how to reproduce them.
10. `docs/TRISPECTRUM.md`, `data/synthetic/README.md` - the trispectrum: concept, estimator, symmetry, demonstrations,
    word length, an engine sketch; the synthetic data set and its files.

## Citation

Please cite the article that this repository implements:

> A. Khalili Sadaghiani, B. Forouzandeh, *High-performance power spectral/bispectral estimator for biomedical signal
> processing applications using novel memory-based FFT processor*, Integration, the VLSI Journal 99 (2024) 102241,
> [doi:10.1016/j.vlsi.2024.102241](https://doi.org/10.1016/j.vlsi.2024.102241).

```bibtex
@article{KhaliliSadaghiani2024,
  author  = {Khalili Sadaghiani, AbdolVahab and Forouzandeh, Behjat},
  title   = {High-performance power spectral/bispectral estimator for biomedical signal processing applications using novel memory-based {FFT} processor},
  journal = {Integration, the VLSI Journal},
  volume  = {99},
  pages   = {102241},
  year    = {2024},
  doi     = {10.1016/j.vlsi.2024.102241}
}
```

This repository is the work of Abdolvahab Khalili Sadaghiani; where you use its models, RTL, test vectors or figures,
please cite it as well:

```bibtex
@software{KhaliliSadaghiani2026,
  author  = {Khalili Sadaghiani, Abdolvahab},
  title   = {Memory-based radix-8 {FFT} power spectral and bispectral estimator: models, reference {RTL} and figures},
  url     = {https://github.com/VKHS/High-performance-power-spectral-bispectral-estimator-for-biomedical-signal-processing-applications},
  year    = {2026},
  license = {MIT}
}
```

`CITATION.cff` holds both: the repository's citation, which GitHub shows under "Cite this repository", and the article
under `references`.

## License

The code, RTL, test vectors, data files, documents and the figures drawn by this repository's scripts are released under
the [MIT License](LICENSE), copyright 2025-2026 Abdolvahab Khalili Sadaghiani.

The figures of the article in `docs/paper_figures/`, and the plots cut from them in `docs/paper_figures/panels/`, are
not covered: they are reproduced from the published article, copyright 2024 Elsevier B.V., and their re-use follows the
publisher's terms.
