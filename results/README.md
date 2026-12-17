# Results

Everything in this folder was produced by this repository. Nothing is copied from the paper (paper-reported values are in
`data/paper_*.csv`) and nothing comes from recorded signals: the model files use synthetic signals
(`python/btpsd/signals.py`), the simulation files use the test vectors of `sim/vectors`.

## Model (synthetic signals)

Regenerate with `make experiments` (`python/scripts/run_experiments.py`, about half a minute); `provenance.json` records
the record length, the seeds and the library versions. SQNR = `10 log10(sum P_ref^2 / sum (P_ref - P_hw)^2)` in the linear
power domain with the analytic output scale (no fitting).

| File | Content | Produced by |
|---|---|---|
| `fd_merge_snr_vs_taps.csv` | odd-bin accuracy of the fractional-delay merge against the number of taps | `exp_table3_analog` |
| `sqnr_vs_wordlength.csv` | PSD SQNR against word length, ROM tolerance and signal | `exp_sqnr_vs_wl` |
| `cru_rom_tradeoff.csv` | rotator ROM size, angle error and adders against the angle tolerance | `exp_rom_tradeoff` |
| `bispectrum_sqnr_vs_wordlength.csv` | bispectrum SQNR against word length | `exp_bispectrum` |
| `fft512_cycles_vs_latency.csv` | cycles of one 512-point FFT against the pipeline latency (schedule model) | `exp_cycle_model` |
| `squarer_cycle_model.csv` | serial squarer cycles per segment and squarers needed for R = 0.88 | `exp_cycle_model` |
| `model_sqnr_wl10_synthetic.csv` | SQNR at WL = 10 for four signals and four windows | `exp_wl10_windows` |
| `model_psd_examples_wl10.csv` | the numbers printed on `docs/figures/fig22_psd_examples` (one record per signal class) | `python/scripts/make_signal_figures.py` |
| `model_fft_accuracy.csv` | SQNR of the fixed-point 512-point FFT against the exact transform for several inputs, word lengths and rounding modes, with the SQNR that the error model predicts (the `predicted` columns are formulas, not measurements) | `python/scripts/make_fft_figures.py` |
| `model_spectral_study.csv` | long-format table `study, window, model, x, y` behind `docs/figures/fig29_spectral_study` (tone between two bins, leakage against tone position, two-tone resolution, spread of the averaged estimate) | `python/scripts/make_spectral_figures.py` |

`model_psd_examples_wl10.csv`, `model_fft_accuracy.csv` and `model_spectral_study.csv` are written by the figure scripts
(`make figures`); the others by `make experiments`.

## RTL simulation

Cycle traces and counts printed by the testbenches in `tb/` during the Icarus Verilog run of the CI workflow. They are
stored by `python/scripts/ingest_ci_traces.py`; `rtl_sim_provenance.json` names the workflow run and the commit. No Python
model is involved in producing them; `python/tests/test_sim_results.py` compares them with the model formulas.

| File | Content |
|---|---|
| `rtl_sim_provenance.json` | run id and URL, commit, testbenches that passed, description of each file |
| `rtl_trace_fft512.csv` | `fft512_mem`, first transform: `ld_en`, `start`, `busy`, `done`, issue valid, pass, butterfly, state, per cycle (cycle 0 = `start` high) |
| `rtl_trace_squarer.csv` | `mag_sq_odd`, three directed examples: `start`, `busy`, `done`, inputs, product, per cycle |
| `rtl_state_occupancy.csv` | cycles per FSM state of `bt_psd_top` / `psd_engine` and `bt_bispectrum_top` / `bispectrum_engine`, from reset release to the last result |
| `rtl_squarer_wait_hist.csv` | histogram of the time `psd_engine` waits in state `W_S` per bin |
| `rtl_config_matrix.csv` | one row per configuration of `python/scripts/run_rtl_matrix.py` (25 configurations (16 PSD, 9 bispectrum): word length 10, 12, 14 and 16, the four windows, `ROUND` 0 and 1, serial squarer and multiplier): result of the top-level testbench against the model, words compared, clamped differences in the vectors |
| `rtl_config_matrix_provenance.json` | the CI run and commit that produced `rtl_config_matrix.csv`, with the meaning of its columns |
| `rtl_mc_cycles.csv` | clock cycles from the first sample (`tb_bt_psd_mc`, runs 0 and 1) or from reset (`tb_bt_psd_selftest`) to `done`, printed by the Model Composer pack testbenches; columns `testbench, run, measure, cycles`. `btpsd.mcmodel.testbench_cycle_predictions` predicts them and `python/tests/test_sim_results.py` compares the two |

The simulated engines are the sequential reference engines of this repository. Their cycle counts say nothing about the
overlapped architecture of the paper (Table 9) and are not to be compared with it.

## Hardware runs (open-source tools)

Synthesis, place and route, gate-level simulation, clock cycles and switching activity of the reference RTL, run with
Yosys 0.33, nextpnr-ecp5 0.6 and Icarus Verilog 12.0 on Ubuntu 24.04 (`make hw`, about two hours on two cores; each
part has its own target, see `Makefile`). `hw_provenance.json` records the tools, their versions, the commands and the
SHA-256 of every file below; `python/tests/test_hw_results.py` checks the tables against the reports they come from, the
cycle counts against the CI simulation and the provenance against the files. `docs/HARDWARE.md` explains the runs and
what they show; `docs/figures/fig32` to `fig36` draw them. The paper's Table 9 figures (Vivado on Artix-7, power included)
stay in `data/paper_table9_fpga_comparison.csv`, apart from these runs, which estimate no power.

| File | Content | Produced by |
|---|---|---|
| `hw_synth_xc7.csv` | one row per configuration (23): LUTs (logic, LUT-RAM, shift registers), flip-flops, CARRY4, MUXF7/8, 36-kb block RAM, DSP48E1, and the INV cells Yosys leaves (not counted as LUTs) | `run_hw_synth.py` |
| `hw_synth_xc7_blocks.csv` | the same per functional block (FFT memory, crossbar and control; butterfly; rotators; rotator ROMs; PSD engine; squarer; bispectrum engine; top level) | `run_hw_synth.py` |
| `hw/xc7/<tag>.stat.txt`, `.stat.json` | Yosys's hierarchical cell report of each configuration | `run_hw_synth.py` |
| `hw_pnr_ecp5.csv` | one row per routed run (12): block, WL, squarer, speed grade, seed, achieved Fmax against the 100 MHz target, LUT4, CCU2C, flip-flops, LUT-RAM, EBR, MULT18X18D, LUT4 sites used, the critical path (delay, logic, routing, start and end cell) | `run_hw_pnr.py` |
| `hw/ecp5/<tag>.report.json`, `.stat.txt`, `.log.txt` | nextpnr's report (Fmax, utilisation, critical paths step by step), Yosys's cell counts, the end of the nextpnr log | `run_hw_pnr.py` |
| `hw_gatesim.csv`, `hw/gatesim/fft512_mem_wl16_xc7.log` | gate-level simulation of the synthesised FFT core (Xilinx cells, Yosys's simulation models) on its RTL testbench: result, cycles, cell counts, SHA-256 of the netlist | `run_hw_gatesim.py` |
| `hw_cycles.csv` | clock cycles per state of the top level and the engine for ten configurations (WL 10 to 16, both squarers of the PSD) | `run_hw_cycles.py` |
| `hw_state_timeline.csv` | the intervals of every state register of the PSD, bispectrum and FFT testbench runs; the engines as runs of one stage, with the cycles of each state | `run_hw_activity.py` |
| `hw_activity_blocks.csv`, `hw_activity_phases.csv`, `hw_activity_windows.csv` | bit toggles of the nets of each block: over the run, per state of the run, per window of 512, 256 or 64 cycles (clock and function variables not counted) | `run_hw_activity.py` |
| `hw_memory_writes.csv` | cycles in which each RAM's write enable is high, per state of the run | `run_hw_activity.py` |
| `hw/activity/<tb>_*.csv` | the raw counts per module instance (scopes, toggles per window, write enables, phases) | `run_hw_activity.py` |
| `hw_xbar_variant.csv`, `hw/xbar/` | the experiment of `run_hw_xbar_variant.py`: the FFT core with its bank crossbar written as multiplexers (`fft512_mem_xbar_mux.patch`), its three testbenches, its synthesis at WL 8 to 16 and its routed runs at WL 10 to 16 | `run_hw_xbar_variant.py` |
| `hw_provenance.json` | tools and versions, commands, SHA-256 of every file above | `hw_provenance.py` |

## Higher-order spectra (model, synthetic signals)

The bispectrum and the trispectrum of `docs/TRISPECTRUM.md`, from `python/scripts/run_hos_experiments.py` (`make hos`, a
few minutes); `hos_provenance.json` records the library versions, the parameters, the measured bispectrum engine that the
projection starts from, and the SHA-256 of every file.

| File | Content | Produced by |
|---|---|---|
| `hos_domain_counts.csv` | independent points of the power spectrum, the bispectrum and the trispectrum against the FFT size (Burnside counts and inner domains) | `exp_domain_counts` |
| `hos_iid_levels.csv` | flat bispectrum and trispectrum levels of four i.i.d. laws against their skewness and excess kurtosis | `exp_iid_levels` |
| `hos_resolution.csv` | error of the estimates of two linear processes against their closed forms, against the segment length | `exp_resolution` |
| `hos_coupling.csv` | bicoherence and tricoherence at the coupling point against the number of segments, ten seeds | `exp_coupling` |
| `hos_sqnr_vs_wordlength.csv` | bit-accurate bispectrum and trispectrum (narrow and wide partial products) against floating point, WL = 10 to 18 | `exp_sqnr` |
| `hos_engine_projection.csv` | a trispectrum engine in the style of the RTL bispectrum engine: points, memory, cycles, channels (column `basis`: projected, or measured for the bispectrum engine's own band) | `exp_engine_projection` |
| `hos_provenance.json` | versions, parameters, the measured anchor, SHA-256 of the files above | `provenance` |

The synthetic records, reference values and golden outputs are in `data/synthetic` (`python/scripts/gen_synthetic.py`).

