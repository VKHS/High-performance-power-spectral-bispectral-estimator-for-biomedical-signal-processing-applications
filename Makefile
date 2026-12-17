# Convenience targets. Needs python3 with numpy, scipy, matplotlib, pillow, pytest (see requirements.txt);
# `make sim` additionally needs Icarus Verilog (iverilog, vvp); the hw-* targets need Yosys, nextpnr-ecp5, Icarus Verilog
# and a C compiler (on Ubuntu 24.04: apt install yosys nextpnr-ecp5 iverilog gcc).
PY ?= python3
HW = PYTHONPATH=python $(PY) python/scripts

.PHONY: help test lint smoke sim matrix vectors experiments figures check hw hw-synth hw-pnr hw-gatesim hw-cycles hw-activity hw-xbar hos synthetic

help:
	@echo "test         unit tests of the Python model and of the RTL transliteration"
	@echo "lint         structural check of the Verilog sources"
	@echo "smoke        check of the whole repository: files, generated sources, vectors, models, higher-order spectra, synthetic data set, Model Composer pack, lint, figures (about 15 s); with iverilog installed the testbenches add about 4 minutes"
	@echo "sim          RTL testbenches with Icarus Verilog (needs the golden vectors in sim/vectors)"
	@echo "matrix       RTL against the model for 25 word-length, window, rounding and squarer variants (Icarus Verilog)"
	@echo "vectors      regenerate rtl/cru_rom.v, rtl/btpsd_consts.vh and sim/vectors/*"
	@echo "experiments  regenerate results/*.csv (about half a minute)"
	@echo "figures      regenerate docs/figures/* (45 sheets; fig19, fig20, fig23, fig31, fig32 to fig36 and fig38 to fig45 read results/ or data/) and the README's large single plots"
	@echo "check        test + lint"
	@echo "hw           all hardware runs below, in order (about two hours on two cores; results/hw_*.csv, results/hw/)"
	@echo "hw-synth     Yosys synth_xilinx of 23 configurations, resources per block (about seven minutes)"
	@echo "hw-pnr       Yosys synth_ecp5 and nextpnr-ecp5 of the FFT core and the engines, 12 routed runs (about an hour)"
	@echo "hw-gatesim   gate-level simulation of the synthesised FFT core on its RTL testbench (about four minutes)"
	@echo "hw-cycles    clock cycles of 10 configurations of the two top levels (Icarus Verilog, about six minutes)"
	@echo "hw-activity  switching activity and state timeline of the PSD, bispectrum and FFT testbenches (about a minute)"
	@echo "hw-xbar      the FFT core with its crossbar written as multiplexers: simulation, synthesis, place and route (about 40 minutes)"
	@echo "hos          higher-order spectra: experiments (results/hos_*.csv), the synthetic data set, fig38 to fig45, tables (a few minutes)"
	@echo "synthetic    regenerate data/synthetic (records, bispectrum and trispectrum references, golden outputs)"

test:
	$(PY) -m pytest -q

lint:
	$(PY) scripts/lint_rtl.py

smoke:
	$(PY) python/scripts/smoke_test.py

check: test lint

sim:
	$(MAKE) -C sim -k all

matrix:
	$(MAKE) -C sim matrix

vectors:
	$(MAKE) -C sim vectors

experiments:
	$(PY) python/scripts/run_experiments.py

figures:
	$(PY) python/scripts/make_diagrams_a.py
	$(PY) python/scripts/make_diagrams_b.py
	$(PY) python/scripts/make_diagrams_c.py
	$(PY) python/scripts/make_plots.py
	$(PY) python/scripts/make_rtl_figures.py
	$(PY) python/scripts/make_sim_figures.py
	$(PY) python/scripts/make_signal_figures.py
	$(PY) python/scripts/make_fft_figures.py
	$(PY) python/scripts/make_spectral_figures.py
	$(PY) python/scripts/make_mc_figures.py
	$(PY) python/scripts/make_hw_figures.py
	$(PY) python/scripts/make_hos_figures.py
	$(PY) python/scripts/make_readme_panels.py
	$(PY) python/scripts/make_hw_tables.py
	$(PY) python/scripts/make_hos_tables.py

synthetic:
	$(PY) python/scripts/gen_synthetic.py

hos: synthetic
	$(PY) python/scripts/run_hos_experiments.py
	$(PY) python/scripts/make_hos_figures.py
	$(PY) python/scripts/make_readme_panels.py
	$(PY) python/scripts/make_hos_tables.py

hw: hw-synth hw-gatesim hw-cycles hw-activity hw-pnr hw-xbar

hw-synth:
	$(HW)/run_hw_synth.py

hw-pnr:
	$(HW)/run_hw_pnr.py

hw-gatesim:
	$(HW)/run_hw_gatesim.py

hw-cycles:
	$(HW)/run_hw_cycles.py

hw-activity:
	$(HW)/run_hw_activity.py

hw-xbar:
	$(HW)/run_hw_xbar_variant.py
