# Hardware analysis of the reference RTL

The RTL of this repository was put through three open-source hardware flows. This guide says what was run, what came
out, and what it shows about the design; every number here is read from `results/hw_*` (the tables between
`hw-table` markers are written there by `python/scripts/make_hw_tables.py`, and `python/tests/test_hw_results.py` checks
them against the results). The figure sheets are `docs/figures/fig32` to `fig37`.

* **Synthesis for Xilinx 7-series cells** with Yosys 0.33 (`synth_xilinx`), hierarchy kept so that every cell can be
  charged to its block: both top levels at WL = 10, 12, 14 and 16 (the PSD with both squarers), both again with the
  multipliers in LUTs (`-nodsp`), and the FFT core alone at every WL from 8 to 16. 23 configurations, `make hw-synth`.
* **Place and route on a Lattice ECP5** (LFE5U-85F, CABGA756) with Yosys `synth_ecp5` and nextpnr-ecp5 0.6, out of
  context, block by block: the FFT core at four word lengths, three seeds and two speed grades, the PSD engine with both
  squarers, the bispectrum engine. 12 routed runs, `make hw-pnr`.
* **Simulation** with Icarus Verilog 12.0: a gate-level simulation of the synthesised FFT core on its RTL testbench
  (`make hw-gatesim`), the clock cycles of ten configurations (`make hw-cycles`), and the state timeline and switching
  activity of every net of the PSD, bispectrum and FFT testbench runs (`make hw-activity`).
* **An experiment**: the FFT core with its bank crossbar written as multiplexers, simulated, synthesised and routed like
  the reference (`make hw-xbar`); the reference RTL in `rtl/` is not changed.

The paper's Table 9 comes from its Vivado implementation on an Artix-7. This guide reports the reference RTL of this
repository, which differs from that implementation in places by design: the engines are sequential and the rotators
multiply by ROM coefficients (section 2). Switching activity is reported as bit toggles; no power is estimated. `results/hw_provenance.json` records the tools, their versions, the commands and
the SHA-256 of every result file. All runs were made on Ubuntu 24.04 with the distribution's packages
(`apt install yosys nextpnr-ecp5 iverilog`), which are also what the CI job `hw-synth` installs.

## 1. Headline numbers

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

The input samples per second are derived, not measured: the cycles per input sample of the simulation (section 6) at
the routed Fmax of the slower of the configuration's two blocks. They are an upper bound for a top level, whose own
glue logic was not routed.

## 2. Where the logic goes (`fig32`)

`synth_xilinx -family xc7 -noiopad` with the hierarchy kept; `btpsd.hwreport.expand` walks the hierarchical
`stat -json` report from the top, multiplies each module's cells by its instances along the path (the PSD top level has
two FFT cores) and charges every cell to the nearest ancestor listed in `BLOCK_OF`. The walk reproduces Yosys's design
totals exactly (it asserts this). LUTs are LUT1 to LUT6, LUT-RAM (a RAM64M is four LUTs) and shift registers; Yosys
leaves inverters as INV cells, which a vendor flow folds into the LUTs, flip-flops or DSP slices they drive, so they are
counted apart (column INV below).

LUTs / flip-flops / DSP48E1 (/ BRAM36) per block at WL = 12:

<!-- hw-table: blocks -->
| block | PSD top level | bispectrum top level | PSD top level, -nodsp |
|---|---:|---:|---:|
| FFT memory, crossbar and control | 8 170 / 452 / 4 | 4 084 / 226 / 2 | 8 184 / 452 / 0 |
| butterfly | 2 620 / 768 / 0 | 1 310 / 384 / 0 | 2 620 / 768 / 0 |
| rotators | 3 180 / 1 460 / 120 | 1 590 / 730 / 60 | 53 500 / 3 740 / 0 |
| rotator ROMs | 1 460 / 0 / 0 | 760 / 0 / 0 | 1 520 / 0 / 0 |
| PSD engine | 677 / 288 / 4 / 2 |  | 2 427 / 288 / 0 / 2 |
| squarer | 199 / 146 / 0 |  | 199 / 146 / 0 |
| bispectrum engine |  | 724 / 321 / 10 / 3 |  |
| top level | 94 / 20 / 0 | 59 / 37 / 0 / 0.5 | 94 / 20 / 0 |
<!-- /hw-table -->

* **The rotators hold the multipliers.** Each `cru_rotate` multiplies the input by two ROM coefficients (four
  products of WL × 9 bits) and the result by a 16-bit gain (two products of (WL + 10) × 16 bits): six DSP48E1 per rotator,
  20 rotators in the two cores of the PSD top level, 120 of its 128 DSP slices. From WL = 16 the gain product has 26 × 16
  bits, more than the 25 × 18 multiplier of one DSP48E1, and takes two: 160 in the rotators, 168 in all.
* **Without DSP slices the rotators explode.** With `-nodsp` they take 53 500 LUTs and 16 000 MUXF7/8 instead of
  3 180 LUTs and 120 DSP48E1 (16.8 times), and the PSD top level 68 544 LUTs. The paper's estimator is multiplierless
  (DSP 0 in Table 9) because its central rotational unit rotates by shifts and adds; the reference RTL multiplies by
  ROM coefficients, and this is where the two differ most in hardware.
* **The second biggest block is the FFT core's memory, crossbar and control**: per core about 4 000 LUTs at WL = 12, of
  which 256 are the LUT-RAM of the eight banks (RAM64M) and most of the rest the crossbar (section 3).
* The engines are small (the PSD engine 677 LUTs, four DSP slices and two 36-kb block RAMs for its accumulator and
  segment memory); the serial squarer is 199 LUTs.
* Yosys's mapping of an unchanged module varies by a few percent with the rest of the design: the rotator ROM, the same
  code in every configuration, takes 740 to 780 LUTs per core over the FFT-core sweep. Differences of that size between
  two configurations say nothing.

All 23 configurations:

<!-- hw-table: synth -->
| tag | design | WL | multipliers | LUTs | logic | LUT-RAM | SRL | FFs | CARRY4 | MUXF7/8 | BRAM36 | DSP48E1 | INV |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xc7_psd_wl10_s1` | PSD top level, serial squarer | 10 | DSP48E1 | 17 195 | 16 309 | 448 | 438 | 2 738 | 1 324 | 2 349 | 2 | 128 | 2 814 |
| `xc7_psd_wl12_s1` | PSD top level, serial squarer | 12 | DSP48E1 | 16 400 | 15 402 | 512 | 486 | 3 134 | 1 633 | 1 965 | 2 | 128 | 3 168 |
| `xc7_psd_wl14_s1` | PSD top level, serial squarer | 14 | DSP48E1 | 24 481 | 23 307 | 640 | 534 | 3 530 | 1 654 | 3 786 | 2 | 128 | 3 454 |
| `xc7_psd_wl16_s1` | PSD top level, serial squarer | 16 | DSP48E1 | 13 909 | 12 623 | 704 | 582 | 3 926 | 2 139 | 2 116 | 2.5 | 168 | 3 778 |
| `xc7_psd_wl10_s0` | PSD top level, multiplier squarer | 10 | DSP48E1 | 17 006 | 16 120 | 448 | 438 | 2 637 | 1 287 | 2 350 | 2 | 130 | 2 675 |
| `xc7_psd_wl12_s0` | PSD top level, multiplier squarer | 12 | DSP48E1 | 16 664 | 15 666 | 512 | 486 | 3 013 | 1 591 | 1 965 | 2 | 130 | 3 001 |
| `xc7_psd_wl14_s0` | PSD top level, multiplier squarer | 14 | DSP48E1 | 23 785 | 22 611 | 640 | 534 | 3 389 | 1 603 | 3 776 | 2 | 130 | 3 259 |
| `xc7_psd_wl16_s0` | PSD top level, multiplier squarer | 16 | DSP48E1 | 14 085 | 12 799 | 704 | 582 | 3 765 | 2 083 | 2 102 | 2.5 | 170 | 3 555 |
| `xc7_bsp_wl10` | bispectrum top level | 10 | DSP48E1 | 8 932 | 8 425 | 288 | 219 | 1 504 | 676 | 1 177 | 3 | 72 | 1 469 |
| `xc7_bsp_wl12` | bispectrum top level | 12 | DSP48E1 | 8 527 | 8 028 | 256 | 243 | 1 698 | 829 | 985 | 3.5 | 72 | 1 641 |
| `xc7_bsp_wl14` | bispectrum top level | 14 | DSP48E1 | 12 592 | 12 005 | 320 | 267 | 1 902 | 839 | 1 891 | 4.5 | 72 | 1 781 |
| `xc7_bsp_wl16` | bispectrum top level | 16 | DSP48E1 | 7 260 | 6 617 | 352 | 291 | 2 106 | 1 082 | 1 053 | 4.5 | 92 | 1 939 |
| `xc7_psd_wl12_s1_nodsp` | PSD top level, serial squarer | 12 | LUTs only | 68 544 | 67 546 | 512 | 486 | 5 414 | 2 557 | 18 527 | 2 | 0 | 3 247 |
| `xc7_bsp_wl12_nodsp` | bispectrum top level | 12 | LUTs only | 38 715 | 38 216 | 256 | 243 | 2 838 | 1 294 | 10 425 | 3.5 | 0 | 1 682 |
| `xc7_fft_wl8` | FFT core | 8 | DSP48E1 | 3 983 | 3 596 | 192 | 195 | 988 | 606 | 960 | 0 | 62 | 1 013 |
| `xc7_fft_wl9` | FFT core | 9 | DSP48E1 | 6 666 | 6 267 | 192 | 207 | 1 076 | 626 | 1 408 | 0 | 62 | 1 076 |
| `xc7_fft_wl10` | FFT core | 10 | DSP48E1 | 8 075 | 7 632 | 224 | 219 | 1 164 | 642 | 1 174 | 0 | 62 | 1 143 |
| `xc7_fft_wl11` | FFT core | 11 | DSP48E1 | 8 806 | 8 319 | 256 | 231 | 1 252 | 714 | 2 366 | 0 | 62 | 1 206 |
| `xc7_fft_wl12` | FFT core | 12 | DSP48E1 | 7 879 | 7 380 | 256 | 243 | 1 340 | 806 | 982 | 0 | 62 | 1 287 |
| `xc7_fft_wl13` | FFT core | 13 | DSP48E1 | 9 302 | 8 759 | 288 | 255 | 1 428 | 792 | 986 | 0 | 62 | 1 330 |
| `xc7_fft_wl14` | FFT core | 14 | DSP48E1 | 11 615 | 11 028 | 320 | 267 | 1 516 | 808 | 1 888 | 0 | 62 | 1 397 |
| `xc7_fft_wl15` | FFT core | 15 | DSP48E1 | 10 396 | 9 797 | 320 | 279 | 1 604 | 880 | 1 046 | 0 | 62 | 1 454 |
| `xc7_fft_wl16` | FFT core | 16 | DSP48E1 | 6 481 | 5 838 | 352 | 291 | 1 692 | 1 058 | 1 050 | 0 | 82 | 1 529 |
<!-- /hw-table -->

## 3. The bank crossbar (`fig33`, `fig34`)

The FFT core keeps its 512 words in eight banks and moves them through the butterfly with four selects in
`rtl/fft512_mem.v`: each bank's write data picks one of the eight butterfly outputs (`bf_yr[m_w*WL +: WL]`, and the same
for the imaginary part), each butterfly input picks one of the eight banks (`rq_all[bk*DW +: DW]`, DW = 2·WL), and the
unload port picks the bank of the requested bin (`rq_all[ul_bank_q*DW +: DW]`). These are indexed part-selects whose
offset is the index times a width. Yosys builds a shifter for each; its cost depends on the width, and it is lowest when
the width is a power of two:

<!-- hw-table: fft_sweep -->
| WL | DW | crossbar block | butterfly | rotators | rotator ROMs | FFT core | crossbar block, multiplexers | FFT core, multiplexers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 1 080 | 813 | 1 350 | 740 | 3 983 | 1 080 | 4 190 |
| 9 | 18 | 3 368 | 928 | 1 600 | 770 | 6 666 | 1 166 | 4 442 |
| 10 | 20 | 4 598 | 1 027 | 1 670 | 780 | 8 075 | 1 284 | 4 760 |
| 11 | 22 | 5 370 | 1 126 | 1 530 | 780 | 8 806 | 1 402 | 5 068 |
| 12 | 24 | 4 084 | 1 225 | 1 810 | 760 | 7 879 | 1 488 | 5 084 |
| 13 | 26 | 5 318 | 1 324 | 1 920 | 740 | 9 302 | 1 606 | 5 392 |
| 14 | 28 | 7 462 | 1 423 | 1 990 | 740 | 11 615 | 1 724 | 5 880 |
| 15 | 30 | 6 302 | 1 524 | 1 810 | 760 | 10 396 | 1 810 | 5 888 |
| 16 | 32 | 1 928 | 1 683 | 2 130 | 740 | 6 481 | 1 928 | 6 501 |
<!-- /hw-table -->

The crossbar block swings from 1 080 LUTs at WL = 8 to 7 462 at WL = 14 and back to 1 928 at WL = 16, while the
butterfly and the rotators grow steadily with the word length; it is why the PSD top level at WL = 14 needs more LUTs
than at WL = 16. On the ECP5, `synth_ecp5` maps the index products to 18 × 18 multipliers: 17 of the 101 MULT18X18D of
one core (16 write selects and the unload select), and one of them lies on the routed critical path of the core at
WL = 12 (section 4).

**Experiment.** `python/scripts/run_hw_xbar_variant.py` writes the four selects as calls of two functions with a `case`
over the eight constant slices (`results/hw/xbar/fft512_mem_xbar_mux.patch`; the same value for every index, so the same
results) and measures the variant like the reference:

* the testbenches of the FFT core, the PSD top level and the bispectrum top level pass against the golden vectors, with
  the same clock cycles (207 per transform; T_FFT and T_SEG, B_FFT and B_ENG as in CI);
* the crossbar block grows steadily with the word length (1 080 to 1 928 LUTs) and is never larger than the
  reference's; at WL = 8 and 16 the two are the same, at WL = 12 it is 1 488 LUTs instead of 4 084 and the whole core
  5 084 instead of 7 879;
* routed on the ECP5 at WL = 10, 12 and 14 it needs 84 MULT18X18D instead of 101, its critical path moves into a
  rotator, and its Fmax rises from 41.0, 40.9 and 33.2 MHz to 47.6, 54.6 and 50.9 MHz (table of section 4);
* it is not better everywhere: at WL = 16, where the reference's selects are plain shifts (84 MULT18X18D in both),
  `synth_ecp5` builds the `case` form from more LUT4 (7 525 against 5 712) and the variant routes slower (46.5 against
  54.0 MHz).

The reference RTL keeps its part-selects: it is the verified reference of this repository, and the variant is recorded
as an experiment with its measurements.

## 4. Routed timing on an ECP5 (`fig34`)

Each block is synthesised with `synth_ecp5` and placed and routed with
`nextpnr-ecp5 --85k --package CABGA756 --out-of-context --freq 100` (seed 1, speed grade 6 unless named). Out of context
means no pins or I/O buffers: the register-to-register paths set the clock. The 100 MHz target is not met by any block;
nextpnr reports the frequency it reaches (`--timing-allow-fail`). The two top levels are not routed as a whole:
`bt_psd_top` needs more 18 × 18 multipliers than the largest ECP5 has (two cores of 101 plus the engine's, against 156),
so its blocks are routed one by one; a top level runs at most as fast as its slowest block.

<!-- hw-table: pnr -->
| run | block | WL | speed | seed | Fmax (MHz) | LUT4 | CCU2C | FFs | MULT18X18D | EBR | LUT-RAM | critical path (ns) | routing | from → to |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ecp5_fft_wl10_s6_seed1` | FFT core | 10 | 6 | 1 | 41.0 | 21 137 | 1 828 | 2 752 | 101 | 10 | 160 | 24.39 | 64 % | `g_slot[4].bk` → `u_bf.d1r` |
| `ecp5_fft_wl12_s6_seed1` | FFT core | 12 | 6 | 1 | 40.9 | 13 281 | 2 011 | 3 104 | 101 | 10 | 192 | 24.44 | 72 % | `g_bank[6].m_w` → `g_bank[2].u_ram.mem.0.8` |
| `ecp5_fft_wl14_s6_seed1` | FFT core | 14 | 6 | 1 | 33.2 | 29 240 | 2 194 | 3 724 | 101 | 18 | 0 | 30.10 | 70 % | `g_slot[4].bk` → `u_bf.s1r` |
| `ecp5_fft_wl16_s6_seed1` | FFT core | 16 | 6 | 1 | 54.0 | 5 712 | 2 377 | 4 108 | 84 | 18 | 0 | 18.53 | 50 % | `g_bank[7].u_ram.mem.0.0_DOB1` → `u_bf.d1r` |
| `ecp5_fft_wl12_s6_seed2` | FFT core | 12 | 6 | 2 | 39.2 | 13 281 | 2 011 | 3 104 | 101 | 10 | 192 | 25.48 | 66 % | `g_slot[4].bk` → `u_bf.s1i` |
| `ecp5_fft_wl12_s6_seed3` | FFT core | 12 | 6 | 3 | 42.5 | 13 281 | 2 011 | 3 104 | 101 | 10 | 192 | 23.51 | 64 % | `g_slot[4].bk` → `u_bf.d1r` |
| `ecp5_fft_wl12_s8_seed1` | FFT core | 12 | 8 | 1 | 54.2 | 13 281 | 2 011 | 3 104 | 101 | 10 | 192 | 18.43 | 65 % | `g_slot[4].bk` → `u_bf.s1r` |
| `ecp5_psdeng_wl12_sqs_s6_seed1` | PSD engine, serial squarer | 12 | 6 | 1 | 51.7 | 1 472 | 388 | 570 | 2 | 4 | 0 | 19.35 | 35 % | `u_xseg.mem.0.1_DOB5` → `facc_r` |
| `ecp5_psdeng_wl16_sqs_s6_seed1` | PSD engine, serial squarer | 16 | 6 | 1 | 52.0 | 1 793 | 464 | 690 | 2 | 5 | 0 | 19.21 | 35 % | `u_xseg.mem.0.0_DOB15` → `facc_i` |
| `ecp5_psdeng_wl12_sqm_s6_seed1` | PSD engine, multiplier squarer | 12 | 6 | 1 | 52.4 | 1 176 | 316 | 449 | 4 | 4 | 0 | 19.10 | 35 % | `u_xseg.mem.0.1_DOB5` → `facc_r` |
| `ecp5_bspeng_wl12_s6_seed1` | bispectrum engine | 12 | 6 | 1 | 51.5 | 1 612 | 211 | 529 | 8 | 6 | 0 | 19.43 | 40 % | `u_sa.rdata` → `p12i` |
| `ecp5_bspeng_wl16_s6_seed1` | bispectrum engine | 16 | 6 | 1 | 50.6 | 1 946 | 247 | 633 | 8 | 8 | 0 | 19.75 | 39 % | `u_sa.rdata` → `p12i` |
| experiment | FFT core, crossbar as multiplexers | 10 | 6 | 1 | 47.6 | 5 943 |  |  | 84 |  |  | 21.02 | 47 % | `u_bf.g_tw[4].u_tw.p_ib` → `u_bf.g_tw[4].u_tw.y2r` |
| experiment | FFT core, crossbar as multiplexers | 12 | 6 | 1 | 54.6 | 7 489 |  |  | 84 |  |  | 18.31 | 39 % | `u_bf.g_tw[2].u_tw.p_ib` → `u_bf.g_tw[2].u_tw.y2r` |
| experiment | FFT core, crossbar as multiplexers | 14 | 6 | 1 | 50.9 | 8 826 |  |  | 84 |  |  | 19.66 | 42 % | `u_bf.g_tw[2].u_tw.p_ra` → `u_bf.g_tw[2].u_tw.y2r` |
| experiment | FFT core, crossbar as multiplexers | 16 | 6 | 1 | 46.5 | 7 525 |  |  | 84 |  |  | 21.48 | 48 % | `u_bf.g_tw[4].u_tw.p_ia` → `u_bf.g_tw[4].u_tw.y2i` |
<!-- /hw-table -->

* **The FFT core's critical path runs through the crossbar** at WL = 10, 12 and 14: through a read select (`g_slot[4].bk`,
  the bank of butterfly input 4) into the butterfly at WL = 10 and 14, through a write select at WL = 12. At WL = 12
  (24.4 ns) it starts at the delayed write index (`u_meta2`), forms the slot index `m_w` of bank 6 and bank 2,
  multiplies it by WL in a MULT18X18D (3.9 ns of logic), selects the butterfly output in the write multiplexer and ends
  at the LUT-RAM write port of bank 2; 72 % of the path is routing. `fig34` (b) draws it step by step. At WL = 16, where
  the selects are shifts, the critical path runs from a bank's block RAM output into the butterfly.
* The Fmax of the core follows the crossbar's size: it is lowest at WL = 14 and highest at WL = 16, where the crossbar is
  smallest.
* With the crossbar written as multiplexers (rows `experiment`) the critical path is a rotator's product and sum at every
  word length, and the core is faster at WL = 10, 12 and 14, slower at WL = 16 (section 3).
* The engines route at 50.6 to 52.4 MHz; their critical paths run from a block-RAM output into a multiply-add (the
  merge accumulator `facc` of the PSD engine, the product `p12` of the bispectrum engine). At WL = 12 the FFT core is the
  slower block of both top levels; at WL = 16 the engines are. With the multiplexer crossbar the FFT core at WL = 12
  (54.6 MHz) would be faster than both engines.
* Three seeds of the same netlist at WL = 12 give 40.9, 39.2 and 42.5 MHz, so differences of a few MHz between two
  runs say little. Speed grade 8, the faster grade of the same device, reaches 54.2 MHz.

## 5. Gate-level simulation of the synthesised FFT core

`python/scripts/run_hw_gatesim.py` synthesises `fft512_mem` at WL = 16 with `synth_xilinx -flatten`, writes the netlist
(LUT1 to LUT6, CARRY4, MUXF7/8, flip-flops, RAM64M, SRL16E, DSP48E1) and simulates it with Yosys's behavioural models of
these cells (`share/yosys/xilinx/cells_sim.v`) under the testbench of the RTL, which transforms four chunks and compares
every output word with the golden vectors of the bit-exact model. The netlist passes, bit for bit, in 207 clock cycles
per transform, as the RTL does (`results/hw_gatesim.csv`, `results/hw/gatesim/fft512_mem_wl16_xc7.log` with the netlist's
cell counts and SHA-256). The copy of the testbench compiled there leaves out its cycle trace, which reads internal
registers that have no name in a flattened netlist, and the parameter list of the instance; nothing else changes. The
CI job `hw-synth` repeats this simulation on every push.

## 6. Where the clock cycles go (`fig35`)

`python/scripts/run_hw_cycles.py` runs ten configurations of the matrix (Hann window, rounding) and reads the cycles per
state that the testbenches print. Every run passes against the model, and the WL = 12 counts are those of the CI run
(`results/rtl_state_occupancy.csv`). With the pipeline full, one chunk of 512 new samples costs the PSD top level a
load (512 cycles), an FFT (209) and one segment of the engine; one hop of 256 samples costs the bispectrum top level 256
cycles to accept them, a copy (257), an FFT (209) and one engine frame (5 219).

<!-- hw-table: cycles -->
| configuration | top level | WL | cycles of the run | input samples | engine's share | cycles per hop, pipeline full | hop (samples) | cycles per sample | PSD engine per bin: merge / window / W_S / W_ACC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `psd_wl10_hann_r1_s1` | PSD, serial squarer | 10 | 103 383 | 2 048 | 96 % | 33 878 | 512 | 66.2 | 9.5 / 17.0 / 4.9 / 1.0 |
| `psd_wl12_hann_r1_s1` | PSD, serial squarer | 12 | 119 374 | 2 048 | 97 % | 39 208 | 512 | 76.6 | 9.5 / 17.0 / 10.1 / 1.0 |
| `psd_wl14_hann_r1_s1` | PSD, serial squarer | 14 | 184 192 | 2 048 | 98 % | 60 814 | 512 | 118.8 | 9.5 / 17.0 / 31.2 / 1.0 |
| `psd_wl16_hann_r1_s1` | PSD, serial squarer | 16 | 443 536 | 2 048 | 99 % | 147 262 | 512 | 287.6 | 9.5 / 17.0 / 115.6 / 1.0 |
| `psd_wl12_hann_r1_s0` | PSD, multiplier squarer | 12 | 94 545 | 2 048 | 96 % | 30 932 | 512 | 60.4 | 9.5 / 17.0 / 2.0 / 1.0 |
| `psd_wl16_hann_r1_s0` | PSD, multiplier squarer | 16 | 94 545 | 2 048 | 96 % | 30 932 | 512 | 60.4 | 9.5 / 17.0 / 2.0 / 1.0 |
| `bsp_wl10_hann_r1` | bispectrum | 10 | 30 989 | 1 536 | 84 % | 5 941 | 256 | 23.2 |  |
| `bsp_wl12_hann_r1` | bispectrum | 12 | 30 989 | 1 536 | 84 % | 5 941 | 256 | 23.2 |  |
| `bsp_wl14_hann_r1` | bispectrum | 14 | 30 989 | 1 536 | 84 % | 5 941 | 256 | 23.2 |  |
| `bsp_wl16_hann_r1` | bispectrum | 16 | 30 989 | 1 536 | 84 % | 5 941 | 256 | 23.2 |  |
<!-- /hw-table -->

* **The engines, not the FFT, set the pace.** The FFT core needs 209 cycles per 512-point transform; the PSD engine
  takes 97 % of the cycles of a run. It works one tap at a time, three cycles per tap (set the read address, wait for
  the synchronous RAM, multiply and add): the merge spends 6 × 3 + 1 = 19 cycles per pair of bins (9.5 per bin), the
  window 5 × 3 + 2 = 17 per bin, the accumulator one.
* **The serial squarer is data-dependent and grows with the word length**: 4.9 cycles per bin at WL = 10, 10.1 at
  WL = 12, 31.2 at WL = 14 and 115.6 at WL = 16, against 2 with the multiplier squarer, whose count does not depend on
  the data or the word length.
* **The paper's R = 0.88 samples per cycle** (Table 9) belongs to its overlapped architecture; the reference engines
  are sequential by design (`docs/ARCHITECTURE.md`), at 23 to 288 cycles per input sample. `fig35` (f) draws the paper's
  value as a hollow diamond beside the measured bars and nothing is compared.

Input samples per second at the routed clock (derived as in section 1):

<!-- hw-table: throughput -->
| configuration | cycles per sample | Fmax FFT core (MHz) | Fmax engine (MHz) | slower | samples per second | with the multiplexer crossbar |
|---|---:|---:|---:|---|---:|---:|
| PSD, WL 12, serial squarer | 76.6 | 40.9 | 51.7 | FFT core | 534 k | 675 k (51.7 MHz) |
| PSD, WL 16, serial squarer | 287.6 | 54.0 | 52.0 | engine | 181 k | 162 k (46.5 MHz) |
| PSD, WL 12, multiplier squarer | 60.4 | 40.9 | 52.4 | FFT core | 677 k | 867 k (52.4 MHz) |
| bispectrum, WL 12 | 23.2 | 40.9 | 51.5 | FFT core | 1 763 k | 2 218 k (51.5 MHz) |
| bispectrum, WL 16 | 23.2 | 54.0 | 50.6 | engine | 2 182 k | 2 006 k (46.5 MHz) |
<!-- /hw-table -->

## 7. Switching activity (`fig36`)

`python/scripts/run_hw_activity.py` compiles each testbench with a module that dumps every net of the design into a named
pipe; `python/scripts/vcd_activity.c` reads the pipe while the simulation runs and counts the bit toggles (0 to 1 and 1
to 0) of every net per module instance, per window of clock cycles and per state of the run (the values of all state
registers at each clock edge), and the cycles in which each RAM's write enable is high. The testbenches still pass with
the dump attached. Not counted: the clock, and the variables of Verilog functions, which are one static copy shared by
all calls and change with every call rather than with the hardware. Memory arrays are not dumped; their traffic is the
write-enable count (`results/hw_memory_writes.csv`). Toggles are the main term of dynamic power, but not a power figure.

Toggles per clock cycle over each run:

<!-- hw-table: activity -->
| block | PSD run (WL 12) | bispectrum run (WL 12) | FFT testbench (WL 16) |
|---|---:|---:|---:|
| FFT memory, crossbar and control | 103.9 | 62.1 | 367.3 |
| butterfly | 120.5 | 53.3 | 302.2 |
| rotators | 343.3 | 157.3 | 793.1 |
| rotator ROMs | 0.4 | 1.8 | 9.5 |
| PSD engine | 44.4 |  |  |
| squarer | 2.5 |  |  |
| bispectrum engine |  | 32.5 |  |
| top level | 4.4 | 2.8 |  |
<!-- /hw-table -->

* **The FFT datapath switches while the engine reads the spectra out.** The core transforms only in T_FFT, but in the
  merge states M_* of the PSD engine, which read the transformed chunks through the unload port, the butterfly and the
  rotators switch at two thirds to three quarters of their rate in T_FFT: 96 % of the rotators' toggles of a PSD run
  fall in the merge states, 4 % in the transforms. Nothing holds the butterfly's inputs still when the core is idle; a
  clock enable or operand isolation on its input registers would remove that activity (a design change not made here).
  The bispectrum run shows the same in its engine's window stage, which reads the spectrum of each frame.
* During the window, squarer and accumulator states the FFT core is quiet (under one toggle per cycle).
* The accumulator RAM of the bispectrum engine is written in 19 % of the cycles of its run, the FFT banks in 4 %.

## 8. Table 9 of the paper, drawn (`fig37`)

`fig37` draws the paper's own comparison of thirteen estimators (Artix-7, WL = 10): LUTs, power and power-delay product
against throughput, and clock against samples per cycle. Every mark is a hollow black diamond or a hollow bar, the
paper-reported style of every sheet; the energy per sample of (b) is power / throughput of the same rows. None of it is
compared with the runs above.

## 9. Reproducing

```bash
sudo apt install yosys nextpnr-ecp5 iverilog gcc     # Ubuntu 24.04: Yosys 0.33, nextpnr-ecp5 0.6, Icarus Verilog 12.0
make hw-synth       # 23 configurations, about seven minutes
make hw-gatesim     # about four minutes
make hw-cycles      # about six minutes
make hw-activity    # about a minute
make hw-pnr         # 12 routed runs, about an hour on two cores
make hw-xbar        # the experiment, about 40 minutes
python python/scripts/hw_provenance.py                       # the record of tools, commands and hashes
python python/scripts/make_hw_figures.py && python python/scripts/make_readme_panels.py && python python/scripts/make_hw_tables.py
```

`python python/scripts/run_hw_synth.py --check` resynthesises into a scratch folder and compares the cell counts with the
stored tables (Yosys is deterministic for a given version and design); the CI job `hw-synth` runs it for five
configurations and the gate-level simulation on every push.
