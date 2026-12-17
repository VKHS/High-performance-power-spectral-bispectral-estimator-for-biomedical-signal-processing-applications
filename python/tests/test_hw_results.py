"""The hardware runs in ``results/hw_*`` (``python/scripts/run_hw_*.py``): consistency of every table with the reports it
was built from, with the simulation results of CI and with the model of the RTL, and the provenance record.

No tool is run here: the tests read the stored reports (Yosys ``stat -json``, nextpnr ``--report``) and tables.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "python" / "scripts"))

from btpsd import hwreport as H  # noqa: E402


def _rows(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


SYNTH = {r["tag"]: r for r in _rows("hw_synth_xc7.csv")}
BLOCKS = defaultdict(dict)
for _r in _rows("hw_synth_xc7_blocks.csv"):
    BLOCKS[_r["tag"]][_r["block"]] = _r


# ---------------------------------------------------------------------------------------------------------------
# synthesis
# ---------------------------------------------------------------------------------------------------------------
def test_the_synthesis_covers_the_configurations_of_the_runner():
    import run_hw_synth as R
    assert list(SYNTH) == [c.tag for c in R.configurations()]
    assert len(SYNTH) == 23
    for tag in SYNTH:
        assert (RESULTS / "hw" / "xc7" / f"{tag}.stat.json").is_file() and (RESULTS / "hw" / "xc7" / f"{tag}.stat.txt").is_file()


@pytest.mark.parametrize("tag", sorted(SYNTH))
def test_each_synthesis_row_is_its_yosys_report(tag):
    e = H.expand(json.loads((RESULTS / "hw" / "xc7" / f"{tag}.stat.json").read_text()))  # asserts the design totals
    s = H.xc7_summary(e)
    row = SYNTH[tag]
    for k, v in s.items():
        assert float(row[k]) == float(v), (tag, k)
    # the blocks add up to the design, column by column
    b = BLOCKS[tag]
    assert sum(int(x["lut"]) for x in b.values()) == s["lut_logic"]
    assert sum(int(x["lut_as_memory"]) for x in b.values()) == s["lut_as_memory"]
    assert sum(int(x["srl"]) for x in b.values()) == s["lut_as_srl"]
    assert sum(int(x["ff"]) for x in b.values()) == s["ff"]
    assert sum(int(x["dsp"]) for x in b.values()) == s["dsp"]
    assert sum(int(x["inv"]) for x in b.values()) == s["inv"]
    assert sum(float(x["bram36"]) for x in b.values()) == s["bram36"]
    # the text report says the same as the JSON
    text = (RESULTS / "hw" / "xc7" / f"{tag}.stat.txt").read_text()
    total = re.findall(r"Number of cells:\s+(\d+)", text)[-1]
    assert int(total) == sum(e["cells"].values())  # cells of the whole design, every module instance expanded


def test_inverters_are_counted_apart_from_the_luts():
    assert H.xc7_class("INV") == "INV" and H.xc7_class("LUT6") == "LUT" and H.xc7_class("RAM64M") == "LUTRAM"
    for tag, row in SYNTH.items():
        assert int(row["lut_total"]) == int(row["lut_logic"]) + int(row["lut_as_memory"]) + int(row["lut_as_srl"])
        assert int(row["inv"]) > 0


def test_the_two_fft_cores_of_the_psd_top_level_cost_twice_one_core():
    # hierarchy kept: the PSD top level instantiates fft512_mem twice, the bispectrum top level once
    for wl in (10, 12, 14, 16):
        p, b = BLOCKS[f"xc7_psd_wl{wl}_s1"], BLOCKS[f"xc7_bsp_wl{wl}"]
        for blk in ("rotators", "butterfly"):
            assert int(p[blk]["dsp"]) == 2 * int(b[blk]["dsp"])
            assert int(p[blk]["ff"]) == 2 * int(b[blk]["ff"])


def test_the_rotators_hold_the_dsp_slices_and_the_wl16_gain_products_take_two():
    for wl in (10, 12, 14):
        assert int(BLOCKS[f"xc7_psd_wl{wl}_s1"]["rotators"]["dsp"]) == 120  # 20 rotators x 6 products
    assert int(BLOCKS["xc7_psd_wl16_s1"]["rotators"]["dsp"]) == 160  # the two gain products, (WL + 10) x 16 bits > 25 x 18
    assert int(SYNTH["xc7_psd_wl12_s1_nodsp"]["dsp"]) == 0 and int(SYNTH["xc7_bsp_wl12_nodsp"]["dsp"]) == 0


def test_the_crossbar_block_is_cheapest_at_power_of_two_widths():
    lut = {wl: H_lut(BLOCKS[f"xc7_fft_wl{wl}"]["FFT memory, crossbar and control"]) for wl in range(8, 17)}
    assert lut[8] < min(lut[w] for w in range(9, 16)) and lut[16] < min(lut[w] for w in range(9, 16))
    assert max(lut, key=lut.get) == 14


def H_lut(b: dict) -> int:
    return int(b["lut"]) + int(b["lut_as_memory"]) + int(b["srl"])


# ---------------------------------------------------------------------------------------------------------------
# place and route
# ---------------------------------------------------------------------------------------------------------------
PNR = {r["tag"]: r for r in _rows("hw_pnr_ecp5.csv")}


def test_the_routed_runs_are_those_of_the_runner():
    import run_hw_pnr as R
    assert list(PNR) == [r.tag for r in R.runs()]


@pytest.mark.parametrize("tag", sorted(PNR))
def test_each_routed_row_is_its_nextpnr_report(tag):
    row = PNR[tag]
    rep = H.nextpnr_report(RESULTS / "hw" / "ecp5" / f"{tag}.report.json")
    (fmax, target), = rep["fmax"].values()
    assert f"{fmax:.2f}" == row["fmax_mhz"] and int(target) == int(row["target_mhz"]) == 100
    crit = rep["critical_paths"][0]
    assert abs(crit["delay"] - float(row["crit_ns"])) < 1e-3
    assert abs(float(row["crit_logic_ns"]) + float(row["crit_routing_ns"]) - float(row["crit_ns"])) < 2e-3
    # nextpnr's Fmax is the inverse of the worst path (within its rounding)
    assert abs(1000.0 / crit["delay"] - fmax) / fmax < 0.01
    used, avail = rep["utilization"]["TRELLIS_COMB"]
    assert (used, avail) == (int(row["comb_used"]), int(row["comb_available"])) and used < avail
    stat = (RESULTS / "hw" / "ecp5" / f"{tag}.stat.txt").read_text()
    assert f"MULT18X18D" not in stat or re.search(rf"MULT18X18D\s+{row['mult18']}\b", stat)
    assert (RESULTS / "hw" / "ecp5" / f"{tag}.log.txt").is_file()


def test_the_psd_top_level_needs_more_multipliers_than_the_largest_ecp5_has():
    f = H.nextpnr_report(RESULTS / "hw" / "ecp5" / "ecp5_fft_wl12_s6_seed1.report.json")["utilization"]["MULT18X18D"]
    e = H.nextpnr_report(RESULTS / "hw" / "ecp5" / "ecp5_psdeng_wl12_sqs_s6_seed1.report.json")["utilization"]["MULT18X18D"]
    assert 2 * f[0] + e[0] > f[1] == 156


# ---------------------------------------------------------------------------------------------------------------
# gate-level simulation and the crossbar experiment
# ---------------------------------------------------------------------------------------------------------------
def test_the_synthesised_fft_core_passes_its_testbench_in_as_many_cycles_as_the_rtl():
    (row,) = _rows("hw_gatesim.csv")
    assert row["result"] == "PASS" and row["cycles_start_to_done"] == "207 207 207 207"
    assert int(row["cells"]) > 5000 and int(row["dsp"]) > 0 and int(row["lutram"]) > 0
    log = (RESULTS / "hw" / "gatesim" / "fft512_mem_wl16_xc7.log").read_text()
    assert row["netlist_sha256"] in log and "TB_RESULT: PASS tb_fft512_mem (4 chunks)" in log


def test_the_crossbar_variant_gives_the_same_results_and_cycles():
    rows = _rows("hw_xbar_variant.csv")
    sims = [r for r in rows if r["measurement"].startswith("simulation")]
    assert [r["result"] for r in sims] == ["PASS"] * 3
    occ = {r["state"]: r["cycles"] for r in _rows("rtl_state_occupancy.csv")}
    by = {r["measurement"].split()[-1]: r["cycles"] for r in sims}
    assert by["tb_fft512_mem"] == "207 207 207 207"
    assert by["tb_psd_top"] == f"{occ['T_FFT']} {occ['T_SEG']}" and by["tb_bispectrum_top"] == f"{occ['B_FFT']} {occ['B_ENG']}"
    patch = (RESULTS / "hw" / "xbar" / "fft512_mem_xbar_mux.patch").read_text()
    assert patch.count("\n-            wire [WL-1:0] wd_r") == 1 and "+    function [DW-1:0] pick_dw;" in patch


def test_the_crossbar_variant_grows_steadily_and_saves_luts_at_every_width():
    rows = [r for r in _rows("hw_xbar_variant.csv") if r["measurement"].startswith("synth_xilinx")]
    var = {int(r["wl"]): int(r["lut_crossbar_block"]) for r in rows}
    assert sorted(var) == list(range(8, 17))
    assert all(var[w + 1] > var[w] for w in range(8, 16))
    for wl, v in var.items():  # at a power-of-two width Yosys builds the same multiplexer from either source
        ref = H_lut(BLOCKS[f"xc7_fft_wl{wl}"]["FFT memory, crossbar and control"])
        assert v == ref if wl in (8, 16) else v < ref, (wl, v, ref)


# ---------------------------------------------------------------------------------------------------------------
# clock cycles, timeline, activity
# ---------------------------------------------------------------------------------------------------------------
CYC = defaultdict(lambda: {"top": {}, "engine": {}})
for _r in _rows("hw_cycles.csv"):
    CYC[_r["tag"]][_r["unit"]][_r["state"]] = int(_r["cycles"])
    CYC[_r["tag"]]["meta"] = _r


def test_the_wl12_cycles_are_those_of_the_ci_simulation():
    occ = {(r["testbench"], r["state"]): int(r["cycles"]) for r in _rows("rtl_state_occupancy.csv")}
    for st, n in CYC["psd_wl12_hann_r1_s1"]["top"].items():
        assert occ[("psd_top", st)] == n
    for st, n in CYC["psd_wl12_hann_r1_s1"]["engine"].items():
        assert occ[("psd_engine", st)] == n
    for st, n in CYC["bsp_wl12_hann_r1"]["top"].items():
        assert occ[("bsp_top", st)] == n


def test_the_fixed_parts_of_the_schedule_do_not_depend_on_the_configuration():
    for tag, c in CYC.items():
        m = c["meta"]
        frames, segs = int(m["frames"]), int(m["segments"])
        if m["kind"] == "psd":
            assert c["top"]["T_FFT"] == 209 * frames and c["top"]["T_LOAD"] == 512 * frames
            for st, per_bin in (("M_A", 3), ("M_B", 3), ("M_C", 3), ("W_A", 5), ("W_B", 5), ("W_C", 5), ("W_F", 1), ("W_G", 1), ("W_ACC", 1)):
                assert c["engine"][st] == per_bin * 1024 * segs, (tag, st)
            if m["squarer"] == "multiplier":
                assert c["engine"]["W_S"] == 2 * 1024 * segs
        else:
            assert c["top"]["B_FFT"] == 209 * frames and c["top"]["B_EXT"] == int(m["samples"])
    serial = [CYC[f"psd_wl{w}_hann_r1_s1"]["engine"]["W_S"] for w in (10, 12, 14, 16)]
    assert serial == sorted(serial) and serial[-1] > 10 * serial[0]


def test_the_state_timeline_tiles_each_run():
    rows = _rows("hw_state_timeline.csv")
    total = {r["tb"]: int(r["cycles"]) for r in _rows("hw_activity_blocks.csv")}
    by = defaultdict(list)
    for r in rows:
        by[(r["tb"], r["unit"])].append((int(r["first_cycle"]), int(r["cycles"]), r["state"], r["states"]))
    assert set(by) >= {("psd", "top"), ("psd", "core0"), ("psd", "core1"), ("psd", "engine"), ("bsp", "top"), ("bsp", "core"),
                       ("bsp", "engine"), ("fft", "core")}
    for (tb, unit), iv in by.items():
        iv.sort()
        assert iv[0][0] == 0 and iv[-1][0] + iv[-1][1] == total[tb], (tb, unit)
        for (a, n, _, _), (b, _, _, _) in zip(iv, iv[1:]):
            assert a + n == b, (tb, unit, a)
        for c, n, state, detail in iv:
            if detail:
                assert sum(int(x.split(":")[1]) for x in detail.split(";")) == n, (tb, unit, c)
    # the engine stages hold the engine's state counts of the run
    eng = defaultdict(int)
    for c, n, state, detail in by[("psd", "engine")]:
        for x in (detail.split(";") if detail else [f"{state}:{n}"]):
            k, v = x.split(":")
            eng[k] += int(v)
    for st in ("M_A", "M_F", "W_A", "W_S", "W_ACC"):
        assert eng[st] == CYC["psd_wl12_hann_r1_s1"]["engine"][st]


def test_activity_tables_agree_with_each_other():
    blocks = {(r["tb"], r["block"]): int(r["toggles"]) for r in _rows("hw_activity_blocks.csv")}
    win, ph = defaultdict(int), defaultdict(int)
    for r in _rows("hw_activity_windows.csv"):
        win[(r["tb"], r["block"])] += int(r["toggles"])
    cyc = defaultdict(dict)
    for r in _rows("hw_activity_phases.csv"):
        ph[(r["tb"], r["block"])] += int(r["toggles"])
        cyc[r["tb"]][r["phase"]] = int(r["cycles"])
    assert win == blocks
    # toggles before the first clock edge (initial values) are in the windows but in no phase
    for k, n in blocks.items():
        assert 0 <= n - ph[k] <= 0.001 * n + 64, k
    total = {r["tb"]: int(r["cycles"]) for r in _rows("hw_activity_blocks.csv")}
    for tb, phases in cyc.items():
        assert sum(phases.values()) == total[tb]


def test_the_activity_counts_neither_the_clock_nor_function_variables():
    src = (ROOT / "python" / "scripts" / "vcd_activity.c").read_text()
    assert "v->is_clk ? 0 : toggles_of" in src and '"function"' in src and '"task"' in src
    for tb in ("psd", "bsp", "fft"):
        scopes = {r["scope"]: r["path"] for r in _rows(f"hw/activity/{tb}_scopes.csv")}
        counted = {r["scope"] for r in _rows(f"hw/activity/{tb}_toggles.csv")}
        names = {scopes[s].rsplit(".", 1)[-1] for s in counted}
        assert not names & {"hadd", "hsub", "sat_wl", "row_fn", "twq"}, names & {"hadd", "hsub", "sat_wl", "row_fn", "twq"}


def test_the_fft_datapath_switches_while_the_engine_reads_the_spectra():
    rows = [r for r in _rows("hw_activity_phases.csv") if r["tb"] == "psd" and r["block"] == "rotators"]
    rate = {r["phase"]: float(r["toggles_per_cycle"]) for r in rows}
    tog = {r["phase"]: int(r["toggles"]) for r in rows}
    merge = [p for p in rate if "/M_" in p]
    window = [p for p in rate if "/W_" in p]
    assert min(rate[p] for p in merge) > 0.5 * rate["T_FFT"]
    assert max(rate[p] for p in window) < 0.01 * rate["T_FFT"]
    assert sum(tog[p] for p in merge) > 0.9 * sum(tog.values())


# ---------------------------------------------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------------------------------------------
def test_the_provenance_lists_every_file_with_its_hash():
    p = json.loads((RESULTS / "hw_provenance.json").read_text())
    import hw_provenance as P
    assert sorted(p["files"]) == sorted(P.files())
    for rel, h in p["files"].items():
        assert hashlib.sha256((RESULTS / rel).read_bytes()).hexdigest() == h, rel
    assert p["tools"]["yosys"].startswith("Yosys 0.33") and "(Version 0.6" in p["tools"]["nextpnr-ecp5"]
    assert p["tools"]["iverilog"].startswith("Icarus Verilog version 12.0")
    for run in p["runs"].values():
        script = run["command"].split()[1]
        assert (ROOT / script).is_file()
        for out in run["outputs"]:
            assert (RESULTS / out).exists(), out


# ---------------------------------------------------------------------------------------------------------------
# the README and docs/HARDWARE.md say what the results say
# ---------------------------------------------------------------------------------------------------------------
def test_the_marked_tables_and_plots_of_the_readme_and_the_guide_are_the_results():
    import make_hw_tables as T
    tabs, panels = T.tables(), T.panels_block()
    for path in T.FILES:
        text = path.read_text()
        assert re.findall(r"<!-- hw-table: (\w+) -->", text), path
        assert T.apply(text, tabs, panels) == text, f"{path.name}: run python/scripts/make_hw_tables.py"
    assert panels.count("<img ") == 14


def _section(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start))]


def test_the_numbers_in_the_prose_are_the_results():
    import make_hw_figures as F
    S, B, P, C = F.synth(), F.synth_blocks(), F.pnr(), F.cycles()
    V = F.xbar_variant()
    n = F._n
    readme = _section((ROOT / "README.md").read_text(), "## Hardware analysis", "## Figures")
    guide = (ROOT / "docs" / "HARDWARE.md").read_text()
    psd, nd = B["xc7_psd_wl12_s1"], B["xc7_psd_wl12_s1_nodsp"]
    xb = {w: F.block_luts(B[f"xc7_fft_wl{w}"]["FFT memory, crossbar and control"]) for w in range(8, 17)}
    var = {int(r["wl"]): r for r in V if str(r["measurement"]).startswith("synth_xilinx")}
    vp = {int(r["wl"]): r for r in V if str(r["measurement"]).startswith("nextpnr")}
    sp = F.steady(C["psd_wl12_hann_r1_s1"])
    common = [
        f"{psd['rotators']['dsp']} of the {S['xc7_psd_wl12_s1']['dsp']} DSP48E1",
        f"{n(F.block_luts(nd['rotators']))} LUTs instead of {n(F.block_luts(psd['rotators']))}",
        f"{n(xb[8])} LUTs at WL = 8 to {n(xb[14])} at WL = 14 and back to {n(xb[16])} at WL = 16",
        f"{n(S['xc7_fft_wl12']['lut_total'])}", f"{n(var[12]['lut_total'])} LUTs instead of {n(S['xc7_fft_wl12']['lut_total'])}",
        f"{P['ecp5_fft_wl12_s6_seed1']['crit_ns']:.1f} ns",
        f"{100 * P['ecp5_fft_wl12_s6_seed1']['crit_routing_ns'] / P['ecp5_fft_wl12_s6_seed1']['crit_ns']:.0f} %",
        f"from {P['ecp5_fft_wl12_s6_seed1']['fmax_mhz']:.1f} to {vp[12]['fmax_mhz']:.1f} MHz",
        f"{n(C['psd_wl12_hann_r1_s1']['top']['T_SEG'] / 3)} per segment",
        f"{sp['per_sample']:.1f} clock cycles per input sample", f"{F.steady(C['psd_wl12_hann_r1_s0'])['per_sample']:.1f} (multiplier",
        f"{F.steady(C['bsp_wl12_hann_r1'])['per_sample']:.1f} for the bispectrum",
        f"need {2 * P['ecp5_fft_wl12_s6_seed1']['mult18']} of the 156",
    ]
    for s in common:
        assert s in readme, s
    rot = {r["phase"]: int(r["toggles"]) for r in _rows("hw_activity_phases.csv") if r["tb"] == "psd" and r["block"] == "rotators"}
    share = sum(v for p, v in rot.items() if "/M_" in p) / sum(rot.values())
    assert f"{100 * share:.0f} % of the rotators' bit toggles" in readme and f"{100 * share:.0f} % of the rotators' toggles" in guide
    per_bin = {w: C[f"psd_wl{w}_hann_r1_s1"]["engine"]["W_S"] / 3072 for w in (10, 12, 14, 16)}
    assert (f"{per_bin[10]:.1f} cycles per bin at WL = 10, {per_bin[12]:.1f} at\n  WL = 12, {per_bin[14]:.1f} at WL = 14 and "
            f"{per_bin[16]:.1f} at WL = 16") in guide
    ref = {w: float(P[f"ecp5_fft_wl{w}_s6_seed1"]["fmax_mhz"]) for w in (10, 12, 14, 16)}
    assert f"from {ref[10]:.1f}, {ref[12]:.1f} and {ref[14]:.1f} MHz to {vp[10]['fmax_mhz']:.1f}, {vp[12]['fmax_mhz']:.1f} and {vp[14]['fmax_mhz']:.1f} MHz" in guide
    assert f"({n(vp[16]['lut4'])} against {n(P['ecp5_fft_wl16_s6_seed1']['lut4'])})" in guide
    assert f"({vp[16]['fmax_mhz']:.1f} against\n  {ref[16]:.1f} MHz)" in guide
    assert f"{n(F.block_luts(psd['PSD engine']))} LUTs, four DSP slices" in guide and f"squarer is {n(F.block_luts(psd['squarer']))} LUTs" in guide
    roms = [int(r["lut"]) for r in _rows("hw_synth_xc7_blocks.csv") if r["block"] == "rotator ROMs" and r["tag"].startswith("xc7_fft")]
    assert f"{min(roms)} to {max(roms)} LUTs per core" in guide
    seeds = [float(P[f"ecp5_fft_wl12_s6_seed{i}"]["fmax_mhz"]) for i in (1, 2, 3)]
    assert f"give {seeds[0]:.1f}, {seeds[1]:.1f} and {seeds[2]:.1f} MHz" in guide
    assert f"reaches {float(P['ecp5_fft_wl12_s8_seed1']['fmax_mhz']):.1f} MHz" in guide
    eng = [float(r["fmax_mhz"]) for t, r in P.items() if "eng" in t]
    assert f"route at {min(eng):.1f} to {max(eng):.1f} MHz" in guide
