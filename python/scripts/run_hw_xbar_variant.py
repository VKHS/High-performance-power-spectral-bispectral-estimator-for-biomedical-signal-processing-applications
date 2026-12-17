"""Experiment: the FFT core with its bank crossbar written as explicit multiplexers, against the reference RTL.

    python python/scripts/run_hw_xbar_variant.py          # simulation, 7-series synthesis, ECP5 place and route (about 25 minutes)

The crossbar of ``rtl/fft512_mem.v`` selects words with variable part-selects whose offset is a product, for example
``bf_yr[m_w*WL +: WL]``.  Sheets 33 and 34 show what that costs: a shifter whose size swings with the word width, an
18 x 18 multiplier per index on the ECP5, and the routed critical path through one of them.  This script writes a
variant in which the four selects call two functions with a ``case`` over the eight constant slices (the same values
for every index, so the same results), and measures it the way the reference is measured:

1. the variant passes the testbenches of the FFT core, the PSD top level and the bispectrum top level against the
   golden vectors of the bit-exact model (Icarus Verilog), with the same clock cycles;
2. ``synth_xilinx`` of the core alone at WL = 8 to 16 (as ``run_hw_synth.py`` does for the reference);
3. ``nextpnr-ecp5`` of the core at WL = 10, 12, 14 and 16, seed 1, speed grade 6 (as ``run_hw_pnr.py``).

The reference RTL in ``rtl/`` is not changed: the variant is written to ``sim/work/xbar/`` and kept as a patch,
``results/hw/xbar/fft512_mem_xbar_mux.patch``.  Writes ``results/hw_xbar_variant.csv`` (one row per measurement),
``results/hw/xbar/*.stat.txt``, ``*.report.json`` and ``*.log.txt``, and ``results/hw/xbar/simulation.log``.
"""
from __future__ import annotations

import csv
import difflib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from _common import RESULTS, ROOT

from btpsd import hwreport as H

WORK = ROOT / "sim" / "work" / "xbar"
OUT = RESULTS / "hw" / "xbar"
SRC = ROOT / "rtl" / "fft512_mem.v"
FUNCS = """
    // ---- crossbar selects as multiplexers over constant slices (variant of run_hw_xbar_variant.py) -------------
    function [WL-1:0] pick_wl;                // v[i*WL +: WL]
        input [8*WL-1:0] v;
        input [2:0]      i;
        begin
            case (i)
                3'd0: pick_wl = v[0*WL +: WL];
                3'd1: pick_wl = v[1*WL +: WL];
                3'd2: pick_wl = v[2*WL +: WL];
                3'd3: pick_wl = v[3*WL +: WL];
                3'd4: pick_wl = v[4*WL +: WL];
                3'd5: pick_wl = v[5*WL +: WL];
                3'd6: pick_wl = v[6*WL +: WL];
                default: pick_wl = v[7*WL +: WL];
            endcase
        end
    endfunction

    function [DW-1:0] pick_dw;                // v[i*DW +: DW]
        input [8*DW-1:0] v;
        input [2:0]      i;
        begin
            case (i)
                3'd0: pick_dw = v[0*DW +: DW];
                3'd1: pick_dw = v[1*DW +: DW];
                3'd2: pick_dw = v[2*DW +: DW];
                3'd3: pick_dw = v[3*DW +: DW];
                3'd4: pick_dw = v[4*DW +: DW];
                3'd5: pick_dw = v[5*DW +: DW];
                3'd6: pick_dw = v[6*DW +: DW];
                default: pick_dw = v[7*DW +: DW];
            endcase
        end
    endfunction
"""
EDITS = [
    ("wire [WL-1:0] wd_re  = bf_yr[m_w*WL +: WL];", "wire [WL-1:0] wd_re  = pick_wl(bf_yr, m_w);"),
    ("wire [WL-1:0] wd_im  = bf_yi[m_w*WL +: WL];", "wire [WL-1:0] wd_im  = pick_wl(bf_yi, m_w);"),
    ("wire [DW-1:0] w  = rq_all[bk*DW +: DW];", "wire [DW-1:0] w  = pick_dw(rq_all, bk);"),
    ("wire [DW-1:0] rd_w = rq_all[ul_bank_q*DW +: DW];", "wire [DW-1:0] rd_w = pick_dw(rq_all, ul_bank_q);"),
]
ANCHOR = "    // ---- control pipeline"
FFT = ["rtl/ram_1r1w.v", "rtl/delay_line.v", "rtl/cru_rom.v", "rtl/cru_rotate.v", "rtl/r8_butterfly.v"]
TBS = {  # testbench: (sources besides the FFT core, top module)
    "fft": (["tb/tb_fft512_mem.v"], "tb_fft512_mem"),
    "psd": (["tb/tb_psd_top.v", "rtl/mag_sq_odd.v", "rtl/psd_engine.v", "rtl/bt_psd_top.v"], "tb_psd_top"),
    "bsp": (["tb/tb_bispectrum_top.v", "rtl/bispectrum_engine.v", "rtl/bt_bispectrum_top.v"], "tb_bispectrum_top"),
}
COLUMNS = ["measurement", "wl", "rtl", "result", "cycles", "lut_total", "lut_crossbar_block", "ff", "muxf", "dsp", "mult18",
           "lut4", "fmax_mhz", "crit_ns", "crit_logic_ns", "crit_routing_ns", "crit_from", "crit_to"]


def variant_source() -> str:
    text = SRC.read_text()
    for old, new in EDITS:
        assert text.count(old) == 1, f"rtl/fft512_mem.v changed: {old!r} not found once"
        text = text.replace(old, new)
    assert text.count(ANCHOR) == 1
    return text.replace(ANCHOR, FUNCS.lstrip("\n") + "\n" + ANCHOR)


def simulate(variant: str) -> list[dict]:
    rows, log = [], []
    for tag, (files, top) in TBS.items():
        out = WORK / f"{tag}.vvp"
        comp = subprocess.run(["iverilog", "-g2005", "-Wall", "-I", "rtl", "-I", "sim/vectors", "-s", top, "-o", str(out), *files, *FFT,
                               str(variant)], cwd=ROOT, capture_output=True, text=True)
        if comp.returncode:
            raise RuntimeError(comp.stderr[-2000:])
        run = subprocess.run(["vvp", "-n", str(out)], cwd=ROOT, capture_output=True, text=True)
        ref = (ROOT / "sim" / "work" / f"{tag}.log")
        m = re.search(r"TB_RESULT: (PASS|FAIL)[^\n]*", run.stdout)
        cyc = cycles_of(tag, run.stdout)
        ref_cyc = cycles_of(tag, ref.read_text()) if ref.exists() else ""
        assert not ref_cyc or cyc == ref_cyc, f"{tag}: cycles {cyc} differ from the reference RTL's {ref_cyc}"
        rows.append({"measurement": f"simulation {top}", "wl": {"fft": 16, "psd": 12, "bsp": 12}[tag], "rtl": "crossbar as multiplexers",
                     "result": m.group(1) if m else "NO RESULT", "cycles": cyc})
        log += [f"## {top} (variant core)", run.stdout.strip(), ""]
        print(f"{top}: {m.group(0) if m else 'NO RESULT'}; cycles {cyc}", flush=True)
    (OUT / "simulation.log").write_text("\n".join(log) + "\n")
    return rows


def cycles_of(tag: str, text: str) -> str:
    if tag == "fft":
        return " ".join(re.findall(r"transform took (\d+) cycles", text))
    if tag == "psd":
        m = re.search(r"T_FFT (\d+) cycles for \d+ chunks, T_SEG (\d+) cycles", text)
    else:
        m = re.search(r"B_FFT (\d+) cycles and B_ENG (\d+) cycles", text)
    return f"{m.group(1)} {m.group(2)}" if m else ""


def synth(variant: str, wl: int) -> dict:
    stem = OUT / f"xc7_fft_wl{wl}_mux"
    files = " ".join([*FFT, variant.relative_to(ROOT).as_posix()])
    ys = "; ".join([f"read_verilog -I rtl {files}", f"hierarchy -check -top fft512_mem -chparam WL {wl}",
                    "synth_xilinx -family xc7 -noiopad -top fft512_mem", f"tee -o {stem.relative_to(ROOT)}.stat.txt stat -tech xilinx",
                    f"tee -q -o {stem.relative_to(ROOT)}.stat.json stat -json -tech xilinx"])
    r = subprocess.run(["yosys", "-q", "-p", ys], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    e = H.expand(json.loads(Path(f"{stem}.stat.json").read_text()))
    s = H.xc7_summary(e)
    b = e["blocks"]["FFT memory, crossbar and control"]
    xbar = b.get("LUT", 0) + H.lutram_luts(e["block_cells"]["FFT memory, crossbar and control"]) + b.get("SRL", 0)
    Path(f"{stem}.stat.json").unlink()  # the text report is kept; the totals are in the table
    return {"measurement": "synth_xilinx (Yosys 0.33)", "wl": wl, "rtl": "crossbar as multiplexers", "lut_total": s["lut_total"],
            "lut_crossbar_block": xbar, "ff": s["ff"], "muxf": s["muxf"], "dsp": s["dsp"]}


def pnr(variant: str, wl: int) -> dict:
    tag = f"ecp5_fft_wl{wl}_mux"
    stem = OUT / tag
    netlist = WORK / f"{tag}.json"
    files = " ".join([*FFT, variant.relative_to(ROOT).as_posix()])
    ys = "; ".join([f"read_verilog -I rtl {files}", f"hierarchy -check -top fft512_mem -chparam WL {wl}",
                    f"synth_ecp5 -top fft512_mem -json {netlist.relative_to(ROOT)}", f"tee -o {stem.relative_to(ROOT)}.stat.txt stat"])
    y = subprocess.run(["yosys", "-q", "-p", ys], cwd=ROOT, capture_output=True, text=True)
    if y.returncode:
        raise RuntimeError(y.stderr[-2000:])
    p = subprocess.run(["nextpnr-ecp5", "--85k", "--package", "CABGA756", "--speed", "6", "--out-of-context", "--freq", "100", "--seed", "1",
                        "--threads", "2", "--timing-allow-fail", "--json", str(netlist), "--report", f"{stem}.report.json"],
                       cwd=ROOT, capture_output=True, text=True)
    log = (p.stdout + p.stderr).splitlines()
    netlist.unlink()
    if p.returncode:
        raise RuntimeError("\n".join(log[-40:]))
    keep = [ln for ln in log if not re.match(r"Info:\s+(at iteration|\d+ \|)", ln)]
    Path(f"{stem}.log.txt").write_text("\n".join(keep[-160:]) + "\n")
    rep = H.nextpnr_report(f"{stem}.report.json")
    stat = Path(f"{stem}.stat.txt").read_text()
    cells = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\s+(\w+)\s+(\d+)$", stat, re.M)}
    (fmax, _), = rep["fmax"].values()
    crit = rep["critical_paths"][0]
    logic = sum(s["delay"] for s in crit["steps"] if s["type"] != "routing")
    from run_hw_pnr import readable
    return {"measurement": "nextpnr-ecp5 0.6, LFE5U-85F speed 6, seed 1", "wl": wl, "rtl": "crossbar as multiplexers",
            "mult18": cells.get("MULT18X18D", 0), "lut4": cells.get("LUT4", 0), "fmax_mhz": f"{fmax:.2f}",
            "crit_ns": f"{crit['delay']:.3f}", "crit_logic_ns": f"{logic:.3f}", "crit_routing_ns": f"{crit['delay'] - logic:.3f}",
            "crit_from": readable(crit["steps"][0]["from_cell"]), "crit_to": readable(crit["steps"][-1]["to_cell"])}


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    text = variant_source()
    variant = WORK / "fft512_mem.v"
    variant.write_text(text)
    patch = difflib.unified_diff(SRC.read_text().splitlines(keepends=True), text.splitlines(keepends=True),
                                 fromfile="a/rtl/fft512_mem.v", tofile="b/rtl/fft512_mem.v")
    (OUT / "fft512_mem_xbar_mux.patch").write_text("".join(patch))
    rows = simulate(variant)
    if any(r["result"] != "PASS" for r in rows):
        print("the variant does not pass", file=sys.stderr)
        return 1
    t0 = time.time()
    for wl in range(8, 17):
        r = synth(variant, wl)
        rows.append(r)
        print(f"xc7 WL {wl}: LUT {r['lut_total']}, crossbar block {r['lut_crossbar_block']}, DSP {r['dsp']}", flush=True)
    print(f"synthesis {time.time() - t0:.0f} s", flush=True)
    write(rows)
    for wl in (10, 12, 14, 16):
        t0 = time.time()
        r = pnr(variant, wl)
        rows.append(r)
        print(f"ECP5 WL {wl}: {r['fmax_mhz']} MHz, MULT18X18D {r['mult18']}, critical path {r['crit_from']} -> {r['crit_to']} "
              f"({time.time() - t0:.0f} s)", flush=True)
        write(rows)
    return 0


def write(rows: list[dict]) -> None:
    with (RESULTS / "hw_xbar_variant.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
