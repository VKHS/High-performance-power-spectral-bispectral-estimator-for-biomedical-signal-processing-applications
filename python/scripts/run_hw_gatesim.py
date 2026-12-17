"""Gate-level simulation of the FFT core after synthesis: the Yosys netlist (Xilinx 7-series cells) on the RTL testbench.

    python python/scripts/run_hw_gatesim.py        # about five minutes

``fft512_mem`` is synthesised at WL = 16, ROUND = 1 (the parameters of ``tb/tb_fft512_mem.v``) with
``synth_xilinx -family xc7 -noiopad -flatten``.  The netlist (LUT1 to LUT6, CARRY4, MUXF7/8, flip-flops, RAM64M, DSP48E1) is
simulated by Icarus Verilog with Yosys's behavioural models of these cells (``share/yosys/xilinx/cells_sim.v``) under the
testbench of the RTL, which compares the four transformed chunks with the golden vectors of the bit-exact model and prints
the clock cycles from ``start`` to ``done``.  The testbench's cycle trace reads internal registers of the RTL, which have no
name in the flattened netlist, and its instance sets the two parameters, which are fixed in the netlist: the copy compiled
here drops that one ``$display`` line and the parameter list, and nothing else.

Writes ``results/hw/gatesim/fft512_mem_wl16_xc7.log`` (tool versions, the netlist's cell counts and SHA-256, the
simulator's output) and ``results/hw_gatesim.csv``.  The netlist itself (several megabytes) is not kept; it is written to
``sim/work/gatesim/``.
"""
from __future__ import annotations

import csv
import hashlib
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from _common import RESULTS, ROOT

WORK = ROOT / "sim" / "work" / "gatesim"
OUT = RESULTS / "hw" / "gatesim"
WL, ROUND = 16, 1
RTL = ["ram_1r1w.v", "delay_line.v", "cru_rom.v", "cru_rotate.v", "r8_butterfly.v", "fft512_mem.v"]
COLUMNS = ["netlist", "cells", "luts", "inv", "ff", "carry4", "muxf", "lutram", "srl", "dsp", "netlist_sha256", "chunks", "result",
           "cycles_start_to_done", "rtl_cycles_start_to_done", "synth_seconds", "sim_seconds"]


def tool_version(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    return (r.stdout or r.stderr).strip().splitlines()[0]


def share_dir() -> str:
    """Yosys's data folder: ``yosys-config --datdir`` where it is installed, else ``<prefix>/share/yosys``."""
    if shutil.which("yosys-config"):
        return subprocess.run(["yosys-config", "--datdir"], capture_output=True, text=True, check=True).stdout.strip()
    return str(Path(shutil.which("yosys")).resolve().parents[1] / "share" / "yosys")


def testbench() -> str:
    tb = (ROOT / "tb" / "tb_fft512_mem.v").read_text()
    tb, n1 = re.subn(r'(?m)^\s*\$display\("TRACE,fft.*\n', "", tb)
    tb, n2 = re.subn(r"fft512_mem #\(\.WL\(WL\), \.ROUND\(1\)\) dut \(", "fft512_mem dut (", tb)
    assert n1 == 1 and n2 == 1 and "dut." not in tb, "tb/tb_fft512_mem.v changed: update run_hw_gatesim.py"
    return tb


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    netlist = WORK / f"fft512_mem_wl{WL}_xc7_netlist.v"
    stat = WORK / "netlist_stat.txt"
    files = " ".join(f"rtl/{f}" for f in RTL)
    ys = "; ".join([f"read_verilog -I rtl {files}",
                    f"hierarchy -check -top fft512_mem -chparam WL {WL} -chparam ROUND {ROUND}",
                    "synth_xilinx -family xc7 -noiopad -flatten -top fft512_mem",
                    f"tee -o {stat.relative_to(ROOT)} stat -tech xilinx",
                    f"write_verilog -noattr {netlist.relative_to(ROOT)}"])
    t0 = time.time()
    r = subprocess.run(["yosys", "-q", "-p", ys], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:], file=sys.stderr)
        return 1
    t_synth = time.time() - t0
    sha = hashlib.sha256(netlist.read_bytes()).hexdigest()
    report = stat.read_text()
    cells = {k: int(v) for k, v in re.findall(r"^\s+([A-Z][A-Z0-9_]*)\s+(\d+)\s*$", report.split("Number of cells")[1], re.M)}
    total = int(re.search(r"Number of cells:\s+(\d+)", report).group(1))

    tb = WORK / "tb_fft512_mem_gl.v"
    tb.write_text(testbench())
    vvp = WORK / "gatesim.vvp"
    t0 = time.time()
    rel = [str(x.relative_to(ROOT)) for x in (vvp, tb, netlist)]      # paths in the simulator's messages stay relative
    comp = subprocess.run(["iverilog", "-g2012", "-I", "sim/vectors", "-o", rel[0], "-s", "tb_fft512_mem", rel[1], rel[2],
                           f"{share_dir()}/xilinx/cells_sim.v"], cwd=ROOT, capture_output=True, text=True)
    if comp.returncode:
        print(comp.stdout[-3000:], comp.stderr[-3000:], file=sys.stderr)
        return 1
    sim = subprocess.run(["vvp", "-n", rel[0]], cwd=ROOT, capture_output=True, text=True)
    t_sim = time.time() - t0
    out = sim.stdout.replace(f"{ROOT}/", "")
    m = re.search(r"TB_RESULT: (PASS|FAIL)[^\n]*", out)
    result = m.group(1) if m else "NO RESULT"
    cyc = [int(x) for x in re.findall(r"transform took (\d+) cycles from the start edge", out)]
    rtl_log = ROOT / "sim" / "work" / "fft.log"
    rtl_cyc = [int(x) for x in re.findall(r"transform took (\d+) cycles from the start edge", rtl_log.read_text())] if rtl_log.exists() else []

    def count(*names):
        return sum(v for k, v in cells.items() if any(k == n or (n.endswith("*") and k.startswith(n[:-1])) for n in names))

    assert sum(cells.values()) == total, "every cell of the report is read"
    row = {"netlist": f"fft512_mem WL={WL} ROUND={ROUND}, synth_xilinx -flatten", "cells": total, "luts": count("LUT*"),
           "inv": count("INV"), "ff": count("FD*"), "carry4": count("CARRY4"), "muxf": count("MUXF*"),
           "lutram": count("RAM64M", "RAM32M", "RAM64X1D", "RAM128X1D"), "srl": count("SRL*"), "dsp": count("DSP48E1"),
           "netlist_sha256": sha, "chunks": len(cyc) or "", "result": result,
           "cycles_start_to_done": " ".join(map(str, cyc)), "rtl_cycles_start_to_done": " ".join(map(str, rtl_cyc)),
           "synth_seconds": f"{t_synth:.0f}", "sim_seconds": f"{t_sim:.0f}"}
    with (RESULTS / "hw_gatesim.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    log = [f"# gate-level simulation of fft512_mem (WL = {WL}, ROUND = {ROUND}); written by python/scripts/run_hw_gatesim.py",
           f"# {tool_version(['yosys', '-V'])}", f"# {tool_version(['iverilog', '-V'])}",
           f"# netlist: synth_xilinx -family xc7 -noiopad -flatten, {total} cells, sha256 {sha}",
           f"# models: share/yosys/xilinx/cells_sim.v; testbench: tb/tb_fft512_mem.v without the trace line and the parameter list",
           "", "## netlist statistics (yosys stat -tech xilinx)", report.strip(), "", "## simulator output", out.strip(), ""]
    (OUT / f"fft512_mem_wl{WL}_xc7.log").write_text("\n".join(log))
    print(f"{result}: {total} cells, cycles {row['cycles_start_to_done']} (RTL {row['rtl_cycles_start_to_done']}), "
          f"synthesis {t_synth:.0f} s, simulation {t_sim:.0f} s")
    return 0 if result == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
