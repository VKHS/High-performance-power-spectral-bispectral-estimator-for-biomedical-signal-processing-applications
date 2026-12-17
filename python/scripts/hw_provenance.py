"""Write results/hw_provenance.json: the tools, their versions, the commands and the SHA-256 of every file of the hardware runs.

    python python/scripts/hw_provenance.py

Run it after any of ``run_hw_*.py``: ``python/tests/test_hw_results.py`` checks that every file of ``results/hw_*.csv``
and ``results/hw/`` is listed here with its current hash, so a result cannot change without its record.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import date

from _common import RESULTS

TOOLS = {
    "yosys": ["yosys", "-V"],
    "nextpnr-ecp5": ["nextpnr-ecp5", "--version"],
    "iverilog": ["iverilog", "-V"],
    "vvp": ["vvp", "-V"],
    "cc": ["cc", "--version"],
}
RUNS = {
    "synthesis, Xilinx 7-series cells": {
        "command": "python python/scripts/run_hw_synth.py",
        "flow": "yosys: read_verilog; hierarchy -check -top <top> -chparam WL <wl> [-chparam SQ_SERIAL <s>]; "
                "synth_xilinx -family xc7 -noiopad [-nodsp]; stat -tech xilinx; stat -json -tech xilinx",
        "outputs": ["hw_synth_xc7.csv", "hw_synth_xc7_blocks.csv", "hw/xc7/"],
    },
    "place and route, Lattice ECP5": {
        "command": "python python/scripts/run_hw_pnr.py",
        "flow": "yosys: synth_ecp5 -top <block>; nextpnr-ecp5 --85k --package CABGA756 --speed <s> --out-of-context --freq 100 "
                "--seed <n> --threads 2 --timing-allow-fail --report <tag>.report.json",
        "outputs": ["hw_pnr_ecp5.csv", "hw/ecp5/"],
    },
    "gate-level simulation of the synthesised FFT core": {
        "command": "python python/scripts/run_hw_gatesim.py",
        "flow": "yosys: synth_xilinx -family xc7 -noiopad -flatten (fft512_mem, WL 16); write_verilog -noattr; "
                "iverilog -g2012 with share/yosys/xilinx/cells_sim.v and tb/tb_fft512_mem.v (trace line and parameter list removed); vvp",
        "outputs": ["hw_gatesim.csv", "hw/gatesim/"],
    },
    "clock cycles of ten configurations": {
        "command": "python python/scripts/run_hw_cycles.py",
        "flow": "the configurations of run_rtl_matrix.py with the Hann window and rounding; iverilog -g2005; vvp; OCC lines of the testbenches",
        "outputs": ["hw_cycles.csv"],
    },
    "switching activity and state timeline": {
        "command": "python python/scripts/run_hw_activity.py",
        "flow": "iverilog -g2005 with a $dumpvars module; vvp writes the dump into a named pipe read by vcd_activity.c (cc -O2)",
        "outputs": ["hw_activity_blocks.csv", "hw_activity_phases.csv", "hw_activity_windows.csv", "hw_memory_writes.csv",
                    "hw_state_timeline.csv", "hw/activity/"],
    },
    "experiment: the crossbar written as multiplexers": {
        "command": "python python/scripts/run_hw_xbar_variant.py",
        "flow": "the patch hw/xbar/fft512_mem_xbar_mux.patch applied to rtl/fft512_mem.v in sim/work/xbar/; the three testbenches; "
                "synth_xilinx as above; synth_ecp5 and nextpnr-ecp5 as above (seed 1, speed 6)",
        "outputs": ["hw_xbar_variant.csv", "hw/xbar/"],
    },
}


def version(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        return "not installed"
    return ((r.stdout or r.stderr).strip().splitlines() or [""])[0]


def files() -> list[str]:
    out = sorted(p.relative_to(RESULTS).as_posix() for p in RESULTS.glob("hw_*.csv"))
    out += sorted(p.relative_to(RESULTS).as_posix() for p in (RESULTS / "hw").rglob("*") if p.is_file())
    return out


def sha256(rel: str) -> str:
    return hashlib.sha256((RESULTS / rel).read_bytes()).hexdigest()


def os_name() -> str:
    try:
        text = open("/etc/os-release").read()
        return re.search(r'PRETTY_NAME="([^"]+)"', text).group(1)
    except (OSError, AttributeError):
        return platform.platform()


def main() -> int:
    record = {
        "written_by": "python/scripts/hw_provenance.py",
        "date": date.today().isoformat(),
        "host": {"os": os_name(), "machine": platform.machine(), "python": platform.python_version()},
        "tools": {k: version(v) for k, v in TOOLS.items()},
        "note": "Open-source flows on this repository's reference RTL. The paper's Table 9 figures (Vivado on Artix-7, power "
                "included) stay in data/paper_table9_fpga_comparison.csv and are not used here; no power is estimated.",
        "runs": RUNS,
        "files": {f: sha256(f) for f in files()},
    }
    (RESULTS / "hw_provenance.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{len(record['files'])} files, tools: " + "; ".join(f"{k}: {v}" for k, v in record["tools"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
