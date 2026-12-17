"""Place and route the RTL blocks on a Lattice ECP5 with Yosys and nextpnr, and tabulate the routed timing.

    python python/scripts/run_hw_pnr.py                  # all twelve runs (about an hour on two cores)
    python python/scripts/run_hw_pnr.py --only ecp5_fft_wl12_s6_seed1

Each run synthesises one block with ``synth_ecp5`` and places and routes it on an LFE5U-85F (CABGA756) with
``nextpnr-ecp5 --out-of-context`` (no I/O buffers or pins, the clock on local routing): the routed register-to-register
paths give a maximum clock frequency.  The two top levels are not routed as a whole: ``bt_psd_top`` needs 203 18 x 18
multipliers and the largest ECP5 has 156, because the rotators of its two FFT cores multiply by ROM coefficients.  The
blocks are the FFT core ``fft512_mem`` (with its butterfly and rotators) and the engines ``psd_engine`` and
``bispectrum_engine``; a top level runs at most as fast as its slowest block.

This is an open-source flow on another FPGA family than the paper's Artix-7: the frequencies describe this RTL on an
ECP5 and are not comparable with the clock of Table 9.

Writes ``results/hw/ecp5/<tag>.report.json`` (nextpnr's report: Fmax, utilisation, critical paths),
``<tag>.stat.txt`` (Yosys cell counts), ``<tag>.log.txt`` (the end of the nextpnr log) and ``results/hw_pnr_ecp5.csv``.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from _common import RESULTS, ROOT

from btpsd import hwreport as H

OUT = RESULTS / "hw" / "ecp5"
DEVICE = ["--85k", "--package", "CABGA756"]
SOURCES = {
    "fft512_mem": ["fft512_mem.v", "r8_butterfly.v", "cru_rotate.v", "cru_rom.v", "ram_1r1w.v", "delay_line.v"],
    "psd_engine": ["psd_engine.v", "mag_sq_odd.v", "ram_1r1w.v"],
    "bispectrum_engine": ["bispectrum_engine.v", "ram_1r1w.v"],
}
SHORT = {"fft512_mem": "fft", "psd_engine": "psdeng", "bispectrum_engine": "bspeng"}
COLUMNS = ["tag", "block", "wl", "squarer", "speed", "seed", "fmax_mhz", "target_mhz", "lut4", "ccu2c", "ff", "dpram", "ebr",
           "mult18", "comb_used", "comb_available", "crit_ns", "crit_logic_ns", "crit_routing_ns", "crit_from", "crit_to",
           "seconds"]


@dataclass(frozen=True)
class Run:
    block: str
    wl: int
    speed: int = 6
    seed: int = 1
    squarer: str = ""
    params: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def tag(self) -> str:
        sq = {"serial": "_sqs", "multiplier": "_sqm", "": ""}[self.squarer]
        return f"ecp5_{SHORT[self.block]}_wl{self.wl}{sq}_s{self.speed}_seed{self.seed}"


def runs() -> list[Run]:
    r = [Run("fft512_mem", wl) for wl in (10, 12, 14, 16)]
    r += [Run("fft512_mem", 12, seed=s) for s in (2, 3)]
    r += [Run("fft512_mem", 12, speed=8)]
    r += [Run("psd_engine", wl, squarer="serial", params={"SQ_SERIAL": 1}) for wl in (12, 16)]
    r += [Run("psd_engine", 12, squarer="multiplier", params={"SQ_SERIAL": 0})]
    r += [Run("bispectrum_engine", wl) for wl in (12, 16)]
    return r


def readable(cell: str) -> str:
    """The design-level name inside a mapped cell name: ``g_bank[2].u_ram.wdata_L6MUX21_Z...`` -> ``g_bank[2].u_ram.wdata``."""
    return re.split(r"_(?:L6MUX21|PFUMX|LUT4|CCU2C|TRELLIS|MULT18X18D|DP16KD|ALU54B|SLICE)|\$|_Z\b", cell)[0]


def pnr(r: Run, yosys: str, nextpnr: str) -> float:
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / r.tag
    chparam = " ".join(f"-chparam {k} {v}" for k, v in {"WL": r.wl, **r.params}.items())
    netlist = stem.with_suffix(".netlist.json")
    ys = "; ".join([f"read_verilog -I rtl " + " ".join(f"rtl/{f}" for f in SOURCES[r.block]),
                    f"hierarchy -check -top {r.block} {chparam}",
                    f"synth_ecp5 -top {r.block} -json {netlist.relative_to(ROOT).as_posix()}",
                    f"tee -o {stem.relative_to(ROOT).as_posix()}.stat.txt stat"])
    t0 = time.time()
    y = subprocess.run([yosys, "-q", "-p", ys], cwd=ROOT, capture_output=True, text=True)
    if y.returncode:
        raise RuntimeError(f"yosys failed on {r.tag}:\n{y.stderr[-2000:]}")
    p = subprocess.run([nextpnr, *DEVICE, "--speed", str(r.speed), "--out-of-context", "--freq", "100", "--seed", str(r.seed),
                        "--threads", "2", "--timing-allow-fail", "--json", str(netlist), "--report", f"{stem}.report.json"],
                       cwd=ROOT, capture_output=True, text=True)
    log = (p.stdout + p.stderr).splitlines()
    netlist.unlink()
    if p.returncode:
        raise RuntimeError(f"nextpnr failed on {r.tag}:\n" + "\n".join(log[-40:]))
    keep = [ln for ln in log if not re.match(r"Info:\s+(at iteration|\d+ \|)", ln)]
    Path(f"{stem}.log.txt").write_text("\n".join(keep[-160:]) + "\n")
    return time.time() - t0


def row_of(r: Run, seconds: float | str) -> dict:
    rep = H.nextpnr_report(OUT / f"{r.tag}.report.json")
    stat = (OUT / f"{r.tag}.stat.txt").read_text()
    cells = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\s+(\w+)\s+(\d+)$", stat, re.M)}
    (fmax, target), = rep["fmax"].values()
    crit = rep["critical_paths"][0]
    logic = sum(s["delay"] for s in crit["steps"] if s["type"] != "routing")
    routing = sum(s["delay"] for s in crit["steps"] if s["type"] == "routing")
    used, avail = rep["utilization"]["TRELLIS_COMB"]  # LUT4 sites (two per slice half), shared by LUT4, CCU2C and RAM logic
    return {"tag": r.tag, "block": r.block, "wl": r.wl, "squarer": r.squarer or "-", "speed": r.speed, "seed": r.seed,
            "fmax_mhz": f"{fmax:.2f}", "target_mhz": target, "lut4": cells.get("LUT4", 0), "ccu2c": cells.get("CCU2C", 0),
            "ff": cells.get("TRELLIS_FF", 0), "dpram": cells.get("TRELLIS_DPR16X4", 0), "ebr": cells.get("DP16KD", 0),
            "mult18": cells.get("MULT18X18D", 0), "comb_used": used, "comb_available": avail,
            "crit_ns": f"{crit['delay']:.3f}", "crit_logic_ns": f"{logic:.3f}", "crit_routing_ns": f"{routing:.3f}",
            "crit_from": readable(crit["steps"][0]["from_cell"]), "crit_to": readable(crit["steps"][-1]["to_cell"]),
            "seconds": seconds if isinstance(seconds, str) else f"{seconds:.0f}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--yosys", default="yosys")
    ap.add_argument("--nextpnr", default="nextpnr-ecp5")
    args = ap.parse_args()
    todo = runs()
    if args.only:
        todo = [r for r in todo if r.tag in set(args.only)]
    if args.list:
        print("\n".join(r.tag for r in todo))
        return 0
    path = RESULTS / "hw_pnr_ecp5.csv"
    stored = {row["tag"]: row for row in csv.DictReader(path.open())} if path.exists() else {}
    for r in todo:
        secs = pnr(r, args.yosys, args.nextpnr)
        stored[r.tag] = row_of(r, secs)
        print(f"{r.tag:34s} {stored[r.tag]['fmax_mhz']:>7} MHz  LUT4 sites {stored[r.tag]['comb_used']}  ({secs:.0f} s)", flush=True)
        order = [x.tag for x in runs()]
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(stored[t] for t in order if t in stored)
    return 0


if __name__ == "__main__":
    sys.exit(main())
