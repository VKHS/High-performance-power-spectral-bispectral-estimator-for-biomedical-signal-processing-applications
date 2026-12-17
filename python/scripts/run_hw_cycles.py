"""Clock cycles of the two top levels across word lengths and squarers, measured in simulation (Icarus Verilog).

    python python/scripts/run_hw_cycles.py              # ten configurations, about six minutes
    python python/scripts/run_hw_cycles.py --tabulate   # rebuild the table from the logs in sim/work/matrix/

Runs the configurations of ``run_rtl_matrix.py`` with the Hann window and rounding (WL = 10, 12, 14, 16; for the PSD
also the multiplier squarer) and reads the state occupancy that the testbenches print (``OCC`` lines: cycles per state
of the top level and of the engine).  Each run must match the bit-exact model, as in the matrix.  The records are those
of the matrix: 4 chunks of 512 samples for the PSD (3 segments), 1 536 samples in 5 frames of 512 with a hop of 256 for
the bispectrum.

Writes ``results/hw_cycles.csv``: one row per configuration and state (``unit`` = top or engine), with the number of
FFT frames (``frames``: chunks of the PSD, frames of the bispectrum), of engine runs (``segments``: segments of the PSD,
frames of the bispectrum) and of input samples.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys

from _common import RESULTS, ROOT

import run_rtl_matrix as M
from btpsd import rtlparse

TAGS = ["psd_wl10_hann_r1_s1", "psd_wl12_hann_r1_s1", "psd_wl14_hann_r1_s1", "psd_wl16_hann_r1_s1", "psd_wl12_hann_r1_s0",
        "psd_wl16_hann_r1_s0", "bsp_wl10_hann_r1", "bsp_wl12_hann_r1", "bsp_wl14_hann_r1", "bsp_wl16_hann_r1"]
COLUMNS = ["tag", "kind", "wl", "squarer", "frames", "segments", "samples", "unit", "state", "cycles"]


def names(path: str) -> dict[int, str]:
    vals = rtlparse.state_values((ROOT / path).read_text())
    return {v: k for k, v in vals.items() if re.fullmatch(r"[TBSMWR]_[A-Z0-9]+", k)}


def defines(tag: str) -> dict[str, int]:
    text = (M.WORK / f"{tag}.vh").read_text()
    return {k: int(v) for k, v in re.findall(r"(?m)^`define (\w+) (-?\d+)$", text)}


def rows_for(c, top_names, eng_names) -> list[dict]:
    log = (M.WORK / f"{c.tag}.log").read_text()
    assert re.search(r"TB_RESULT: PASS", log), c.tag
    d = defines(c.tag)
    if c.kind == "psd":
        frames, segments, samples = d["PSD_NCHUNKS"], d["PSD_S"], 512 * d["PSD_NCHUNKS"]
    else:
        frames = segments = d["BSP_S"]
        samples = d["BSP_NSAMPLES"]
    rows = []
    for unit, state, cyc in re.findall(r"^OCC,(\w+),(\d+),(\d+)$", log, re.M):
        u = "top" if unit.endswith("top") else "engine"
        name = (top_names if u == "top" else eng_names)[c.kind].get(int(state), state)
        rows.append({"tag": c.tag, "kind": c.kind, "wl": c.wl, "squarer": c.squarer if c.kind == "psd" else "-", "frames": frames,
                     "segments": segments, "samples": samples, "unit": u, "state": name, "cycles": cyc})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tabulate", action="store_true", help="read the logs of an earlier run instead of simulating")
    args = ap.parse_args()
    cfgs = {c.tag: c for c in M.configurations()}
    top_names = {"psd": names("rtl/bt_psd_top.v"), "bsp": names("rtl/bt_bispectrum_top.v")}
    eng_names = {"psd": names("rtl/psd_engine.v"), "bsp": names("rtl/bispectrum_engine.v")}
    rows = []
    for tag in TAGS:
        c = cfgs[tag]
        if not args.tabulate:
            M.make_vectors(c)
            result, _ = M.simulate(c, "iverilog", "vvp")
            if result != "PASS":
                print(f"{tag}: {result}", file=sys.stderr)
                return 1
        r = rows_for(c, top_names, eng_names)
        rows += r
        total = sum(int(x["cycles"]) for x in r if x["unit"] == "top")
        print(f"{tag:22s} PASS  {total:7d} cycles for {r[0]['samples']} samples", flush=True)
    with (RESULTS / "hw_cycles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
