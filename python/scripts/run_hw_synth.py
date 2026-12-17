"""Synthesise the RTL for the Xilinx 7-series with Yosys and tabulate the resources, per configuration and per block.

    python python/scripts/run_hw_synth.py            # all 23 configurations (about seven minutes)
    python python/scripts/run_hw_synth.py --only xc7_psd_wl12_s1 xc7_bsp_wl12
    python python/scripts/run_hw_synth.py --check     # resynthesise and compare with the stored results
    python python/scripts/run_hw_synth.py --tabulate  # rebuild the tables from results/hw/xc7/*.stat.json

For each configuration Yosys runs ``synth_xilinx -family xc7 -noiopad`` on one top level with the parameters set by
``hierarchy -chparam``; the hierarchy is kept, so the cells can be attributed to the modules
(``btpsd.hwreport.expand``).  The configurations are the two top levels at WL = 10 to 16 (the PSD with both squarers),
both again with the multipliers mapped to LUTs (``-nodsp``), and the FFT core alone at every WL from 8 to 16, which shows
how the cost of its bank crossbar depends on the word width.

This is a technology mapping by an open-source tool, not a Vivado run: the counts are those of Yosys's mapping of this
repository's RTL (no timing-driven optimisation, no cross-module optimisation, inverters left as INV cells and counted
apart from the LUTs) and are not the paper's Table 9, which reports the authors' implementation.

Writes ``results/hw/xc7/<tag>.stat.txt`` (the Yosys report) and ``<tag>.stat.json``, ``results/hw_synth_xc7.csv`` (one
row per configuration) and ``results/hw_synth_xc7_blocks.csv`` (one row per configuration and block).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from _common import RESULTS, ROOT

from btpsd import hwreport as H

OUT = RESULTS / "hw" / "xc7"
RTL_PSD = ["bt_psd_top.v", "psd_engine.v", "fft512_mem.v", "r8_butterfly.v", "cru_rotate.v", "cru_rom.v", "mag_sq_odd.v",
           "ram_1r1w.v", "delay_line.v"]
RTL_BSP = ["bt_bispectrum_top.v", "bispectrum_engine.v", "fft512_mem.v", "r8_butterfly.v", "cru_rotate.v", "cru_rom.v",
           "ram_1r1w.v", "delay_line.v"]
RTL_FFT = ["fft512_mem.v", "r8_butterfly.v", "cru_rotate.v", "cru_rom.v", "ram_1r1w.v", "delay_line.v"]
RTL = {"bt_psd_top": RTL_PSD, "bt_bispectrum_top": RTL_BSP, "fft512_mem": RTL_FFT}
KIND = {"bt_psd_top": "psd", "bt_bispectrum_top": "bsp", "fft512_mem": "fft"}
SUMMARY = ["tag", "top", "wl", "squarer", "dsp_mapping", "lut_total", "lut_logic", "lut_as_memory", "lut_as_srl", "ff", "carry4",
           "muxf", "bram36", "dsp", "inv", "yosys_seconds"]
BLOCK_COLS = ["tag", "block", "lut", "lut_as_memory", "srl", "ff", "carry4", "muxf", "bram36", "dsp", "inv"]


@dataclass(frozen=True)
class Config:
    top: str
    wl: int
    squarer: str = ""  # PSD only: "serial" (SQ_SERIAL = 1) or "multiplier" (0)
    nodsp: bool = False
    params: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def tag(self) -> str:
        sq = {"serial": "_s1", "multiplier": "_s0", "": ""}[self.squarer]
        return f"xc7_{KIND[self.top]}_wl{self.wl}{sq}" + ("_nodsp" if self.nodsp else "")


def configurations() -> list[Config]:
    cfgs = [Config("bt_psd_top", wl, "serial", params={"SQ_SERIAL": 1}) for wl in (10, 12, 14, 16)]
    cfgs += [Config("bt_psd_top", wl, "multiplier", params={"SQ_SERIAL": 0}) for wl in (10, 12, 14, 16)]
    cfgs += [Config("bt_bispectrum_top", wl) for wl in (10, 12, 14, 16)]
    cfgs += [Config("bt_psd_top", 12, "serial", nodsp=True, params={"SQ_SERIAL": 1}), Config("bt_bispectrum_top", 12, nodsp=True)]
    cfgs += [Config("fft512_mem", wl) for wl in range(8, 17)]
    return cfgs


def script(c: Config) -> str:
    files = " ".join(f"rtl/{f}" for f in RTL[c.top])
    chparam = " ".join(f"-chparam {k} {v}" for k, v in {"WL": c.wl, **c.params}.items())
    stem = (OUT / c.tag).relative_to(ROOT).as_posix()
    return "\n".join([
        f"read_verilog -I rtl {files}",
        f"hierarchy -check -top {c.top} {chparam}",
        f"synth_xilinx -family xc7 -noiopad -top {c.top}" + (" -nodsp" if c.nodsp else ""),
        f"tee -o {stem}.stat.txt stat -tech xilinx",
        f"tee -q -o {stem}.stat.json stat -json -tech xilinx",
    ]) + "\n"


def run(c: Config, yosys: str) -> float:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run([yosys, "-q", "-p", script(c).replace("\n", "; ")], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"yosys failed on {c.tag}:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
    # the text report carries the run's absolute paths nowhere; keep it as written
    return time.time() - t0


def rows_of(c: Config, seconds: float | None) -> tuple[dict, list[dict]]:
    e = H.expand(json.loads((OUT / f"{c.tag}.stat.json").read_text()))
    s = H.xc7_summary(e)
    row = {"tag": c.tag, "top": c.top, "wl": c.wl, "squarer": c.squarer or "-", "dsp_mapping": "LUTs only" if c.nodsp else "DSP48E1",
           **s, "yosys_seconds": "" if seconds is None else f"{seconds:.0f}"}
    blocks = []
    for b in H.BLOCKS:
        if b not in e["blocks"]:
            continue
        k = e["blocks"][b]
        blocks.append({"tag": c.tag, "block": b, "lut": k.get("LUT", 0), "lut_as_memory": H.lutram_luts(e["block_cells"][b]),
                       "srl": k.get("SRL", 0), "ff": k.get("FF", 0), "carry4": k.get("CARRY4", 0), "muxf": k.get("MUXF", 0),
                       "bram36": k.get("RAMB36E1", 0) + k.get("RAMB18E1", 0) / 2, "dsp": k.get("DSP48E1", 0),
                       "inv": k.get("INV", 0)})
    return row, blocks


def _write(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, help="run only these tags")
    ap.add_argument("--list", action="store_true", help="print the configurations and exit")
    ap.add_argument("--check", action="store_true", help="resynthesise into a scratch folder and compare with results/")
    ap.add_argument("--tabulate", action="store_true", help="rebuild the two tables from the stored reports, without Yosys")
    ap.add_argument("--yosys", default="yosys")
    args = ap.parse_args()
    cfgs = configurations()
    if args.only:
        cfgs = [c for c in cfgs if c.tag in set(args.only)]
    if args.list:
        print("\n".join(c.tag for c in cfgs))
        return 0
    if args.check:
        return check(cfgs, args.yosys)
    if args.tabulate:
        secs = {r["tag"]: r["yosys_seconds"] for r in csv.DictReader((RESULTS / "hw_synth_xc7.csv").open())}
        summary, blocks = [], []
        for c in cfgs:
            row, b = rows_of(c, None)
            row["yosys_seconds"] = secs.get(c.tag, "")
            summary.append(row)
            blocks += b
        if args.only:
            summary, blocks = _merge(summary, blocks)
        _write(RESULTS / "hw_synth_xc7.csv", SUMMARY, summary)
        _write(RESULTS / "hw_synth_xc7_blocks.csv", BLOCK_COLS, blocks)
        return 0

    summary, blocks = [], []
    for c in cfgs:
        seconds = run(c, args.yosys)
        row, b = rows_of(c, seconds)
        summary.append(row)
        blocks += b
        print(f"{c.tag:24s} LUT {row['lut_total']:6d}  FF {row['ff']:5d}  DSP {row['dsp']:4d}  BRAM36 {row['bram36']:4}  ({seconds:.0f} s)",
              flush=True)
    if args.only:  # merge into the stored tables
        summary, blocks = _merge(summary, blocks)
    _write(RESULTS / "hw_synth_xc7.csv", SUMMARY, summary)
    _write(RESULTS / "hw_synth_xc7_blocks.csv", BLOCK_COLS, blocks)
    return 0


def _merge(summary: list[dict], blocks: list[dict]) -> tuple[list[dict], list[dict]]:
    tags = [c.tag for c in configurations()]
    old_s = {r["tag"]: r for r in csv.DictReader((RESULTS / "hw_synth_xc7.csv").open())} if (RESULTS / "hw_synth_xc7.csv").exists() else {}
    old_b = list(csv.DictReader((RESULTS / "hw_synth_xc7_blocks.csv").open())) if (RESULTS / "hw_synth_xc7_blocks.csv").exists() else []
    new_tags = {r["tag"] for r in summary}
    s = {**old_s, **{r["tag"]: r for r in summary}}
    b = [r for r in old_b if r["tag"] not in new_tags] + blocks
    return [s[t] for t in tags if t in s], sorted(b, key=lambda r: (tags.index(r["tag"]), H.BLOCKS.index(r["block"])))


def check(cfgs: list[Config], yosys: str) -> int:
    """Resynthesise and compare the cell counts with results/hw_synth_xc7.csv (the Yosys version must match)."""
    global OUT
    stored = {r["tag"]: r for r in csv.DictReader((RESULTS / "hw_synth_xc7.csv").open())}
    import tempfile
    bad = 0
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        OUT = Path(tmp)
        for c in cfgs:
            run(c, yosys)
            row, _ = rows_of(c, None)
            want = stored[c.tag]
            diff = {k: (want[k], row[k]) for k in SUMMARY[5:-1] if str(row[k]) != str(want[k])}
            print(f"{c.tag:24s} {'same' if not diff else diff}", flush=True)
            bad += bool(diff)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
