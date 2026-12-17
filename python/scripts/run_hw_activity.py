"""Switching activity and memory traffic of the RTL, measured in simulation (Icarus Verilog).

    python python/scripts/run_hw_activity.py          # the PSD, bispectrum and FFT testbenches (about five minutes)
    python python/scripts/run_hw_activity.py --only fft

Each testbench is compiled with a small module that dumps every net under the design (``$dumpvars``) into a named pipe;
``vcd_activity.c`` (compiled here with cc -O2) reads the pipe as the simulation runs, so the dump is never stored.  It
counts the bit toggles (0 <-> 1) of every net per module instance, per window of clock cycles and per phase (the values of
the state registers ``st`` in that cycle), and the cycles in which each RAM's write enable is 1.  The testbench must
still pass: the dump does not change the simulation.

Toggles are a measure of switching activity in the RTL, the main term of dynamic power; they are not a power figure
(no capacitances, no technology).  The clock is not counted, and neither are the variables of Verilog functions (one
static copy shared by all calls, which changes with every call and not with the hardware).  Memory arrays
(``reg [..] mem [..]``) are not dumped, so their bit flips are not counted; their traffic is the write-enable count.

Writes the raw counts to ``results/hw/activity/<tb>_*.csv`` and, aggregated per functional block
(``btpsd.hwreport.BLOCKS``), ``results/hw_activity_blocks.csv``, ``hw_activity_phases.csv``, ``hw_activity_windows.csv``
and ``hw_memory_writes.csv``; ``results/hw_state_timeline.csv`` lists the intervals of every state register (top level,
FFT cores, engine) with the state names of the RTL; the engines change state several times per bin, so their intervals
are runs of one stage (for example ``M_*``, the merge), with the cycles of each state of the run.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from pathlib import Path

from _common import RESULTS, ROOT

from btpsd import rtlparse

RAW = RESULTS / "hw" / "activity"
CRU = ["rtl/cru_rom.v", "rtl/cru_rotate.v"]
BFLY = ["rtl/delay_line.v", *CRU, "rtl/r8_butterfly.v"]
FFT = ["rtl/ram_1r1w.v", *BFLY, "rtl/fft512_mem.v"]
TESTBENCHES = {
    # tag: (testbench module, sources, cycles per window, top RTL file, engine RTL file)
    "psd": ("tb_psd_top", ["tb/tb_psd_top.v", *FFT, "rtl/mag_sq_odd.v", "rtl/psd_engine.v", "rtl/bt_psd_top.v"], 512,
            "rtl/bt_psd_top.v", "rtl/psd_engine.v"),
    "bsp": ("tb_bispectrum_top", ["tb/tb_bispectrum_top.v", *FFT, "rtl/bispectrum_engine.v", "rtl/bt_bispectrum_top.v"], 256,
            "rtl/bt_bispectrum_top.v", "rtl/bispectrum_engine.v"),
    "fft": ("tb_fft512_mem", ["tb/tb_fft512_mem.v", *FFT], 64, "rtl/fft512_mem.v", None),
}
DUMP = """module hw_dump;
    initial begin
        $dumpfile(`DUMPFILE);
        $dumpvars(0, `DUMPTOP);
    end
endmodule
"""
RAMS = ("u_ram", "u_xseg", "u_acc", "u_sa", "u_sb", "u_accr", "u_acci", "u_half")


def block_of(path: str, tb: str) -> str | None:
    """Functional block (as in btpsd.hwreport.BLOCKS) of a scope of the dump; None for the testbench itself."""
    parts = path.split(".")
    if len(parts) < 2 or parts[1] != "dut":
        return None
    inner = parts[2:]
    in_fft = tb == "fft" or any(p in ("u_core", "u_core0", "u_core1") for p in inner)
    if "u_rom" in inner:
        return "rotator ROMs"
    if any(p in ("u_w1", "u_w2", "u_w3", "u_tw") for p in inner):
        return "rotators"
    if "u_bf" in inner:
        return "butterfly"
    if in_fft:
        return "FFT memory, crossbar and control"
    if "u_sq" in inner:
        return "squarer"
    if "u_eng" in inner:
        return "PSD engine" if tb == "psd" else "bispectrum engine"
    return "top level"


def phase_label(values: list[int], paths: list[str], names: dict[str, dict[int, str]], tb: str) -> str:
    """'T_SEG/M_A' style label of a phase: the top-level state, and the engine state while the engine runs."""
    by = {p.rsplit(".", 2)[-2] if p.count(".") > 1 else "dut": v for p, v in zip(paths, values)}
    if tb == "fft":
        return names["top"].get(values[0], str(values[0]))
    top = names["top"].get(by.get("dut", -1), "?")
    eng = names["engine"].get(by.get("u_eng", -1), "?")
    if top in ("T_SEG", "B_ENG") or eng not in ("S_IDLE", "?"):
        return f"{top}/{eng}"
    return top


def _state_names(path: str | None) -> dict[int, str]:
    if path is None:
        return {}
    vals = rtlparse.state_values((ROOT / path).read_text())
    return {v: k for k, v in vals.items() if re.fullmatch(r"[TBSMWRE]{1,2}T?_[A-Z0-9]+|ST_[A-Z]+", k)}


def simulate(tag: str, tool: Path, work: Path) -> Path:
    tb, files, window, _, _ = TESTBENCHES[tag]
    (work / "hw_dump.v").write_text(DUMP)
    fifo = work / f"{tag}.vcd"
    os.mkfifo(fifo)
    vvp = work / f"{tag}.vvp"
    comp = subprocess.run(["iverilog", "-g2005", "-I", "rtl", "-I", "sim/vectors", f'-DDUMPFILE="{fifo}"', f"-DDUMPTOP={tb}.dut",
                           "-s", tb, "-s", "hw_dump", "-o", str(vvp), *files, str(work / "hw_dump.v")],
                          cwd=ROOT, capture_output=True, text=True)
    if comp.returncode:
        raise RuntimeError(comp.stderr[-2000:])
    prefix = work / tag
    reader = subprocess.Popen([str(tool), f"{tb}.dut.clk", str(window), str(prefix)], stdin=subprocess.PIPE)

    def pump() -> None:  # copy the pipe into the reader; opening the pipe waits until the simulator opens it
        with open(fifo, "rb") as f:
            while chunk := f.read(1 << 20):
                reader.stdin.write(chunk)
        reader.stdin.close()

    t = threading.Thread(target=pump)
    t.start()
    sim = subprocess.run(["vvp", "-n", str(vvp)], cwd=ROOT, capture_output=True, text=True)
    if t.is_alive() and not sim.stdout:  # the simulator never opened the dump: release the reader
        open(fifo, "wb").close()
    t.join()
    if reader.wait() != 0:
        raise RuntimeError(f"vcd_activity failed on {tag}")
    m = re.search(r"TB_RESULT: (PASS|FAIL)[^\n]*", sim.stdout)
    if not m or m.group(1) != "PASS":
        raise RuntimeError(f"{tb} did not pass with the dump attached:\n{sim.stdout[-1500:]}")
    print(f"{tb}: {m.group(0)}", flush=True)
    return prefix


def _read(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def aggregate(tag: str, prefix: Path) -> dict[str, list[dict]]:
    tb, _, window, top_rtl, eng_rtl = TESTBENCHES[tag]
    scopes = {int(r["scope"]): r["path"] for r in _read(Path(f"{prefix}_scopes.csv"))}
    block = {s: block_of(p, tag) for s, p in scopes.items()}
    summary = {r["key"]: int(r["value"]) for r in _read(Path(f"{prefix}_summary.csv"))}
    cycles = summary["cycles"]
    out: dict[str, list[dict]] = defaultdict(list)

    tot = defaultdict(int)
    for r in _read(Path(f"{prefix}_toggles.csv")):
        b = block[int(r["scope"])]
        if b:
            tot[b] += int(r["toggles"])
    for b, n in tot.items():
        out["blocks"].append({"tb": tag, "block": b, "cycles": cycles, "toggles": n, "toggles_per_cycle": f"{n / cycles:.2f}"})

    win = defaultdict(int)
    for r in _read(Path(f"{prefix}_toggles.csv")):
        b = block[int(r["scope"])]
        if b:
            win[(int(r["window"]), b)] += int(r["toggles"])
    for (w, b), n in sorted(win.items()):
        out["windows"].append({"tb": tag, "window": w, "first_cycle": w * window, "window_cycles": window, "block": b, "toggles": n})

    paths = [r["path"] for r in _read(Path(f"{prefix}_state_paths.csv"))]
    names = {"top": _state_names(top_rtl), "engine": _state_names(eng_rtl)}
    label = {}
    pcyc = defaultdict(int)
    for r in _read(Path(f"{prefix}_phases.csv")):
        vals = [int(v) for v in r["values"].split(":")]
        label[int(r["phase"])] = phase_label(vals, paths, names, tag)
        pcyc[label[int(r["phase"])]] += int(r["cycles"])
    ptog, pwe = defaultdict(int), defaultdict(int)
    for r in _read(Path(f"{prefix}_phase_toggles.csv")):
        lab, s = label[int(r["phase"])], int(r["scope"])
        if block[s]:
            ptog[(lab, block[s])] += int(r["toggles"])
        if int(r["we_cycles"]) and scopes[s].rsplit(".", 1)[-1] in RAMS:
            pwe[(lab, scopes[s].split(".", 2)[2])] += int(r["we_cycles"])
    for (lab, b), n in sorted(ptog.items()):
        out["phases"].append({"tb": tag, "phase": lab, "cycles": pcyc[lab], "block": b, "toggles": n,
                              "toggles_per_cycle": f"{n / pcyc[lab]:.2f}"})
    for (lab, ram), n in sorted(pwe.items()):
        out["memory"].append({"tb": tag, "phase": lab, "ram": ram, "write_cycles": n, "phase_cycles": pcyc[lab]})
    return out


#: stages of the engines: the engine FSMs step through several states for every bin, so the timeline keeps runs of
#: one stage (consecutive states of the same group) and not every state change
STAGES = {"psd": {"M": "M_*", "W": "W_*"}, "bsp": {"W": "W_*", "R": "R_*, T_*", "T": "R_*, T_*"}, "fft": {}}


def timeline(tag: str, prefix: Path) -> list[dict]:
    """Intervals of each state register: unit (top, core, core0, core1, engine), state or engine stage, first cycle,
    length, and for an engine stage the cycles of each of its states."""
    _, _, _, top_rtl, eng_rtl = TESTBENCHES[tag]
    names = {"top": _state_names(top_rtl), "engine": _state_names(eng_rtl), "core": _state_names("rtl/fft512_mem.v")}
    cycles = {r["key"]: int(r["value"]) for r in _read(Path(f"{prefix}_summary.csv"))}["cycles"]
    changes = defaultdict(list)
    for r in _read(Path(f"{prefix}_state.csv")):
        changes[r["path"]].append((max(int(r["cycle"]), 0), int(r["value"])))
    rows = []
    for path, ch in changes.items():
        inst = path.split(".")[-2]
        unit = "core" if tag == "fft" else {"dut": "top", "u_eng": "engine"}.get(inst, inst.replace("u_", ""))
        kind = "core" if unit.startswith("core") else unit
        merged: list[list[int]] = []
        for c, v in sorted(ch):
            if merged and merged[-1][0] == c:
                merged[-1][1] = v  # several changes in one cycle: the last one stands
            elif not merged or merged[-1][1] != v:
                merged.append([c, v])
        spans = []
        for i, (c, v) in enumerate(merged):
            end = merged[i + 1][0] if i + 1 < len(merged) else cycles
            if end > c:
                spans.append((names[kind].get(v, str(v)), c, end - c))
        for state, c, n, detail in _stages(spans, STAGES[tag] if kind == "engine" else {}):
            rows.append({"tb": tag, "unit": unit, "state": state, "first_cycle": c, "cycles": n, "states": detail})
    order = ["top", "core", "core0", "core1", "engine"]
    return sorted(rows, key=lambda r: (order.index(r["unit"]), r["first_cycle"]))


def _stages(spans, groups: dict[str, str]):
    """Runs of consecutive spans of one stage (states with the same first letter, as listed in ``groups``)."""
    out: list[list] = []
    for state, c, n in spans:
        g = groups.get(state[0]) if not state.startswith("S_") else None
        label = g or state
        if out and out[-1][0] == label and g:
            out[-1][2] += n
            out[-1][3][state] = out[-1][3].get(state, 0) + n
        else:
            out.append([label, c, n, {state: n}])
    for label, c, n, d in out:
        yield label, c, n, ";".join(f"{k}:{v}" for k, v in d.items()) if len(d) > 1 or label != next(iter(d)) else ""


COLUMNS = {
    "blocks": ["tb", "block", "cycles", "toggles", "toggles_per_cycle"],
    "phases": ["tb", "phase", "cycles", "block", "toggles", "toggles_per_cycle"],
    "windows": ["tb", "window", "first_cycle", "window_cycles", "block", "toggles"],
    "memory": ["tb", "phase", "ram", "write_cycles", "phase_cycles"],
    "timeline": ["tb", "unit", "state", "first_cycle", "cycles", "states"],
}
FILES = {"blocks": "hw_activity_blocks.csv", "phases": "hw_activity_phases.csv", "windows": "hw_activity_windows.csv",
         "memory": "hw_memory_writes.csv", "timeline": "hw_state_timeline.csv"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(TESTBENCHES), default=None)
    args = ap.parse_args()
    tags = args.only or list(TESTBENCHES)
    RAW.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[dict]] = {k: [] for k in COLUMNS}
    if args.only:  # keep the stored rows of the other testbenches
        for k, f in FILES.items():
            if (RESULTS / f).exists():
                tables[k] = [r for r in _read(RESULTS / f) if r["tb"] not in tags]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        tool = work / "vcd_activity"
        subprocess.run(["cc", "-O2", "-o", str(tool), str(Path(__file__).with_name("vcd_activity.c"))], check=True)
        for tag in tags:
            prefix = simulate(tag, tool, work)
            for part in ("scopes", "toggles", "we", "state_paths", "phases", "phase_toggles", "summary"):
                (RAW / f"{tag}_{part}.csv").write_text(Path(f"{prefix}_{part}.csv").read_text())
            for k, rows in aggregate(tag, RAW / tag).items():
                tables[k] += rows
            tables["timeline"] += timeline(tag, prefix)  # from the full list of state changes, which is not kept
    order = list(TESTBENCHES)
    for k, f in FILES.items():
        rows = sorted(tables[k], key=lambda r: order.index(r["tb"]))
        with (RESULTS / f).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS[k], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
