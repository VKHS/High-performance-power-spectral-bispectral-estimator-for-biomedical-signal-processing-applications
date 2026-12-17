"""Reading the reports of the open-source hardware flows: Yosys cell statistics and nextpnr place-and-route reports.

``python/scripts/run_hw_synth.py`` and ``run_hw_pnr.py`` write the reports, ``make_hw_figures.py`` draws them and the tests
check them.  Everything here describes this repository's RTL as mapped by Yosys and nextpnr; it says nothing about the
implementation behind Table 9 of the paper, which used a different design flow and its own HDL.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

#: functional block of a cell: that of its nearest ancestor module in this table (the module itself included)
BLOCK_OF = {
    "cru_rom": "rotator ROMs",
    "cru_rotate": "rotators",
    "r8_butterfly": "butterfly",
    "fft512_mem": "FFT memory, crossbar and control",
    "mag_sq_odd": "squarer",
    "psd_engine": "PSD engine",
    "bispectrum_engine": "bispectrum engine",
    "bt_psd_top": "top level",
    "bt_bispectrum_top": "top level",
}
#: drawing order of the blocks
BLOCKS = ["FFT memory, crossbar and control", "butterfly", "rotators", "rotator ROMs", "PSD engine", "squarer",
          "bispectrum engine", "top level"]

#: LUTs that one distributed-RAM primitive of the 7-series occupies
XC7_LUTRAM_LUTS = {"RAM32M": 4, "RAM64M": 4, "RAM32X1D": 2, "RAM64X1D": 2, "RAM128X1D": 4, "RAM256X1S": 4, "RAM32X1S": 1,
                   "RAM64X1S": 1, "RAM128X1S": 2}


def base_name(module: str) -> str:
    """``$paramod$<hash>\\fft512_mem`` -> ``fft512_mem``; ``\\bt_psd_top`` -> ``bt_psd_top``."""
    return re.sub(r"^\$paramod\$[0-9a-f]+\\", "", module).lstrip("\\")


def xc7_class(cell: str) -> str:
    """Resource class of a 7-series cell.  Inverters are a class of their own: Yosys leaves them as INV cells, which a
    vendor flow absorbs into the LUTs, flip-flops or DSP slices they drive, so they are not counted as LUTs."""
    if re.fullmatch(r"LUT[1-6]", cell):
        return "LUT"
    if cell == "INV":
        return "INV"
    if re.fullmatch(r"FD[CPRS]E(_1)?|FD[CPRS]|LD[CP]E?", cell):
        return "FF"
    if cell == "CARRY4":
        return "CARRY4"
    if cell in ("MUXF7", "MUXF8"):
        return "MUXF"
    if cell in ("SRL16E", "SRLC32E", "SRLC16E"):
        return "SRL"
    if cell in XC7_LUTRAM_LUTS:
        return "LUTRAM"
    if cell in ("RAMB18E1", "RAMB36E1"):
        return cell
    if cell.startswith("DSP48"):
        return "DSP48E1"
    if cell in ("IBUF", "OBUF", "IOBUF", "BUFG", "OBUFT", "IBUFG"):
        return "IO"
    return "other"


def ecp5_class(cell: str) -> str:
    return {"LUT4": "LUT4", "CCU2C": "CCU2C", "PFUMX": "MUX", "L6MUX21": "MUX", "TRELLIS_FF": "FF",
            "TRELLIS_DPR16X4": "DPRAM", "DP16KD": "EBR", "MULT18X18D": "MULT18", "ALU54B": "ALU54"}.get(cell, "other")


def expand(stat: dict, classify=xc7_class) -> dict:
    """Totals of a hierarchical ``stat -json`` report, per class, per block and per module type.

    Every module of the hierarchy is visited once per path from the top, with the number of instances along that
    path, so a module used twice (the two FFT cores) counts twice.  The primitive cells of each visit go to the
    block of the nearest ancestor listed in ``BLOCK_OF`` and to the module's own name.  Returns
    ``{"top", "total": {class: n}, "cells": {cell: n}, "blocks": {block: {class: n}}, "block_cells": {block: {cell: n}},
    "modules": {module: {class: n}}, "instances": {module: n}}``; ``total`` equals the totals that Yosys reports for the
    whole design.
    """
    mods = stat["modules"]

    def module_key(cell: str) -> str | None:  # a cell that is an instance of a module of the design
        return cell if cell in mods else ("\\" + cell if "\\" + cell in mods else None)

    children = {module_key(k) for m in mods.values() for k in m["num_cells_by_type"]} - {None}
    tops = [k for k in mods if k not in children]
    assert len(tops) == 1, tops
    top = tops[0]
    out = {"top": base_name(top), "total": defaultdict(int), "cells": defaultdict(int),
           "blocks": defaultdict(lambda: defaultdict(int)), "block_cells": defaultdict(lambda: defaultdict(int)),
           "modules": defaultdict(lambda: defaultdict(int)), "instances": defaultdict(int)}

    def walk(key: str, mult: int, block: str) -> None:
        name = base_name(key)
        block = BLOCK_OF.get(name, block)
        out["instances"][name] += mult
        for cell, n in mods[key]["num_cells_by_type"].items():
            if module_key(cell):
                walk(module_key(cell), mult * n, block)
                continue
            c = classify(cell)
            out["total"][c] += mult * n
            out["cells"][cell] += mult * n
            out["blocks"][block][c] += mult * n
            out["block_cells"][block][cell] += mult * n
            out["modules"][name][c] += mult * n

    walk(top, 1, "top level")
    design = {k: v for k, v in stat["design"]["num_cells_by_type"].items() if not module_key(k)}
    assert dict(out["cells"]) == design, "the expansion must give the design totals that Yosys reports"
    return {k: (dict(v) if not isinstance(v, str) else v) for k, v in out.items()} | {
        "blocks": {b: dict(c) for b, c in out["blocks"].items()},
        "block_cells": {b: dict(c) for b, c in out["block_cells"].items()},
        "modules": {m: dict(c) for m, c in out["modules"].items()}}


def lutram_luts(cells: dict) -> int:
    """LUTs occupied by the distributed-RAM cells among ``cells`` ({cell type: count})."""
    return sum(XC7_LUTRAM_LUTS[c] * n for c, n in cells.items() if c in XC7_LUTRAM_LUTS)


def xc7_summary(e: dict) -> dict:
    """Headline numbers of an expanded 7-series report: LUTs (logic, memory, shift registers; LUT1 to LUT6, without the
    INV cells), flip-flops, carry chains, wide muxes, block RAM tiles (36 kb), DSP slices and the INV cells."""
    t, mem = e["total"], lutram_luts(e["cells"])
    return {
        "lut_logic": t.get("LUT", 0),
        "lut_as_memory": mem,
        "lut_as_srl": t.get("SRL", 0),
        "lut_total": t.get("LUT", 0) + mem + t.get("SRL", 0),
        "ff": t.get("FF", 0),
        "carry4": t.get("CARRY4", 0),
        "muxf": t.get("MUXF", 0),
        "bram36": t.get("RAMB36E1", 0) + t.get("RAMB18E1", 0) / 2,
        "dsp": t.get("DSP48E1", 0),
        "inv": t.get("INV", 0),
    }


# ---------------------------------------------------------------------------------------------------------------
# nextpnr
# ---------------------------------------------------------------------------------------------------------------
def nextpnr_report(path: Path | str) -> dict:
    """Fmax, utilisation and the critical path of a ``nextpnr-ecp5 --report`` JSON file."""
    r = json.loads(Path(path).read_text())
    fmax = {clk: (v["achieved"], v["constraint"]) for clk, v in r.get("fmax", {}).items()}
    util = {k: (v["used"], v["available"]) for k, v in r.get("utilization", {}).items()}
    crit = []
    for p in r.get("critical_paths", []):
        if p.get("from") != p.get("to"):
            continue
        steps = [{"type": s["type"], "delay": s["delay"], "from_cell": s["from"]["cell"], "to_cell": s["to"]["cell"],
                  "net": s.get("net", "")} for s in p["path"]]
        crit.append({"clock": p["from"], "steps": steps, "delay": sum(s["delay"] for s in steps)})
    return {"fmax": fmax, "utilization": util, "critical_paths": crit}


def path_modules(cell: str) -> list[str]:
    """Instance path of a cell of a hierarchical netlist (``u_bfly.gen_rot[3].u_rot.p_ra_SB_...`` -> its scopes)."""
    parts = re.split(r"\.(?![^\[]*\])", cell)
    return [p for p in parts[:-1]]
