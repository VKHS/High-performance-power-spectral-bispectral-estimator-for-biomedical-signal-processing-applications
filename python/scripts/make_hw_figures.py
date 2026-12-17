"""Figure sheets 32-37: hardware analysis of the reference RTL, from the runs of the open-source tools in ``results/``.

* fig32: where the logic goes, per block (Yosys ``synth_xilinx`` of the two top levels; ``results/hw_synth_xc7*.csv``)
* fig33: resources against word length, and the cost of the FFT core's bank crossbar (same source)
* fig34: routed timing on a Lattice ECP5: Fmax, critical paths, utilisation (nextpnr; ``results/hw_pnr_ecp5.csv``,
  ``results/hw/ecp5/*.report.json``)
* fig35: where the clock cycles go, and the throughput that follows (Icarus Verilog runs; ``results/hw_cycles.csv``,
  ``results/hw_state_timeline.csv``; the throughput is derived from the measured cycles and the routed Fmax)
* fig36: switching activity of the RTL in simulation (``results/hw_activity_*.csv``, ``results/hw_memory_writes.csv``)
* fig37: Table 9 of the paper, drawn (paper-reported values only, hollow markers)

Every number on sheets 32 to 36 is read from those files, which the scripts ``run_hw_*.py`` write; nothing on them comes
from the paper, and the paper's values on sheet 37 are drawn as hollow black marks, as on every sheet of this repository.
The tools are Yosys 0.33, nextpnr-ecp5 0.6 and Icarus Verilog 12.0 (``results/hw_provenance.json``); this is not the
paper's Vivado flow on an Artix-7, and nothing here is a power figure.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from _common import DATA, FIGS, RESULTS
from _sheet import PAPER, card, cmap_blue, labels, legend
from btpsd import hwreport as H
from btpsd.viz import GRID, INK, INK2, MUTED, PAL, Diagram, tint

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (PAL[k] for k in ("blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red"))
#: one colour per functional block on every sheet (colour follows the block); "top level" is the grey remainder
COLOUR = {"FFT memory, crossbar and control": BLUE, "rotators": ORANGE, "butterfly": AQUA, "rotator ROMs": YELLOW,
          "PSD engine": MAGENTA, "squarer": GREEN, "bispectrum engine": VIOLET, "top level": MUTED}
#: stacking order (bottom to top) and the short names used where space is tight
STACK = ["FFT memory, crossbar and control", "rotators", "butterfly", "rotator ROMs", "PSD engine", "squarer",
         "bispectrum engine", "top level"]
SHORT = {"FFT memory, crossbar and control": "FFT memory, crossbar, control", "rotators": "rotators", "butterfly": "butterfly",
         "rotator ROMs": "rotator ROMs", "PSD engine": "PSD engine", "squarer": "squarer", "bispectrum engine": "bispectrum engine",
         "top level": "top level"}
SRC_SYNTH = "Yosys 0.33 synth_xilinx (7-series cells, hierarchy kept) of this repository's RTL"


def _n(v) -> str:
    """Integer with a space as thousands separator, as in the text of the repository."""
    return f"{int(round(v)):,}".replace(",", " ")


def _on(col: str) -> str:
    """Text colour on a fill of ``col``: white on the dark fills, ink on the light ones."""
    return "#ffffff" if col in (BLUE, VIOLET, GREEN) else INK


def _read(name: str) -> list[dict]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def _num(v: str):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return int(f) if f.is_integer() and "." not in v else f


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
def synth() -> dict[str, dict]:
    return {r["tag"]: {k: _num(v) for k, v in r.items()} for r in _read("hw_synth_xc7.csv")}


def synth_blocks() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in _read("hw_synth_xc7_blocks.csv"):
        out[r["tag"]][r["block"]] = {k: _num(v) for k, v in r.items() if k not in ("tag", "block")}
    return out


def block_luts(b: dict) -> int:
    """LUTs a block occupies: logic LUTs, LUT-RAM and shift registers (INV cells not counted)."""
    return b["lut"] + b["lut_as_memory"] + b["srl"]


def pnr() -> dict[str, dict]:
    return {r["tag"]: {k: _num(v) for k, v in r.items()} for r in _read("hw_pnr_ecp5.csv")}


def pnr_report(tag: str) -> dict:
    return H.nextpnr_report(RESULTS / "hw" / "ecp5" / f"{tag}.report.json")


def cycles() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in _read("hw_cycles.csv"):
        c = out.setdefault(r["tag"], {"kind": r["kind"], "wl": int(r["wl"]), "squarer": r["squarer"], "frames": int(r["frames"]),
                                      "segments": int(r["segments"]), "samples": int(r["samples"]), "top": {}, "engine": {}})
        c[r["unit"]][r["state"]] = int(r["cycles"])
    for c in out.values():
        c["total"] = sum(c["top"].values())
    return out


def timeline(tb: str) -> dict[str, list[tuple[str, int, int]]]:
    out: dict[str, list] = defaultdict(list)
    for r in _read("hw_state_timeline.csv"):
        if r["tb"] == tb:
            out[r["unit"]].append((r["state"], int(r["first_cycle"]), int(r["cycles"])))
    return out


def steady(c: dict) -> dict:
    """Clock cycles per hop of new input samples once the pipeline is full, from the state counts of one run: the
    PSD takes a chunk of 512 samples (load, FFT, one segment of the engine); the bispectrum a hop of 256 (accept, copy,
    FFT, one frame of the engine).  Averages over the run; the squarer's share is data-dependent."""
    t, e = c["top"], c["engine"]
    if c["kind"] == "psd":
        hop = c["samples"] // c["frames"]
        sq = e["W_S"] / c["segments"]
        parts = {"input": t["T_LOAD"] / c["frames"], "FFT": t["T_FFT"] / c["frames"],
                 "engine": t["T_SEG"] / c["segments"] - sq, "squarer": sq}
    else:
        hop = (c["samples"] - 512) // (c["frames"] - 1)
        parts = {"input": hop + t["B_COPY"] / c["frames"], "FFT": t["B_FFT"] / c["frames"], "engine": t["B_ENG"] / c["frames"],
                 "squarer": 0.0}
    return {"hop": hop, "parts": parts, "cycles": sum(parts.values()), "per_sample": sum(parts.values()) / hop}


#: (cycle configuration, FFT-core run, engine run) of each configuration with a routed clock for all of its blocks
THROUGHPUT = [
    ("psd_wl12_hann_r1_s1", "ecp5_fft_wl12_s6_seed1", "ecp5_psdeng_wl12_sqs_s6_seed1", "PSD, WL 12, serial squarer"),
    ("psd_wl16_hann_r1_s1", "ecp5_fft_wl16_s6_seed1", "ecp5_psdeng_wl16_sqs_s6_seed1", "PSD, WL 16, serial squarer"),
    ("psd_wl12_hann_r1_s0", "ecp5_fft_wl12_s6_seed1", "ecp5_psdeng_wl12_sqm_s6_seed1", "PSD, WL 12, multiplier squarer"),
    ("bsp_wl12_hann_r1", "ecp5_fft_wl12_s6_seed1", "ecp5_bspeng_wl12_s6_seed1", "bispectrum, WL 12"),
    ("bsp_wl16_hann_r1", "ecp5_fft_wl16_s6_seed1", "ecp5_bspeng_wl16_s6_seed1", "bispectrum, WL 16"),
]


def throughput() -> list[dict]:
    """Input samples per second of each configuration at the routed clock of its slowest block (ECP5, speed 6): derived
    from measured numbers (cycles per input sample of the simulation, Fmax of nextpnr), an upper bound for the top level,
    whose own glue logic was not routed.  With the crossbar experiment's Fmax for the FFT core where it was routed."""
    C, P = cycles(), pnr()
    V = {int(r["wl"]): float(r["fmax_mhz"]) for r in xbar_variant() if str(r["measurement"]).startswith("nextpnr") and r.get("fmax_mhz") not in ("", None)}
    out = []
    for ctag, ftag, etag, name in THROUGHPUT:
        if ctag not in C or ftag not in P or etag not in P:
            continue
        st = steady(C[ctag])
        f_fft, f_eng = float(P[ftag]["fmax_mhz"]), float(P[etag]["fmax_mhz"])
        clk = min(f_fft, f_eng)
        wl = C[ctag]["wl"]
        clk_mux = min(V[wl], f_eng) if wl in V else None
        out.append({"config": ctag, "name": name, "per_sample": st["per_sample"], "fmax_fft": f_fft, "fmax_engine": f_eng, "clock": clk,
                    "limit": "FFT core" if f_fft <= f_eng else "engine", "samples_per_s": clk * 1e6 / st["per_sample"],
                    "clock_mux": clk_mux, "samples_per_s_mux": clk_mux * 1e6 / st["per_sample"] if clk_mux else None})
    return out


def provenance() -> dict:
    return json.loads((RESULTS / "hw_provenance.json").read_text())


# ---------------------------------------------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------------------------------------------
def squarify(values: list[float], x: float, y: float, w: float, h: float) -> list[tuple[float, float, float, float]]:
    """Squarified treemap (Bruls, Huizing and van Wijk, 2000) of ``values`` (sorted large to small) in the rectangle
    (x, y, w, h), first rows at the top left; returns one (x, y, w, h) per value, areas proportional to the values."""
    total = float(sum(values))
    areas = [v * w * h / total for v in values]
    rects: list[tuple[float, float, float, float]] = []

    def worst(row, side):
        s = sum(row)
        return max(max(side * side * r / (s * s), s * s / (side * side * r)) for r in row)

    def lay(a, x, y, w, h):
        if not a:
            return
        side = min(w, h)
        row, i = [a[0]], 1
        while i < len(a) and worst(row + [a[i]], side) <= worst(row, side):
            row.append(a[i])
            i += 1
        s = sum(row)
        if w >= h:  # a column at the left, filled from the top
            cw, yy = s / h, y + h
            for r in row:
                rh = r / cw
                yy -= rh
                rects.append((x, yy, cw, rh))
            lay(a[i:], x + cw, y, w - cw, h)
        else:  # a row at the top, filled from the left
            rh, xx = s / w, x
            for r in row:
                rw = r / rh
                rects.append((xx, y + h - rh, rw, rh))
                xx += rw
            lay(a[i:], x, y, w, h - rh)

    lay(areas, x, y, w, h)
    return rects


def _restyle(ax, k: float = 1.0) -> None:
    """Clear an inset axes and give it the style of ``Diagram.inset`` again, type scaled by k (for a redraw at another
    size, python/scripts/make_readme_panels.py)."""
    from btpsd.viz import style_axes
    ax.cla()
    style_axes(ax)
    ax.tick_params(labelsize=6.2 * k, length=2 * k ** 0.5, pad=1.5 * k ** 0.5, width=0.6 * k ** 0.5)
    ax.patch.set_facecolor("#ffffff")
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.7 * k ** 0.5)


def _axes_inches(ax) -> tuple[float, float]:
    pos = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    return pos.width * fw, pos.height * fh


def _fits(lines: list[str], fs: float, w_in: float, h_in: float) -> bool:
    width = max(len(t) for t in lines) * 0.60 * fs / 72 + 0.10
    height = len(lines) * 1.34 * fs / 72 + 0.08
    return width <= w_in and height <= h_in


def draw_treemap(ax, blocks: dict[str, dict], k: float = 1.0) -> None:
    """Tiles of the blocks of one top level, area = LUTs (logic, LUT-RAM, shift registers); the LUT-RAM and shift
    register share of a tile is hatched.  Labels are sized to their tiles for the axes as it is now placed, so the same
    function draws the sheet (k = 1) and the README's large plot (k = type scale)."""
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor("#ffffff")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    w_in, h_in = _axes_inches(ax)
    aspect = w_in / h_in
    items = sorted(((b, block_luts(v)) for b, v in blocks.items() if block_luts(v) > 0), key=lambda t: -t[1])
    rects = squarify([v for _, v in items], 0.0, 0.0, aspect, 1.0)
    sizes = [x * k for x in (8.0, 7.0, 6.0, 5.2, 4.6)]
    for (b, v), (x, y, w, h) in zip(items, rects):
        col, kb = COLOUR[b], blocks[b]
        ax.add_patch(Rectangle((x, y), w, h, fc=tint(col, 0.62), ec="#ffffff", lw=1.8 * k ** 0.5, zorder=2))
        mem = kb["lut_as_memory"] + kb["srl"]
        if mem:
            ax.add_patch(Rectangle((x, y), w, h * mem / v, fc="none", ec=col, lw=0.0, hatch="//////", zorder=2.5))
        res = [f"FF {_n(kb['ff'])}"] + ([f"DSP {_n(kb['dsp'])}"] if kb["dsp"] else []) + ([f"BRAM36 {kb['bram36']:g}"] if kb["bram36"] else [])
        body = [f"LUT {_n(v)}"] + ([f"RAM/SRL {_n(mem)}"] if mem else []) + [" · ".join(res)]
        tw, th = w * h_in, h * h_in  # tile size in inches (data unit = axes height)
        free_h = th * (1 - mem / v) if mem else th
        fs = next((f for f in sizes if _fits([SHORT[b]] + body, f, tw, free_h)), None)
        pad = 0.06 / h_in
        if fs is not None:
            ax.text(x + pad, y + h - pad, SHORT[b], fontsize=fs + 0.6 * k, fontweight="bold", color=INK, ha="left", va="top", zorder=4)
            ax.text(x + pad, y + h - pad - 1.45 * (fs + 0.6 * k) / 72 / h_in, "\n".join(body), fontsize=fs, color=INK, ha="left",
                    va="top", zorder=4, linespacing=1.3)
            continue
        for one in (f"{SHORT[b]} · LUT {_n(v)} · " + " · ".join(res), f"{SHORT[b]} · {_n(v)}", _n(v)):
            fs = next((f for f in sizes if _fits([one], f, th, tw)), None)  # rotated: the tile's height is the line's room
            if fs is not None:
                ax.text(x + w / 2, y + h / 2, one, fontsize=fs, color=INK, ha="center", va="center", rotation=90, zorder=4)
                break
    ax.set_xlim(0, aspect)
    ax.set_ylim(0, 1)


# ---------------------------------------------------------------------------------------------------------------
# fig32: where the logic goes
# ---------------------------------------------------------------------------------------------------------------
def fig32_floorplan():
    S, B = synth(), synth_blocks()
    psd, bsp = "xc7_psd_wl12_s1", "xc7_bsp_wl12"
    W, H = 190, 170
    D = Diagram(W, H, "Where the logic goes: resources of the reference RTL, block by block (WL = 12)",
                subtitle=f"Measured: {SRC_SYNTH}.  A technology mapping by an open-source tool, not a Vivado run,\n"
                         "and not the design behind Table 9 of the paper.  LUTs are LUT1 to LUT6, LUT-RAM and shift registers; Yosys leaves inverters as INV cells,\n"
                         f"which a vendor flow absorbs, so they are counted apart: {_n(S[psd]['inv'])} in the PSD top level, {_n(S[bsp]['inv'])} in the bispectrum top level.")

    def tree(x, y, w, h, tag, title, sub, cfg):
        ax = card(D, x, y, w, h, tag, title, sub, pad=(3.0, 3.0, 3.0, 9.6))
        draw_treemap(ax, B[cfg])
        ax._redraw = lambda a, k, cfg=cfg: (a.cla(), draw_treemap(a, B[cfg], k))
        return ax

    s = S[psd]
    tree(2, 79, 112, 76, "(a)", f"bt_psd_top, serial squarer: {_n(s['lut_total'])} LUTs, {_n(s['ff'])} FFs, {_n(s['dsp'])} DSP48E1, {s['bram36']:g} BRAM36",
         "tile area = LUTs of the block; hatched: the part used as LUT-RAM or shift register; the two FFT cores counted together", psd)
    s = S[bsp]
    tree(116, 79, 72, 76, "(b)", f"bt_bispectrum_top: {_n(s['lut_total'])} LUTs, {_n(s['ff'])} FFs, {_n(s['dsp'])} DSP48E1",
         f"one FFT core; {s['bram36']:g} BRAM36 in the engine and the top level", bsp)

    # (c) who owns each resource type -----------------------------------------------------------------------------
    ax = card(D, 2, 2, 112, 75, "(c)", "Share of each resource type, PSD top level",
              "each bar is 100 % of one resource of bt_psd_top (WL = 12, serial squarer); the label is the count", pad=(30.0, 8.0, 4.0, 10.0))
    kinds = [("LUT (logic)", lambda b: b["lut"]), ("LUT-RAM", lambda b: b["lut_as_memory"]), ("shift registers", lambda b: b["srl"]),
             ("flip-flops", lambda b: b["ff"]), ("CARRY4", lambda b: b["carry4"]), ("MUXF7/8", lambda b: b["muxf"]),
             ("DSP48E1", lambda b: b["dsp"]), ("BRAM36", lambda b: b["bram36"])]
    blocks = [b for b in STACK if b in B[psd]]
    for i, (kname, f) in enumerate(kinds):
        vals = [f(B[psd][b]) for b in blocks]
        tot = sum(vals)
        left = 0.0
        yy = len(kinds) - 1 - i
        for b, v in zip(blocks, vals):
            if v <= 0:
                continue
            frac = v / tot
            ax.barh(yy, frac, left=left, height=0.62, color=COLOUR[b], ec="#ffffff", lw=0.8, zorder=3)
            if frac > 0.075:
                ax.text(left + frac / 2, yy, f"{frac * 100:.0f} %", fontsize=4.6, color=_on(COLOUR[b]), ha="center", va="center", zorder=4)
            left += frac
        ax.text(-0.015, yy, f"{kname}  {tot:g}" if isinstance(tot, float) and not float(tot).is_integer() else f"{kname}  {_n(tot)}",
                fontsize=5.2, color=INK, ha="right", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(kinds) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25 %", "50 %", "75 %", "100 %"])
    ax.grid(axis="y", visible=False)
    handles = [Rectangle((0, 0), 1, 1, fc=COLOUR[b], ec="none") for b in blocks]
    ax.legend(handles, [SHORT[b] for b in blocks], fontsize=4.8, frameon=False, ncols=4, loc="upper center",
              bbox_to_anchor=(0.45, -0.07), handlelength=1.1, handletextpad=0.4, columnspacing=1.0)

    # (d) DSP slices against LUTs ------------------------------------------------------------------------------------
    nd = "xc7_psd_wl12_s1_nodsp"
    s, n = S[psd], S[nd]
    ax = card(D, 116, 2, 72, 75, "(d)", "Multipliers on DSP slices or in LUTs",
              f"LUTs per block of bt_psd_top, Yosys's DSP48E1 mapping and -nodsp; whole top level: {_n(s['lut_total'])} LUTs + {s['dsp']} DSP48E1\n"
              f"against {_n(n['lut_total'])} LUTs and {_n(n['muxf'])} MUXF7/8", pad=(27.0, 9.0, 4.0, 12.6))
    rows = [b for b in blocks if block_luts(B[psd][b]) or block_luts(B[nd][b])]
    for i, b in enumerate(rows):
        yy = len(rows) - 1 - i
        a, c = block_luts(B[psd][b]), block_luts(B[nd][b])
        ax.barh(yy + 0.19, a, height=0.34, color=COLOUR[b], ec="none", zorder=3)
        ax.barh(yy - 0.19, c, height=0.34, color=tint(COLOUR[b], 0.55), ec=COLOUR[b], lw=0.7, hatch="////", zorder=3)
        ax.text(26, yy, SHORT[b], fontsize=5.0, color=INK, ha="right", va="center")
        if c > 1.3 * a:
            ax.text(c * 1.15, yy - 0.19, f"{_n(c)}  (×{c / a:.1f}; {_n(B[nd][b]['muxf'])} MUXF)", fontsize=4.6, color=INK, va="center")
        dsp = B[psd][b]["dsp"]
        if dsp:
            ax.text(a * 1.15, yy + 0.19, f"{_n(a)}  + {dsp} DSP", fontsize=4.6, color=INK, va="center")
    ax.set_xscale("log")
    ax.set_xlim(30, 4e5)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks([])
    labels(ax, "LUTs (logarithmic)")
    h1 = Rectangle((0, 0), 1, 1, fc=MUTED, ec="none")
    h2 = Rectangle((0, 0), 1, 1, fc=tint(MUTED, 0.55), ec=MUTED, hatch="////")
    ax.legend([h1, h2], ["DSP48E1 mapping (default)", "-nodsp: multipliers in LUTs"], fontsize=4.8, frameon=False, loc="lower right",
              handlelength=1.4)
    D.save(FIGS / "fig32_hw_floorplan")


# ---------------------------------------------------------------------------------------------------------------
# fig33: resources against word length
# ---------------------------------------------------------------------------------------------------------------
def _stacked(ax, xs, per_x: list[dict[str, float]], width=0.62, total_fmt=_n, total_fs=5.0, k=1.0):
    """Stacked bars, one per x, blocks in STACK order; the total above each bar."""
    for x, d in zip(xs, per_x):
        bottom = 0.0
        for b in STACK:
            v = d.get(b, 0)
            if v <= 0:
                continue
            ax.bar(x, v, bottom=bottom, width=width, color=COLOUR[b], ec="#ffffff", lw=0.7 * k ** 0.5, zorder=3)
            bottom += v
        ax.text(x, bottom, total_fmt(bottom), fontsize=total_fs * k, color=INK, ha="center", va="bottom", zorder=4)


def _block_legend(ax, blocks, loc="upper left", ncols=1, fs=4.8, **kw):
    handles = [Rectangle((0, 0), 1, 1, fc=COLOUR[b], ec="none") for b in blocks]
    return ax.legend(handles, [SHORT[b] for b in blocks], fontsize=fs, frameon=False, loc=loc, ncols=ncols, handlelength=1.1,
                     handletextpad=0.4, columnspacing=0.9, labelspacing=0.3, **kw)


def fig33_wordlength():
    S, B = synth(), synth_blocks()
    W, H = 190, 150
    D = Diagram(W, H, "Resources against word length, and what the FFT core's bank crossbar costs",
                subtitle=f"Measured: {SRC_SYNTH}, every top level at WL = 10, 12, 14 and 16 and the FFT core alone at\n"
                         "every WL from 8 to 16.  Bars are stacked by block (same colours on every sheet); LUTs as on sheet 32, INV cells not counted.")
    wls = [10, 12, 14, 16]
    xs = np.arange(len(wls))
    psd_blocks = [b for b in STACK if b in B["xc7_psd_wl12_s1"]]

    def per(cfgs, f):
        return [{b: f(B[c][b]) for b in B[c]} for c in cfgs]

    s1 = [f"xc7_psd_wl{w}_s1" for w in wls]
    s0 = [f"xc7_psd_wl{w}_s0" for w in wls]
    panels = [("(a)", "LUTs, PSD top level", block_luts, "LUTs"), ("(b)", "Flip-flops, PSD top level", lambda b: b["ff"], "flip-flops"),
              ("(c)", "DSP48E1 slices, PSD top level", lambda b: b["dsp"], "DSP48E1")]
    for i, (tag, title, f, yl) in enumerate(panels):
        x0 = 2 + i * 62.0
        ax = card(D, x0, 79, 60, 56, tag, title, "serial squarer; ×: the same with the multiplier squarer (total)",
                  pad=(10.0, 8.0, 3.0, 10.4))
        _stacked(ax, xs, per(s1, f), total_fs=4.8)
        tot0 = [sum(f(B[c][b]) for b in B[c]) for c in s0]
        ax.plot(xs + 0.40, tot0, ls="none", marker="x", ms=3.4, mew=0.9, color=INK, zorder=5)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"WL {w}" for w in wls])
        ax.set_xlim(-0.6, len(wls) - 0.35)
        top = max(sum(f(B[c][b]) for b in B[c]) for c in s1 + s0)
        ax.set_ylim(0, top * (1.32 if i == 2 else 1.16))
        labels(ax, None, yl)
        if i == 0:
            _block_legend(ax, psd_blocks, loc="upper left", fs=4.4)
    # notes on (a) and (c)
    c = D.fig.axes[-1]
    dsp12, dsp16 = S["xc7_psd_wl12_s1"]["dsp"], S["xc7_psd_wl16_s1"]["dsp"]
    c.text(0.03, 0.97, f"{dsp12} up to WL = 14, {dsp16} at WL = 16: the gain product\nof each rotator, (WL + 10) × 16 bits, outgrows the\n"
                       "25 × 18 multiplier of one DSP48E1 and takes two",
           transform=c.transAxes, fontsize=4.6, color=INK, ha="left", va="top")

    # (d) the FFT core alone, WL 8 to 16 ---------------------------------------------------------------------------
    fw = list(range(8, 17))
    cfgs = [f"xc7_fft_wl{w}" for w in fw]
    var = {int(r["wl"]): r for r in xbar_variant() if str(r["measurement"]).startswith("synth_xilinx")}
    xb = {w: block_luts(B[f"xc7_fft_wl{w}"]["FFT memory, crossbar and control"]) for w in fw}
    sub = ("the bank crossbar selects words with indexed part-selects, x[k·W +: W] (W = WL or 2·WL), and Yosys builds a shifter for each, cheapest at a\n"
           f"power-of-two width: the block swings from {_n(xb[8])} LUTs (WL 8) to {_n(xb[14])} (WL 14) and back to {_n(xb[16])} (WL 16)")
    if var:
        sub += (f".  Triangles: the same crossbar written as multiplexers\n(run_hw_xbar_variant.py; same results and clock cycles in three testbenches), "
                f"{_n(var[12]['lut_crossbar_block'])} LUTs at WL 12 instead of {_n(xb[12])}, {_n(var[14]['lut_crossbar_block'])} at WL 14 instead of {_n(xb[14])}")
    ax = card(D, 2, 2, 124, 74, "(d)", "The FFT core alone (fft512_mem), WL = 8 to 16: LUTs per block", sub, pad=(10.0, 11.0, 3.0, 15.6))
    xs9 = np.arange(len(fw))
    ymax = max(S[c]["lut_total"] for c in cfgs) * 1.3
    tops = {w: max(S[f"xc7_fft_wl{w}"]["lut_total"], var[w]["lut_total"] if w in var else 0) for w in fw}
    _stacked(ax, xs9, [{b: block_luts(B[c][b]) for b in B[c]} for c in cfgs], width=0.66, total_fs=4.8)
    for t_ in ax.texts[-len(cfgs):]:  # totals above the experiment's marker where that is higher
        w = fw[int(round(t_.get_position()[0]))]
        t_.set_position((t_.get_position()[0], tops[w] + 0.012 * ymax))
    for x, c, w in zip(xs9, cfgs, fw):
        v = block_luts(B[c]["FFT memory, crossbar and control"])
        room = [(0.0, v)]
        if w in var:  # the bar's value where neither of the experiment's lines crosses the segment
            a, b = var[w]["lut_crossbar_block"], var[w]["lut_total"]
            room = [(a + 0.06 * ymax, min(v, b - 0.04 * ymax)), (b + 0.04 * ymax, v)]
        lo, hi = max(room, key=lambda r: r[1] - r[0])
        if hi - lo > 0.1 * ymax:
            ax.text(x, (lo + hi) / 2, _n(v), fontsize=4.4, color="#ffffff", ha="center", va="center", rotation=90, zorder=5)
    fb = ["FFT memory, crossbar and control", "rotators", "butterfly", "rotator ROMs"]
    handles = [Rectangle((0, 0), 1, 1, fc=COLOUR[b], ec="none") for b in fb]
    names = [SHORT[b] for b in fb]
    if var:  # the experiment: the same core with the crossbar written as multiplexers
        xv = [x for x, w in zip(xs9, fw) if w in var]
        h1, = ax.plot(xv, [var[w]["lut_crossbar_block"] for w in fw if w in var], color=INK, lw=0.9, ls=(0, (3, 1.6)), marker="^", ms=3.8,
                      mfc=INK, mec="#ffffff", mew=0.5, zorder=6)
        h2, = ax.plot(xv, [var[w]["lut_total"] for w in fw if w in var], color=INK2, lw=0.9, ls=(0, (1, 1.2)), marker="^", ms=3.8,
                      mfc=MUTED, mec="#ffffff", mew=0.5, zorder=6)
        handles += [h1, h2]
        names += ["crossbar block as multiplexers (experiment)", "whole core with that crossbar (experiment)"]
    ax.legend(handles, names, fontsize=4.6, frameon=False, loc="upper left", ncols=2, handlelength=2.2, handletextpad=0.5,
              columnspacing=1.2, labelspacing=0.35)
    ax.set_xticks(xs9)
    ax.set_xticklabels([f"WL {w}\nDW {2 * w}" for w in fw])
    for t, w in zip(ax.get_xticklabels(), fw):
        if w in (8, 16):
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.set_xlim(-0.6, len(fw) - 0.4)
    ax.set_ylim(0, ymax)
    labels(ax, None, "LUTs")

    # (e) bispectrum top level --------------------------------------------------------------------------------------
    ax = card(D, 128, 2, 60, 74, "(e)", "LUTs, bispectrum top level", "one FFT core and the bispectrum engine", pad=(10.0, 8.0, 3.0, 10.4))
    bc = [f"xc7_bsp_wl{w}" for w in wls]
    _stacked(ax, xs, [{b: block_luts(B[c][b]) for b in B[c]} for c in bc], total_fs=4.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"WL {w}" for w in wls])
    ax.set_xlim(-0.6, len(wls) - 0.4)
    ax.set_ylim(0, max(S[c]["lut_total"] for c in bc) * 1.16)
    labels(ax, None, "LUTs")
    _block_legend(ax, [b for b in STACK if b in B["xc7_bsp_wl12"]], loc="upper left", fs=4.4)
    D.save(FIGS / "fig33_hw_wordlength")


# ---------------------------------------------------------------------------------------------------------------
# fig34: routed timing on a Lattice ECP5
# ---------------------------------------------------------------------------------------------------------------
PNR_BLOCK = {"fft512_mem": ("FFT core", BLUE), "psd_engine": ("PSD engine", MAGENTA), "bispectrum_engine": ("bispectrum engine", VIOLET)}


def xbar_variant() -> list[dict]:
    path = RESULTS / "hw_xbar_variant.csv"
    return [{k: _num(v) for k, v in r.items()} for r in _read("hw_xbar_variant.csv")] if path.exists() else []


def _cell_role(cell: str) -> str:
    """Short name of a cell on a critical path, for the ladder's labels."""
    from run_hw_pnr import readable
    name = readable(cell)
    if "MULT18X18D" in cell:
        return f"{name}  (MULT18X18D)"
    if "RAMW" in cell or "DPRAM" in cell:
        return f"{name}  (LUT-RAM write)"
    if "TRELLIS_FF" in cell:
        return f"{name}  (flip-flop)"
    if "CCU2C" in cell:
        return f"{name}  (carry chain)"
    return name


def draw_ladder(ax, tag: str, k: float = 1.0):
    """The critical path of one routed run as a ladder: each step a bar from its start to its end time (ns)."""
    crit = pnr_report(tag)["critical_paths"][0]
    t = 0.0
    steps = [st for st in crit["steps"] if st["delay"] > 0 or st["type"] == "setup"]
    n = len(steps)
    last = None
    for i, st in enumerate(steps):
        y = n - 1 - i
        col = {"routing": MUTED, "clk-to-q": AQUA, "setup": AQUA}.get(st["type"], BLUE)
        if "MULT18X18D" in st["to_cell"] and st["type"] == "logic":
            col = ORANGE
        ax.barh(y, max(st["delay"], 0.02), left=t, height=0.62, color=col if st["type"] != "routing" else tint(MUTED, 0.45),
                ec=col, lw=0.5 * k ** 0.5, zorder=3)
        role = _cell_role(st["to_cell"])
        if st["type"] != "routing" and role != last:
            ax.text(t + st["delay"] + 0.25, y, role, fontsize=4.3 * k, color=INK, va="center", ha="left", zorder=4)
            last = role
        t += st["delay"]
    ax.axvline(t, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([])
    ax.set_xlim(0, t * 1.55)
    labels(ax, "time along the path (ns)", fs=5.8 * k)
    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="none") for c in (AQUA, BLUE, ORANGE, tint(MUTED, 0.45))]
    ax.legend(handles, ["clock to Q, setup", "logic (LUT4, mux)", "logic in a MULT18X18D", "routing"], fontsize=4.6 * k, frameon=False,
              loc="upper right", handlelength=1.1, handletextpad=0.4)
    return t


def fig34_timing():
    P = pnr()
    V = xbar_variant()
    W, H = 190, 230
    D = Diagram(W, H, "Routed timing on a Lattice ECP5: clock frequency, critical paths, utilisation, throughput",
                subtitle="Measured: Yosys 0.33 synth_ecp5 and nextpnr-ecp5 0.6, out of context on an LFE5U-85F (CABGA756), one block at a time (the PSD top level needs more\n"
                         "18 × 18 multipliers than the device has, (d)).  Another FPGA family and flow than the paper's Artix-7 and Vivado: these frequencies describe this RTL on an\n"
                         "ECP5 and are not comparable with the 232 MHz of Table 9.  Triangles: the same FFT core with its crossbar written as multiplexers (an experiment, sheet 33).")
    order = [t for t in ["ecp5_fft_wl10_s6_seed1", "ecp5_fft_wl12_s6_seed1", "ecp5_fft_wl14_s6_seed1", "ecp5_fft_wl16_s6_seed1",
                         "ecp5_fft_wl12_s8_seed1", "ecp5_psdeng_wl12_sqs_s6_seed1", "ecp5_psdeng_wl16_sqs_s6_seed1",
                         "ecp5_psdeng_wl12_sqm_s6_seed1", "ecp5_bspeng_wl12_s6_seed1", "ecp5_bspeng_wl16_s6_seed1"] if t in P]

    def row_name(r):
        name = PNR_BLOCK[r["block"]][0]
        extra = f", {r['squarer']} squarer" if r["squarer"] not in ("-", "") else ""
        sp = f", speed grade {r['speed']}" if r["speed"] != 6 else ""
        return f"{name}, WL {r['wl']}{extra}{sp}"

    # (a) Fmax ------------------------------------------------------------------------------------------------------
    ax = card(D, 2, 150, 92, 64, "(a)", "Maximum clock frequency of each routed block",
              "seed 1, speed grade 6 unless named; small dots: seeds 2 and 3 of the same run", pad=(38.0, 8.0, 4.0, 10.4))
    for i, t in enumerate(order):
        r = P[t]
        y = len(order) - 1 - i
        col = PNR_BLOCK[r["block"]][1]
        v = next((x for x in V if x.get("fmax_mhz") not in ("", None) and r["block"] == "fft512_mem" and x["wl"] == r["wl"]
                  and r["speed"] == 6 and str(x["measurement"]).startswith("nextpnr")), None)
        yr = y + (0.16 if v else 0.0)  # with an experiment, the reference on the upper half of the row and the experiment below
        ax.plot([0, r["fmax_mhz"]], [yr, yr], color=tint(col, 0.5), lw=1.2, zorder=2)
        ax.plot([r["fmax_mhz"]], [yr], marker="o", ms=4.6, color=col, ls="none", zorder=4)
        seeds = [P[s]["fmax_mhz"] for s in P if s.startswith(t.rsplit("_seed", 1)[0] + "_seed") and s != t]
        if seeds:
            ax.plot(seeds, [yr] * len(seeds), marker="o", ms=2.4, color=col, ls="none", zorder=5, mec="#ffffff", mew=0.4)
        ax.text(max([r["fmax_mhz"]] + seeds) + 2.0, yr + 0.02, f"{r['fmax_mhz']:.1f} MHz", fontsize=4.6, color=INK, va="center", ha="left")
        if v:
            ax.plot([0, v["fmax_mhz"]], [y - 0.2, y - 0.2], color=INK2, lw=0.6, ls=(0, (1, 1.2)), zorder=2)
            ax.plot([v["fmax_mhz"]], [y - 0.2], marker="^", ms=4.8, color=INK, ls="none", zorder=4, mec="#ffffff", mew=0.5)
            ax.text(v["fmax_mhz"] + 2.0, y - 0.2, f"{v['fmax_mhz']:.1f} MHz, crossbar as multiplexers", fontsize=4.3, color=INK,
                    va="center", ha="left")
        ax.text(-0.01, y, row_name(r), transform=ax.get_yaxis_transform(), fontsize=4.8, color=INK, ha="right", va="center")
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_yticks([])
    top = max([P[t]["fmax_mhz"] for t in order] + [x["fmax_mhz"] for x in V if x.get("fmax_mhz") not in ("", None)])
    ax.set_xlim(0, top * 1.6)
    labels(ax, "maximum clock frequency (MHz)")

    # (b) the critical path of the FFT core --------------------------------------------------------------------------
    ref = "ecp5_fft_wl12_s6_seed1"
    ax = card(D, 96, 150, 92, 64, "(b)", f"Critical path of the FFT core, WL = 12 ({P[ref]['crit_ns']:.1f} ns, {P[ref]['fmax_mhz']:.1f} MHz)",
              "from the delayed write index (u_meta2) through the bank's slot index m_w, the index product m_w·WL in an\n"
              "18 × 18 multiplier and the write-back multiplexer to the LUT-RAM of bank 2; most of the time is routing", pad=(4.0, 8.0, 4.0, 12.0))
    draw_ladder(ax, ref)
    ax._redraw = lambda a, k, ref=ref: (_restyle(a, k), draw_ladder(a, ref, k))

    # (c) logic against routing ----------------------------------------------------------------------------------------
    ax = card(D, 2, 56, 92, 90, "(c)", "Anatomy of each critical path: logic and routing",
              "the path's start and end cells are written under each bar", pad=(38.0, 8.0, 4.0, 10.4))
    for i, t in enumerate(order):
        r = P[t]
        y = len(order) - 1 - i
        col = PNR_BLOCK[r["block"]][1]
        ax.barh(y + 0.12, r["crit_logic_ns"], height=0.42, color=col, ec="none", zorder=3)
        ax.barh(y + 0.12, r["crit_routing_ns"], left=r["crit_logic_ns"], height=0.42, color=tint(MUTED, 0.45), ec=MUTED, lw=0.4, zorder=3)
        ax.text(r["crit_ns"] + 0.3, y + 0.12, f"{r['crit_ns']:.1f} ns ({100 * r['crit_routing_ns'] / r['crit_ns']:.0f} % routing)", fontsize=4.4,
                color=INK, va="center", ha="left")
        ax.text(0.0, y - 0.3, f"{r['crit_from']} → {r['crit_to']}", fontsize=3.9, color=INK2, va="center", ha="left", family="DejaVu Sans Mono")
        ax.text(-0.01, y, row_name(r), transform=ax.get_yaxis_transform(), fontsize=4.8, color=INK, ha="right", va="center")
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_yticks([])
    ax.set_xlim(0, max(P[t]["crit_ns"] for t in order) * 1.45)
    labels(ax, "delay (ns)")
    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="none") for c in (BLUE, MAGENTA, VIOLET)] + [Rectangle((0, 0), 1, 1, fc=tint(MUTED, 0.45), ec=MUTED)]
    ax.legend(handles, ["logic, FFT core", "logic, PSD engine", "logic, bispectrum engine", "routing"], fontsize=4.4, frameon=False,
              loc="lower right", handlelength=1.1, handletextpad=0.4)

    # (d) utilisation of the device ---------------------------------------------------------------------------------------
    ax = card(D, 96, 56, 92, 90, "(d)", "Share of the LFE5U-85F, WL = 12; the PSD top level would need the sum",
              "bars stacked: two FFT cores and the PSD engine (bt_psd_top); hollow outline: the bispectrum top level (one core and its engine)",
              pad=(26.0, 13.0, 4.0, 10.4))
    res = [("TRELLIS_COMB", "LUT4 sites"), ("TRELLIS_FF", "flip-flops"), ("MULT18X18D", "18 × 18 multipliers"), ("DP16KD", "block RAM (EBR)"),
           ("TRELLIS_RAMW", "LUT-RAM write ports")]
    f12, p12, b12 = (pnr_report(t)["utilization"] if t in P else None for t in
                     ("ecp5_fft_wl12_s6_seed1", "ecp5_psdeng_wl12_sqs_s6_seed1", "ecp5_bspeng_wl12_s6_seed1"))
    for i, (key, name) in enumerate(res):
        y = len(res) - 1 - i
        avail = f12[key][1]
        left = 0.0
        parts = [("FFT core 0", f12[key][0], BLUE, 0.0), ("FFT core 1", f12[key][0], BLUE, 0.4)]
        if p12:
            parts.append(("PSD engine", p12[key][0], MAGENTA, 0.0))
        for _, used, col, a in parts:
            frac = used / avail
            ax.barh(y + 0.15, frac, left=left, height=0.38, color=tint(col, a) if a else col, ec="#ffffff", lw=0.5, zorder=3)
            left += frac
        ax.text(left + 0.02, y + 0.15, f"{_n(sum(u for _, u, _, _ in parts))} of {_n(avail)} ({100 * left:.0f} %)", fontsize=4.4, color=INK,
                va="center", ha="left")
        if b12:
            bfrac = (f12[key][0] + b12[key][0]) / avail
            ax.barh(y - 0.27, bfrac, height=0.3, fc="#ffffff", ec=VIOLET, lw=0.8, zorder=3)
            ax.text(bfrac + 0.02, y - 0.27, f"{100 * bfrac:.0f} %", fontsize=4.2, color=INK, va="center", ha="left")
        ax.text(-0.01, y, name, transform=ax.get_yaxis_transform(), fontsize=4.8, color=INK, ha="right", va="center")
    ax.axvline(1.0, color=RED, lw=0.9, ls=(0, (3, 2)), zorder=4)
    ax.text(1.0, len(res) - 0.35, " all of the device", fontsize=4.4, color=INK, ha="left", va="bottom")
    ax.set_xlim(0, 1.75)
    ax.set_ylim(-0.7, len(res) - 0.1)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    handles = [Rectangle((0, 0), 1, 1, fc=BLUE, ec="none"), Rectangle((0, 0), 1, 1, fc=tint(BLUE, 0.4), ec="none"),
               Rectangle((0, 0), 1, 1, fc=MAGENTA, ec="none"), Rectangle((0, 0), 1, 1, fc="#ffffff", ec=VIOLET)]
    ax.legend(handles, ["FFT core 0", "FFT core 1", "PSD engine", "bispectrum top level (core + engine)"], fontsize=4.4, frameon=False,
              ncols=1, loc="lower right", handlelength=1.1, handletextpad=0.4)

    # (e), (f): what the routed clock buys ------------------------------------------------------------------------------
    T = throughput()
    ax = card(D, 2, 2, 92, 50, "(e)", "Input samples per second at the routed clock (derived)",
              "measured cycles per input sample (sheet 35) at the Fmax of the configuration's slowest routed block;\n"
              "an upper bound, as the top level's own logic was not routed.  Triangles: with the multiplexer crossbar", pad=(36.0, 8.0, 4.0, 12.0))
    for i, t in enumerate(T):
        y = len(T) - 1 - i
        col = MAGENTA if t["config"].startswith("psd") else VIOLET
        ax.barh(y, t["samples_per_s"] / 1e3, height=0.56, color=col, ec="none", zorder=3)
        right = t["samples_per_s"]
        if t["samples_per_s_mux"] and abs(t["samples_per_s_mux"] - t["samples_per_s"]) > 1:
            ax.plot([t["samples_per_s_mux"] / 1e3], [y], marker="^", ms=4.4, color=INK, mec="#ffffff", mew=0.5, ls="none", zorder=4)
            right = max(right, t["samples_per_s_mux"])
        txt = f"{_n(t['samples_per_s'] / 1e3)} k/s at {t['clock']:.1f} MHz ({t['limit']}); {t['per_sample']:.1f} cycles per sample"
        ax.text(right / 1e3 * 1.03 + 30, y + 0.02, txt, fontsize=4.3, color=INK, va="center", ha="left")
        ax.text(-0.01, y, t["name"], transform=ax.get_yaxis_transform(), fontsize=4.8, color=INK, ha="right", va="center")
    ax.set_ylim(-0.6, len(T) - 0.4)
    ax.set_yticks([])
    ax.set_xlim(0, max([t["samples_per_s"] for t in T] + [t["samples_per_s_mux"] or 0 for t in T]) / 1e3 * 2.2)
    labels(ax, "input samples per second (thousands)")

    ax = card(D, 96, 2, 92, 50, "(f)", "Channels one instance keeps up with, against the sampling rate (derived)",
              "channels = input samples per second of (e) / sampling rate of one channel; logarithmic axes", pad=(11.0, 8.0, 4.0, 10.4))
    fs = np.logspace(2, 5, 60)
    for t in T:
        col = MAGENTA if t["config"].startswith("psd") else VIOLET
        ls = "-" if "serial" in t["name"] or t["config"].startswith("bsp_wl12") else ((0, (3, 1.6)) if "multiplier" in t["name"] else (0, (1, 1.2)))
        if t["config"].startswith("bsp_wl16") or t["config"].startswith("psd_wl16"):
            ls = (0, (1, 1.2))
        ax.plot(fs, t["samples_per_s"] / fs, color=col, lw=1.1, ls=ls, label=t["name"], zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e2, 1e5)
    ax.set_ylim(1, max(t["samples_per_s"] for t in T) / 1e2 * 1.5)
    labels(ax, "sampling rate of one channel (samples per second)", "channels")
    legend(ax, loc="upper right", fs=4.6)
    D.save(FIGS / "fig34_hw_timing")


# ---------------------------------------------------------------------------------------------------------------
# fig35: where the clock cycles go
# ---------------------------------------------------------------------------------------------------------------
LANE_STYLE = {
    "T_INIT": (MUTED, 0.75), "T_CLR": (MUTED, 0.55), "T_LOAD": (BLUE, 0.6), "T_FFT": (BLUE, 0.0), "T_SEG": (MAGENTA, 0.45),
    "B_INIT": (MUTED, 0.75), "B_CLR": (MUTED, 0.55), "B_EXT": (BLUE, 0.6), "B_COPY": (BLUE, 0.78), "B_FFT": (BLUE, 0.0),
    "B_ENG": (VIOLET, 0.5), "ST_RUN": (BLUE, 0.0), "ST_DRAIN": (BLUE, 0.5), "S_CLR": (MUTED, 0.55), "S_END": (MUTED, 0.3),
    "M_*": (MAGENTA, 0.0), "W_*": (MAGENTA, 0.5), "R_*, T_*": (VIOLET, 0.45),
}
LANE_TEXT = {"T_LOAD": "load", "T_FFT": "FFT", "T_SEG": "segment", "T_CLR": "clear", "B_EXT": "accept", "B_COPY": "copy",
             "B_FFT": "FFT", "B_ENG": "engine", "B_CLR": "clear", "ST_RUN": "run", "ST_DRAIN": "drain", "S_CLR": "clear",
             "M_*": "merge M_*", "W_*": "window, square, accumulate W_*", "R_*, T_*": "triple products R_*, T_*"}


LANE_SHORT = {"M_*": "merge", "W_*": "window", "R_*, T_*": "products", "T_SEG": "seg.", "B_ENG": "engine", "T_LOAD": "ld", "B_EXT": "in"}
#: the bispectrum engine's stages: its own colour, and W_* is a window only
LANE_BSP = {"W_*": (VIOLET, 0.6)}, {"W_*": "window W_*"}


def draw_lanes(ax, tl: dict, lanes: list[tuple[str, str, float]], x0: float, x1: float, k: float = 1.0, end: int | None = None,
               extra=({}, {}), h: float = 0.66, labels_left: bool = True):
    """State lanes of one run between cycles x0 and x1 at the y positions given: one bar per interval, coloured by the
    block that works (FFT blue, PSD engine magenta, bispectrum engine violet), idle left empty."""
    style, text = {**LANE_STYLE, **extra[0]}, {**LANE_TEXT, **extra[1]}
    w_in = _axes_inches(ax)[0]
    for unit, lab, y in lanes:
        ax.axhline(y, color=GRID, lw=0.6, zorder=1)
        for state, c, m in tl[unit]:
            if end is not None and c >= end:
                continue
            if c + m < x0 or c > x1 or state not in style:
                continue
            col, a = style[state]
            ax.add_patch(Rectangle((c, y - h / 2), m, h, fc=tint(col, a) if a else col, ec=col, lw=0.5 * k ** 0.5, zorder=3))
            vis = (min(c + m, x1) - max(c, x0)) / (x1 - x0)
            for txt in (text.get(state, state), LANE_SHORT.get(state, state)):
                if vis * w_in > (len(txt) * 0.6 * 4.4 * k / 72 + 0.06):
                    xm = (max(c, x0) + min(c + m, x1)) / 2
                    ax.text(xm, y, txt, fontsize=4.4 * k, color=_on(col) if not a else INK, ha="center", va="center", zorder=4,
                            clip_on=True)
                    break
        if labels_left:
            ax.text(-0.008, y, lab, transform=ax.get_yaxis_transform(), fontsize=5.0 * k, color=INK, ha="right", va="center")


def draw_timeline(ax, tl: dict, lanes: list[tuple[str, str]], x0: float, x1: float, k: float = 1.0, end: int | None = None,
                  extra=({}, {})):
    n = len(lanes)
    draw_lanes(ax, tl, [(u, lab, n - 1 - i) for i, (u, lab) in enumerate(lanes)], x0, x1, k, end, extra)
    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda v, _: _n(v))


def fig35_cycles():
    C = cycles()
    psd, bsp = C["psd_wl12_hann_r1_s1"], C["bsp_wl12_hann_r1"]
    tp, tb = timeline("psd"), timeline("bsp")
    W, H = 190, 196
    D = Diagram(W, H, "Where the clock cycles go: state timelines, the engines' schedule, cycles per input sample",
                subtitle="Measured: Icarus Verilog 12.0 runs of the testbench records (bit-exact to the model), state registers sampled every cycle (results/hw_state_timeline.csv,\n"
                         "results/hw_cycles.csv).  The engines change state several times per bin; their lanes show runs of one stage.  Cycles per input sample (f) are derived\n"
                         "from the measured state counts for a full pipeline; the paper's R = 0.88 samples per cycle (Table 9) is drawn as a hollow mark and belongs to its own design.")
    lanes_p = [("top", "top level (st)"), ("core0", "FFT core 0"), ("core1", "FFT core 1"), ("engine", "PSD engine")]
    lanes_b = [("top", "top level (st)"), ("core", "FFT core"), ("engine", "bispectrum engine")]
    end_p = psd["total"]
    end_b = bsp["total"]

    def lanes(x, y, w, h, tag, title, sub, tl, ln, x0, x1, end, extra=({}, {})):
        ax = card(D, x, y, w, h, tag, title, sub, pad=(17.0, 8.0, 3.0, 10.2))
        draw_timeline(ax, tl, ln, x0, x1, end=end, extra=extra)
        ax._redraw = lambda a, k, tl=tl, ln=ln, x0=x0, x1=x1, end=end, extra=extra: (
            _restyle(a, k), draw_timeline(a, tl, ln, x0, x1, k, end, extra), labels(a, "clock cycle", fs=5.8 * k))
        labels(ax, "clock cycle")
        return ax

    seg = [m for s_, c, m in tp["top"] if s_ == "T_SEG"]
    lanes(2, 150, 124, 34, "(a)", f"PSD top level, WL = 12, serial squarer: {_n(end_p)} cycles for {_n(psd['samples'])} samples",
          f"4 chunks, 3 segments; T_SEG = {' + '.join(_n(v) for v in seg)} cycles ({100 * sum(seg) / end_p:.0f} % of the run)", tp, lanes_p, 0, end_p, end_p)
    lanes(128, 150, 60, 34, "(b)", "the first 3 000 cycles of (a)", "clear, two loads and FFTs, the first merge", tp, lanes_p, 0, 3000, end_p)
    eng = [m for s_, c, m in tb["top"] if s_ == "B_ENG"]
    lanes(2, 114, 124, 34, "(c)", f"Bispectrum top level, WL = 12: {_n(end_b)} cycles for {_n(bsp['samples'])} samples",
          f"5 frames of 512 samples, hop 256; B_ENG = {_n(eng[0])} cycles per frame ({100 * sum(eng) / end_b:.0f} % of the run)", tb, lanes_b, 0, end_b, end_b,
          LANE_BSP)
    lanes(128, 114, 60, 34, "(d)", "the first 7 000 cycles of (c)", "clear, first frame: accept, FFT, window, triple products", tb, lanes_b, 0, 7000, end_b, LANE_BSP)

    # (e) the PSD engine's schedule per bin ------------------------------------------------------------------------
    order = ["psd_wl10_hann_r1_s1", "psd_wl12_hann_r1_s1", "psd_wl14_hann_r1_s1", "psd_wl16_hann_r1_s1", "psd_wl12_hann_r1_s0",
             "psd_wl16_hann_r1_s0"]
    groups = [("merge M_A, M_B, M_C, M_F", ["M_A", "M_B", "M_C", "M_F"], MAGENTA, 0.0, "merge"),
              ("window W_A, W_B, W_C, W_F, W_G", ["W_A", "W_B", "W_C", "W_F", "W_G"], MAGENTA, 0.5, "window"),
              ("squarer W_S", ["W_S"], GREEN, 0.0, "W_S"), ("accumulate W_ACC", ["W_ACC"], MAGENTA, 0.25, "")]
    ax = card(D, 2, 2, 92, 108, "(e)", "PSD engine: clock cycles per bin and segment, by stage",
              "state cycles / (3 segments × 1 024 bins).  Merge (3 + 3 + 3 + 0.5) and window (5 + 5 + 5 + 1 + 1) take a fixed number of\n"
              "cycles per bin; the serial squarer W_S waits for its sum of odds, which grows with the size of the words", pad=(30.0, 16.0, 4.0, 13.6))
    for i, tag in enumerate(order):
        c = C[tag]
        y = len(order) - 1 - i
        left = 0.0
        for _, sts, col, a, short in groups:
            v = sum(c["engine"][st] for st in sts) / (c["segments"] * 1024)
            ax.barh(y, v, left=left, height=0.62, color=tint(col, a) if a else col, ec="#ffffff", lw=0.6, zorder=3)
            if short and v >= 6.0:
                ax.text(left + v / 2, y, f"{short}\n{v:.1f}", fontsize=4.4, color=_on(col) if not a else INK, ha="center", va="center",
                        zorder=4, linespacing=1.1)
            left += v
        ax.text(left + 1.2, y, f"{left:.1f}", fontsize=4.8, color=INK, va="center", ha="left")
        sq = "serial" if c["squarer"] == "serial" else "multiplier"
        ax.text(-0.01, y, f"WL {c['wl']}, {sq} squarer", transform=ax.get_yaxis_transform(), fontsize=5.0, color=INK, ha="right", va="center")
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_yticks([])
    ax.set_xlim(0, max(sum(C[t]["engine"][st] for g in groups for st in g[1]) / (C[t]["segments"] * 1024) for t in order) * 1.1)
    labels(ax, "clock cycles per bin and segment")
    handles = [Rectangle((0, 0), 1, 1, fc=tint(g[2], g[3]) if g[3] else g[2], ec="none") for g in groups]
    ax.legend(handles, [g[0] for g in groups], fontsize=4.6, frameon=False, ncols=1, loc="lower right", handlelength=1.0,
              handletextpad=0.35)

    # (f) cycles per input sample ------------------------------------------------------------------------------------
    allc = order + ["bsp_wl10_hann_r1", "bsp_wl12_hann_r1", "bsp_wl14_hann_r1", "bsp_wl16_hann_r1"]
    ax = card(D, 96, 2, 92, 108, "(f)", "Clock cycles per input sample, pipeline full (derived from the measured states)",
              "PSD: load + FFT + one segment per chunk of 512 new samples; bispectrum: accept + copy + FFT + one engine frame per\n"
              "hop of 256 new samples; the serial squarer's share depends on the data",
              pad=(30.0, 16.0, 4.0, 13.6))
    pcol = {"input": (BLUE, 0.6), "FFT": (BLUE, 0.0), "engine": (MAGENTA, 0.0), "squarer": (GREEN, 0.0)}
    for i, tag in enumerate(allc):
        c = C[tag]
        st_ = steady(c)
        y = len(allc) - 1 - i
        left = 0.0
        for part, v in st_["parts"].items():
            if v <= 0:
                continue
            col, a = pcol[part]
            if part == "engine" and c["kind"] == "bsp":
                col = VIOLET
            w = v / st_["hop"]
            ax.barh(y, w, left=left, height=0.62, color=tint(col, a) if a else col, ec="#ffffff", lw=0.6, zorder=3)
            left += w
        ax.text(st_["per_sample"] + 3.0, y, f"{st_['per_sample']:.1f}", fontsize=4.8, color=INK, va="center", ha="left")
        name = f"PSD WL {c['wl']}, {'serial' if c['squarer'] == 'serial' else 'multiplier'} squarer" if c["kind"] == "psd" else f"bispectrum WL {c['wl']}"
        ax.text(-0.01, y, name, transform=ax.get_yaxis_transform(), fontsize=5.0, color=INK, ha="right", va="center")
    ax.plot([1 / 0.88], [len(allc) - 0.2], **PAPER, zorder=5, clip_on=False)
    ax.text(1 / 0.88 + 4.0, len(allc) - 0.2, "paper, Table 9: R = 0.88 samples per cycle (1.14 cycles per sample), its own overlapped design",
            fontsize=4.6, color=INK, va="center", ha="left")
    ax.set_xlim(0, max(steady(C[t])["per_sample"] for t in allc) * 1.12)
    ax.set_ylim(-0.6, len(allc) + 0.3)
    ax.set_yticks([])
    labels(ax, "clock cycles per input sample")
    handles = [Rectangle((0, 0), 1, 1, fc=tint(pcol[p_][0], pcol[p_][1]) if pcol[p_][1] else pcol[p_][0], ec="none") for p_ in pcol]
    handles.insert(3, Rectangle((0, 0), 1, 1, fc=VIOLET, ec="none"))
    ax.legend(handles, ["input (load, accept, copy)", "FFT", "PSD engine without W_S", "bispectrum engine", "squarer W_S"], fontsize=4.6,
              frameon=False, ncols=1, loc="lower right", handlelength=1.0, handletextpad=0.35)
    D.save(FIGS / "fig35_hw_cycles")


# ---------------------------------------------------------------------------------------------------------------
# fig36: switching activity
# ---------------------------------------------------------------------------------------------------------------
def activity_raster(tb: str) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    """Toggles per clock cycle of each block in each window of the run: (blocks, window start cycles, matrix, cycles)."""
    total = {r["tb"]: int(r["cycles"]) for r in _read("hw_activity_blocks.csv")}[tb]
    rows = [r for r in _read("hw_activity_windows.csv") if r["tb"] == tb]
    wc = int(rows[0]["window_cycles"])
    nwin = -(-total // wc)
    blocks = [b for b in STACK if any(r["block"] == b for r in rows)]
    m = np.zeros((len(blocks), nwin))
    for r in rows:
        w = int(r["window"])
        m[blocks.index(r["block"]), w] += int(r["toggles"]) / min(wc, total - w * wc)
    return blocks, np.arange(nwin) * wc, m, total


def phase_table(tb: str) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(lambda: {"cycles": 0, "blocks": defaultdict(int)})
    for r in _read("hw_activity_phases.csv"):
        if r["tb"] == tb:
            out[r["phase"]]["cycles"] = int(r["cycles"])
            out[r["phase"]]["blocks"][r["block"]] += int(r["toggles"])
    return out


def draw_raster(ax, tb: str, tl: dict, lanes: list[tuple[str, str]], extra=({}, {}), k: float = 1.0):
    """Toggles per cycle of each block in each window (rows: blocks), under lanes of the run's states (same axes)."""
    blocks, starts, m, total = activity_raster(tb)
    norm = LogNorm(vmin=0.3, vmax=4000)
    wc = starts[1] - starts[0]
    im = ax.imshow(np.maximum(m, 0.3), aspect="auto", cmap=cmap_blue(), norm=norm, interpolation="nearest",
                   extent=(0, len(starts) * wc, len(blocks) - 0.5, -0.5), zorder=2)
    ys = [-1.0 - 1.05 * i for i in range(len(lanes))][::-1]
    draw_lanes(ax, tl, [(u, lab, y) for (u, lab), y in zip(lanes, ys)], 0, total, k, total, extra, h=0.78, labels_left=False)
    ax.set_yticks(list(range(len(blocks))) + ys)
    ax.set_yticklabels([SHORT[b] for b in blocks] + [lab for _, lab in lanes], fontsize=5.0 * k)
    ax.tick_params(axis="y", pad=14.0 * k, length=0)
    ax.set_ylim(len(blocks) - 0.5, min(ys) - 0.6)
    ax.set_xlim(0, total)
    ax.grid(False)
    ax.xaxis.set_major_formatter(lambda v, _: _n(v))
    w_in = _axes_inches(ax)[0]
    span = len(blocks) - 0.5 - (min(ys) - 0.6)
    for i, b in enumerate(blocks):  # a colour chip between the label and the axis: the block's colour on every sheet
        ax.add_patch(Rectangle((-11.0 * k / 72 / w_in, (len(blocks) - 0.5 - i - 0.32) / span), 6.0 * k / 72 / w_in, 0.64 / span,
                               transform=ax.transAxes, fc=COLOUR[b], ec="none", clip_on=False, zorder=3))
    ax.axhline(-0.5, color=INK2, lw=0.5, zorder=4)
    return im


def fig36_activity():
    W, H = 190, 206
    D = Diagram(W, H, "Switching activity of the RTL in simulation: when and where the bits toggle",
                subtitle="Measured: Icarus Verilog 12.0, every net of the design dumped into a pipe and counted (python/scripts/vcd_activity.c): bit toggles per clock cycle,\n"
                         "per block, per window of cycles and per state of the run, on the testbench records.  Toggles are the main term of dynamic power but not a power figure\n"
                         "(no capacitances, no technology); memory arrays are not dumped, their traffic is counted as write-enable cycles.")
    tp, tb = timeline("psd"), timeline("bsp")
    # (a), (b): rasters with the state lanes above -----------------------------------------------------------------
    for (tag, title, sub, run, tl, lanes_, y0, extra) in [
        ("(a)", "PSD top level, WL = 12: toggles per cycle of each block, windows of 512 cycles",
         "the FFT datapath (butterfly, rotators) switches while it transforms (T_FFT, short) and again while the engine reads the spectra out (merge M_*, long)",
         "psd", tp, [("top", "top level"), ("engine", "PSD engine")], 150, ({}, {})),
        ("(b)", "Bispectrum top level, WL = 12: windows of 256 cycles",
         "the same during the bispectrum engine's window stage W_*, which reads the spectrum of the frame", "bsp", tb,
         [("top", "top level"), ("engine", "bispectrum engine")], 104, LANE_BSP)]:
        card(D, 2, y0, 186, 44, tag, title, sub, plot=False)
        ax = D.inset(28.0, y0 + 6.5, 146.0, 27.0, fs=4.6, grid=False)
        im = draw_raster(ax, run, tl, lanes_, extra)
        ax._redraw = lambda a, k, run=run, tl=tl, lanes_=lanes_, extra=extra: (
            _restyle(a, k), a.grid(False), draw_raster(a, run, tl, lanes_, extra, k), labels(a, "clock cycle", fs=5.8 * k))
        labels(ax, "clock cycle")
        cb = D.inset(178.0, y0 + 6.5, 1.6, 27.0, fs=4.2, grid=False)
        D.fig.colorbar(im, cax=cb)
        cb.set_ylabel("toggles per cycle", fontsize=4.6, labelpad=1.5)
        cb.tick_params(labelsize=4.2, length=1.5)

    # (c) phase x block matrix ----------------------------------------------------------------------------------------
    P = phase_table("psd")
    keep = [ph for ph in P if P[ph]["cycles"] >= 500]
    order_key = {"T_CLR/S_CLR": 0, "T_LOAD": 1, "T_FFT": 2}
    keep.sort(key=lambda ph: (order_key.get(ph, 3), ph.replace("T_SEG/M", "T_SEG/0").replace("W_S", "W_Y").replace("W_ACC", "W_Z")))
    blocks = [b for b in STACK if any(b in P[ph]["blocks"] for ph in keep)]
    mat = np.array([[P[ph]["blocks"].get(b, 0) / P[ph]["cycles"] for b in blocks] for ph in keep])
    m_ph = [ph for ph in P if "/M_" in ph]
    rot_m = sum(P[ph]["blocks"].get("rotators", 0) for ph in m_ph) / sum(P[ph]["cycles"] for ph in m_ph)
    rot_f = P["T_FFT"]["blocks"]["rotators"] / P["T_FFT"]["cycles"]
    ax = card(D, 2, 2, 112, 98, "(c)", "PSD run: toggles per cycle of each block in each state (states of 500 cycles or more)",
              f"top-level state / engine state.  The FFT core computes only in T_FFT, yet in the merge states M_*, which read its spectra out through\n"
              f"the bank crossbar, its rotators switch {rot_m:.0f} bits per cycle ({100 * rot_m / rot_f:.0f} % of their rate in T_FFT): nothing holds the butterfly's inputs still",
              pad=(30.0, 13.0, 4.0, 12.0))
    norm = LogNorm(vmin=0.3, vmax=4000)
    ax.imshow(np.maximum(mat, 0.3), aspect="auto", cmap=cmap_blue(), norm=norm, interpolation="nearest", zorder=2)
    for i in range(len(keep)):
        for j in range(len(blocks)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 9.5 else (f"{v:.1f}" if v >= 0.05 else "0"), fontsize=4.4,
                    color="#ffffff" if v > 300 else INK, ha="center", va="center", zorder=3)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([f"{ph}  ({_n(P[ph]['cycles'])})" for ph in keep], fontsize=4.8)
    ax.set_xticks(range(len(blocks)))
    wrap = {"FFT memory, crossbar and control": "FFT memory,\ncrossbar,\ncontrol", "rotator ROMs": "rotator\nROMs", "PSD engine": "PSD\nengine",
            "bispectrum engine": "bispectrum\nengine", "top level": "top\nlevel"}
    ax.set_xticklabels([wrap.get(b, SHORT[b]) for b in blocks], fontsize=4.6)
    ax.tick_params(axis="x", length=0, pad=5.0)
    ax.grid(False)
    for j, b in enumerate(blocks):  # colour chips above the columns
        ax.add_patch(Rectangle((j - 0.32, -0.78), 0.64, 0.2, fc=COLOUR[b], ec="none", clip_on=False, zorder=3))

    # (d) where the FFT datapath's toggles fall --------------------------------------------------------------------------
    groups = [("FFT runs (T_FFT)", lambda ph: ph == "T_FFT", BLUE, 0.0), ("load (T_LOAD)", lambda ph: ph == "T_LOAD", BLUE, 0.6),
              ("engine reads the spectra (merge M_*)", lambda ph: "/M_" in ph, MAGENTA, 0.0),
              ("engine windows, squares (W_*)", lambda ph: "/W_" in ph, MAGENTA, 0.5),
              ("other states", lambda ph: not (ph in ("T_FFT", "T_LOAD") or "/M_" in ph or "/W_" in ph), MUTED, 0.5)]
    fb = ["FFT memory, crossbar and control", "butterfly", "rotators", "rotator ROMs"]
    ax = card(D, 116, 52, 72, 48, "(d)", "When the FFT core's blocks switch (PSD run)",
              "share of each block's toggles over the run, by state; the core computes only in T_FFT", pad=(27.0, 12.0, 4.0, 10.4))
    run_tot = {b: sum(P[ph]["blocks"].get(b, 0) for ph in P) for b in fb}
    for i, b in enumerate(fb):
        y = len(fb) - 1 - i
        left = 0.0
        for name, f, col, a in groups:
            v = sum(P[ph]["blocks"].get(b, 0) for ph in P if f(ph)) / run_tot[b]
            ax.barh(y, v, left=left, height=0.6, color=tint(col, a) if a else col, ec="#ffffff", lw=0.6, zorder=3)
            if v >= 0.08:
                ax.text(left + v / 2, y, f"{100 * v:.0f} %", fontsize=4.4, color=_on(col) if not a else INK, ha="center", va="center", zorder=4)
            left += v
        ax.text(-0.01, y, SHORT[b], transform=ax.get_yaxis_transform(), fontsize=4.8, color=INK, ha="right", va="center")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25 %", "50 %", "75 %", "100 %"])
    ax.set_ylim(-0.6, len(fb) - 0.4)
    ax.set_yticks([])
    handles = [Rectangle((0, 0), 1, 1, fc=tint(g[2], g[3]) if g[3] else g[2], ec="none") for g in groups]
    ax.legend(handles, [g[0] for g in groups], fontsize=4.3, frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.38, -0.16),
              handlelength=1.0, handletextpad=0.35, columnspacing=0.9)

    # (e) write-port use of the RAMs ---------------------------------------------------------------------------------------
    mem = _read("hw_memory_writes.csv")
    tot = {r["tb"]: int(r["cycles"]) for r in _read("hw_activity_blocks.csv")}
    agg: dict[tuple[str, str], int] = defaultdict(int)
    for r in mem:
        if r["tb"] not in ("psd", "bsp"):
            continue
        ram = r["ram"]
        if "g_bank" in ram:
            core = ram.split(".")[0].replace("u_", "")
            name = f"FFT {core.replace('core', 'core ').strip()} banks, each".replace("core  ", "core ")
            agg[(r["tb"], name)] += int(r["write_cycles"])
        else:
            agg[(r["tb"], ram.replace("u_eng.", "engine RAM ").replace("u_half", "top-level RAM half"))] += int(r["write_cycles"])
    for key in [k for k in agg if "banks, each" in k[1]]:
        agg[key] //= 8
    items = sorted(agg.items(), key=lambda kv: (kv[0][0] != "psd", kv[0][1]))
    ax = card(D, 116, 2, 72, 48, "(e)", "Write-port use of the RAMs over the run",
              "cycles with the write enable high / cycles of the run", pad=(27.0, 8.0, 4.0, 10.4))
    for i, ((tbn, nm), v) in enumerate(items):
        y = len(items) - 1 - i
        frac = v / tot[tbn]
        col = BLUE if "bank" in nm else (MAGENTA if tbn == "psd" else VIOLET)
        ax.barh(y, frac, height=0.6, color=col, ec="none", zorder=3)
        ax.text(frac + 0.006, y, f"{100 * frac:.1f} %", fontsize=4.3, color=INK, va="center", ha="left")
        ax.text(-0.01, y, f"{'PSD' if tbn == 'psd' else 'bispectrum'}: {nm}", transform=ax.get_yaxis_transform(), fontsize=4.4, color=INK,
                ha="right", va="center")
    ax.set_xlim(0, max(v / tot[t] for (t, _), v in items) * 1.25)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    D.save(FIGS / "fig36_hw_activity")


# ---------------------------------------------------------------------------------------------------------------
# fig37: Table 9 of the paper, drawn
# ---------------------------------------------------------------------------------------------------------------
def _t9_name(m: str) -> str:
    return {"Estimator based on Radix-2/8 FFT": "radix-2/8 FFT", "Estimator based on Unrolled CORDIC": "unrolled CORDIC",
            "Estimator based on Single CORDIC": "single CORDIC", "Proposed Estimator": "proposed"}.get(m, m)


def fig37_paper_table9():
    from btpsd.paperdata import table9
    T = table9()
    W, H = 170, 132
    D = Diagram(W, H, "Table 9 of the paper, drawn: resources, throughput and power of the compared estimators",
                subtitle="Paper-reported values only (Artix-7, WL = 10, data/paper_table9_fpga_comparison.csv), drawn as hollow black marks as on every sheet; the\n"
                         "energy per sample in (b) is power / throughput of the same rows.  The open-source runs of sheets 32 to 36 map this repository's reference RTL\n"
                         "with Yosys and nextpnr onto other devices and stay on their own sheets.")
    prop = next(r for r in T if r["method"] == "Proposed Estimator")

    def scatter(ax, xs, ys, names, k=1.0):
        for x, y, nm in zip(xs, ys, names):
            st = dict(PAPER)
            if nm == "proposed":
                st.update(ms=6.4, mew=1.6)
            ax.plot([x], [y], **st, zorder=4)
            ax.annotate(nm, (x, y), xytext=(4.5 if nm == "proposed" else 3.5, 0), textcoords="offset points",
                        fontsize=(5.4 if nm == "proposed" else 4.6) * k, color=INK, va="center", ha="left",
                        fontweight="bold" if nm == "proposed" else "normal", zorder=5)

    def guide_label(ax, f, x_right, y_top, text):
        """Label a guide curve y = f(x) where it leaves the plot: at the right edge, or at the top if it leaves there."""
        x = x_right
        if f(x) > y_top:
            lo, hi = ax.get_xlim()[0], x_right
            for _ in range(40):  # bisection for f(x) = y_top
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if f(mid) < y_top else (lo, mid)
            x = lo
        ax.text(x, f(x), text, fontsize=4.2, color=INK2, ha="right", va="bottom", clip_on=True)

    names = [_t9_name(r["method"]) + (f" ({r['dsp']} DSP)" if r["dsp"] else "") for r in T]
    names = [("proposed" if n.startswith("proposed") else n) for n in names]
    ax = card(D, 2, 66, 82, 50, "(a)", "LUTs against throughput", "label: reference or variant of the paper; DSP slices in brackets",
              pad=(11.0, 8.0, 3.0, 10.4))
    scatter(ax, [r["throughput_msps"] for r in T], [r["lut"] for r in T], names)
    ax.set_xlim(110, 420)
    ax.set_ylim(4200, 8400)
    labels(ax, "throughput (Msps)", "LUTs")
    ax.yaxis.set_major_formatter(lambda v, _: _n(v))

    ax = card(D, 86, 66, 82, 50, "(b)", "Power against throughput, with lines of equal energy per sample",
              "dashed: 0.8, 1.0, 1.2 and 1.4 nJ per input sample (power / throughput)", pad=(11.0, 8.0, 3.0, 10.4))
    xs = np.linspace(100, 420, 50)
    ax.set_xlim(110, 420)
    ax.set_ylim(170, 370)
    for e in (0.8, 1.0, 1.2, 1.4):
        ax.plot(xs, e * xs, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=2)
        guide_label(ax, lambda x, e=e: e * x, 404, 356, f"{e:g} nJ")
    scatter(ax, [r["throughput_msps"] for r in T], [r["power_mw"] for r in T], [_t9_name(r["method"]) for r in T])
    labels(ax, "throughput (Msps)", "power (mW)")

    ax = card(D, 2, 2, 82, 62, "(c)", "Power-delay product as printed (mW × clock cycles of latency)",
              "sorted; hollow bars: paper-reported", pad=(26.0, 8.0, 4.0, 10.4))
    rows = sorted(T, key=lambda r: r["pdp"])
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        nm = _t9_name(r["method"])
        ax.barh(y, r["pdp"], height=0.6, fc="#ffffff", ec=INK, lw=1.3 if nm == "proposed" else 0.7, zorder=3)
        ax.text(r["pdp"] + 4000, y, _n(r["pdp"]), fontsize=4.4, color=INK, va="center", ha="left")
        ax.text(-0.01, y, nm, transform=ax.get_yaxis_transform(), fontsize=4.8, color=INK, ha="right", va="center",
                fontweight="bold" if nm == "proposed" else "normal")
    ax.set_xlim(0, 470000)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda v, _: _n(v))
    labels(ax, "PDP (mW × cycles)")

    ax = card(D, 86, 2, 82, 62, "(d)", "Clock frequency against samples per cycle R",
              "dotted: throughput = R × frequency, 150 to 350 Msps", pad=(11.0, 8.0, 3.0, 10.4))
    rr = np.linspace(0.45, 1.15, 80)
    ax.set_xlim(0.5, 1.12)
    ax.set_ylim(190, 400)
    for tput in (150, 200, 250, 300, 350):
        ax.plot(rr, tput / rr, color=MUTED, lw=0.6, ls=(0, (1, 1.6)), zorder=2)
        x_lab = max(0.52, min(1.1, tput / 198.0))  # where the curve meets the bottom of the plot, kept inside it
        ax.text(x_lab, tput / x_lab, f"{tput} Msps", fontsize=4.2, color=INK2, ha="right", va="bottom", clip_on=True)
    scatter(ax, [r["R"] for r in T], [r["freq_mhz"] for r in T], [_t9_name(r["method"]) for r in T])
    labels(ax, "R (samples per clock cycle)", "clock frequency (MHz)")
    D.save(FIGS / "fig37_paper_table9")


def main():
    fig32_floorplan()
    fig33_wordlength()
    fig34_timing()
    fig35_cycles()
    fig36_activity()
    fig37_paper_table9()


if __name__ == "__main__":
    main()
