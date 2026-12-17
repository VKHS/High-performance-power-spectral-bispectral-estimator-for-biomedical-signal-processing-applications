"""The tables of the hardware analysis, written from ``results/hw_*`` into README.md and docs/HARDWARE.md.

    python python/scripts/make_hw_tables.py           # rewrite the marked tables and the README's hardware plots
    python python/scripts/make_hw_tables.py --check   # exit 1 if a marked block differs from what it is made from

A table sits between ``<!-- hw-table: NAME -->`` and ``<!-- /hw-table -->``; the README's large plots of the hardware
sheets between ``<!-- hw-panels -->`` and ``<!-- /hw-panels -->``, one per row, from ``docs/figures/panels/manifest.json``
(run ``make_readme_panels.py`` first).  Nothing else of the two files is touched.  ``python/tests/test_hw_results.py``
runs the check, so no number of these tables can drift from the stored results.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import defaultdict

from _common import ROOT

import make_hw_figures as F

FILES = [ROOT / "README.md", ROOT / "docs" / "HARDWARE.md"]
BLOCKS = ["FFT memory, crossbar and control", "butterfly", "rotators", "rotator ROMs", "PSD engine", "squarer", "bispectrum engine",
          "top level"]


def n(v) -> str:
    return F._n(v)


def mhz(v) -> str:
    return f"{float(v):.1f}"


def table(head: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---" if a == "l" else "---:" for a in align]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def activity() -> dict:
    out = defaultdict(dict)
    for r in F._read("hw_activity_blocks.csv"):
        out[r["tb"]][r["block"]] = (int(r["toggles"]), int(r["cycles"]))
    return out


def tables() -> dict[str, str]:
    S, B, P, C = F.synth(), F.synth_blocks(), F.pnr(), F.cycles()
    V = F.xbar_variant()
    T = {t["config"]: t for t in F.throughput()}
    A = activity()
    psd, bsp = "xc7_psd_wl12_s1", "xc7_bsp_wl12"
    out = {}

    # ---- README: the headline numbers --------------------------------------------------------------------------
    def tog(tb):
        tot = sum(v[0] for v in A[tb].values())
        cyc = next(iter(A[tb].values()))[1]
        return f"{n(tot / cyc)}"

    fft12, pe12, pm12, be12 = (P[t] for t in ("ecp5_fft_wl12_s6_seed1", "ecp5_psdeng_wl12_sqs_s6_seed1", "ecp5_psdeng_wl12_sqm_s6_seed1",
                                               "ecp5_bspeng_wl12_s6_seed1"))
    sp, sm, sb = (F.steady(C[t]) for t in ("psd_wl12_hann_r1_s1", "psd_wl12_hann_r1_s0", "bsp_wl12_hann_r1"))
    tp, tm, tb = (T[t] for t in ("psd_wl12_hann_r1_s1", "psd_wl12_hann_r1_s0", "bsp_wl12_hann_r1"))
    rows = [
        ["LUTs / flip-flops / DSP48E1 / BRAM36 (Yosys `synth_xilinx`, 7-series cells)",
         f"{n(S[psd]['lut_total'])} / {n(S[psd]['ff'])} / {S[psd]['dsp']} / {S[psd]['bram36']:g}",
         f"{n(S[bsp]['lut_total'])} / {n(S[bsp]['ff'])} / {S[bsp]['dsp']} / {S[bsp]['bram36']:g}"],
        ["the same with the multipliers in LUTs (`-nodsp`): LUTs / MUXF7, MUXF8",
         f"{n(S[psd + '_nodsp']['lut_total'])} / {n(S[psd + '_nodsp']['muxf'])}", f"{n(S[bsp + '_nodsp']['lut_total'])} / {n(S[bsp + '_nodsp']['muxf'])}"],
        ["routed Fmax on an ECP5 (LFE5U-85F, speed 6): FFT core / engine",
         f"{mhz(fft12['fmax_mhz'])} / {mhz(pe12['fmax_mhz'])} MHz (serial squarer), {mhz(pm12['fmax_mhz'])} MHz (multiplier)",
         f"{mhz(fft12['fmax_mhz'])} / {mhz(be12['fmax_mhz'])} MHz"],
        ["clock cycles per input sample, pipeline full (simulation)", f"{sp['per_sample']:.1f} (serial squarer), {sm['per_sample']:.1f} (multiplier)",
         f"{sb['per_sample']:.1f}"],
        ["input samples per second at the slower block's Fmax (derived, upper bound)",
         f"{n(tp['samples_per_s'] / 1e3)} k (serial), {n(tm['samples_per_s'] / 1e3)} k (multiplier)", f"{n(tb['samples_per_s'] / 1e3)} k"],
        ["bit toggles per clock cycle over the testbench run (simulation; clock not counted)", tog("psd"), tog("bsp")],
    ]
    out["summary"] = table(["WL = 12", "PSD top level", "bispectrum top level"], rows, "lrr")

    # ---- synthesis, every configuration -------------------------------------------------------------------------------
    rows = []
    for tag, r in S.items():
        what = {"bt_psd_top": "PSD top level", "bt_bispectrum_top": "bispectrum top level", "fft512_mem": "FFT core"}[r["top"]]
        sq = f", {r['squarer']} squarer" if r["squarer"] != "-" else ""
        rows.append([f"`{tag}`", f"{what}{sq}", r["wl"], r["dsp_mapping"], n(r["lut_total"]), n(r["lut_logic"]), n(r["lut_as_memory"]),
                     n(r["lut_as_srl"]), n(r["ff"]), n(r["carry4"]), n(r["muxf"]), f"{r['bram36']:g}", n(r["dsp"]), n(r["inv"])])
    out["synth"] = table(["tag", "design", "WL", "multipliers", "LUTs", "logic", "LUT-RAM", "SRL", "FFs", "CARRY4", "MUXF7/8", "BRAM36",
                          "DSP48E1", "INV"], rows, "lllrrrrrrrrrrr")

    # ---- blocks at WL 12 --------------------------------------------------------------------------------------------
    rows = []
    for b in BLOCKS:
        cells = []
        for tag in (psd, bsp, psd + "_nodsp"):
            k = B[tag].get(b)
            cells.append("" if not k else f"{n(F.block_luts(k))} / {n(k['ff'])} / {k['dsp']}" + (f" / {k['bram36']:g}" if k["bram36"] else ""))
        if any(cells):
            rows.append([b] + cells)
    out["blocks"] = table(["block", "PSD top level", "bispectrum top level", "PSD top level, -nodsp"], rows, "lrrr")

    # ---- the FFT core alone, and the crossbar experiment ----------------------------------------------------------------
    var = {int(r["wl"]): r for r in V if str(r["measurement"]).startswith("synth_xilinx")}
    rows = []
    for wl in range(8, 17):
        k = B[f"xc7_fft_wl{wl}"]
        x = F.block_luts(k["FFT memory, crossbar and control"])
        v = var.get(wl)
        rows.append([wl, 2 * wl, n(x), n(F.block_luts(k["butterfly"])), n(F.block_luts(k["rotators"])), n(F.block_luts(k["rotator ROMs"])),
                     n(S[f"xc7_fft_wl{wl}"]["lut_total"]), n(v["lut_crossbar_block"]) if v else "", n(v["lut_total"]) if v else ""])
    out["fft_sweep"] = table(["WL", "DW", "crossbar block", "butterfly", "rotators", "rotator ROMs", "FFT core", "crossbar block, multiplexers",
                              "FFT core, multiplexers"], rows)

    # ---- place and route ---------------------------------------------------------------------------------------------------
    rows = []
    for tag, r in P.items():
        name = F.PNR_BLOCK[r["block"]][0] + (f", {r['squarer']} squarer" if r["squarer"] not in ("-", "") else "")
        rows.append([f"`{tag}`", name, r["wl"], r["speed"], r["seed"], mhz(r["fmax_mhz"]), n(r["lut4"]), n(r["ccu2c"]), n(r["ff"]), n(r["mult18"]),
                     n(r["ebr"]), n(r["dpram"]), f"{r['crit_ns']:.2f}", f"{100 * r['crit_routing_ns'] / r['crit_ns']:.0f} %",
                     f"`{r['crit_from']}` → `{r['crit_to']}`"])
    for r in (x for x in V if str(x["measurement"]).startswith("nextpnr")):
        rows.append(["experiment", "FFT core, crossbar as multiplexers", r["wl"], 6, 1, mhz(r["fmax_mhz"]), n(r["lut4"]), "", "", n(r["mult18"]), "",
                     "", f"{r['crit_ns']:.2f}", f"{100 * r['crit_routing_ns'] / r['crit_ns']:.0f} %", f"`{r['crit_from']}` → `{r['crit_to']}`"])
    out["pnr"] = table(["run", "block", "WL", "speed", "seed", "Fmax (MHz)", "LUT4", "CCU2C", "FFs", "MULT18X18D", "EBR", "LUT-RAM",
                        "critical path (ns)", "routing", "from → to"], rows, "lllrrrrrrrrrrrl")

    # ---- clock cycles ---------------------------------------------------------------------------------------------------
    rows = []
    for tag, c in C.items():
        st = F.steady(c)
        if c["kind"] == "psd":
            e = c["engine"]
            per_bin = lambda keys: sum(e[k] for k in keys) / (c["segments"] * 1024)  # noqa: E731
            stages = f"{per_bin(['M_A', 'M_B', 'M_C', 'M_F']):.1f} / {per_bin(['W_A', 'W_B', 'W_C', 'W_F', 'W_G']):.1f} / {per_bin(['W_S']):.1f} / {per_bin(['W_ACC']):.1f}"
            what = f"PSD, {c['squarer']} squarer"
        else:
            stages = ""
            what = "bispectrum"
        rows.append([f"`{tag}`", what, c["wl"], n(c["total"]), n(c["samples"]), f"{100 * (c['top'].get('T_SEG', 0) + c['top'].get('B_ENG', 0)) / c['total']:.0f} %",
                     n(st["cycles"]), st["hop"], f"{st['per_sample']:.1f}", stages])
    out["cycles"] = table(["configuration", "top level", "WL", "cycles of the run", "input samples", "engine's share", "cycles per hop, pipeline full",
                           "hop (samples)", "cycles per sample", "PSD engine per bin: merge / window / W_S / W_ACC"], rows, "lllrrrrrrr")

    # ---- derived throughput ---------------------------------------------------------------------------------------------------
    rows = []
    for t in T.values():
        mux = f"{n(t['samples_per_s_mux'] / 1e3)} k ({mhz(t['clock_mux'])} MHz)" if t["samples_per_s_mux"] else ""
        rows.append([t["name"], f"{t['per_sample']:.1f}", mhz(t["fmax_fft"]), mhz(t["fmax_engine"]), t["limit"], f"{n(t['samples_per_s'] / 1e3)} k", mux])
    out["throughput"] = table(["configuration", "cycles per sample", "Fmax FFT core (MHz)", "Fmax engine (MHz)", "slower", "samples per second",
                               "with the multiplexer crossbar"], rows, "lrrrlrr")

    # ---- switching activity ------------------------------------------------------------------------------------------------
    rows = []
    for b in BLOCKS:
        cells = []
        for tb in ("psd", "bsp", "fft"):
            v = A[tb].get(b)
            cells.append(f"{v[0] / v[1]:.1f}" if v else "")
        if any(cells):
            rows.append([b] + cells)
    out["activity"] = table(["block", "PSD run (WL 12)", "bispectrum run (WL 12)", "FFT testbench (WL 16)"], rows, "lrrr")
    return out


#: a marked block; its content may be empty and never reaches into another marker
MARK = re.compile(r"(<!-- hw-table: (\w+) -->\n)((?:(?!<!-- /?hw-table).)*?)(<!-- /hw-table -->)", re.S)
PANELS = re.compile(r"(<!-- hw-panels -->\n)((?:(?!<!-- /?hw-panels).)*?)(<!-- /hw-panels -->)", re.S)


def panels_block() -> str:
    """The README lines of the large plots of the hardware sheets, in the manifest's order, one per row."""
    man = json.loads((ROOT / "docs" / "figures" / "panels" / "manifest.json").read_text())
    out = []
    for m in man:
        if re.match(r"docs/figures/fig3[2-7]_", m["source"]):
            alt = html.escape(m["caption"].replace("`", ""), quote=True)
            out.append(f'<img src="{m["file"]}" width="{m["width"]}" alt="{alt}">\\\n{m["caption"]}\n')
    return "\n".join(out) + "\n"


def apply(text: str, tabs: dict[str, str], panels: str | None = None) -> str:
    text = MARK.sub(lambda m: m.group(1) + tabs[m.group(2)] + "\n" + m.group(4), text)
    if panels is not None:
        text = PANELS.sub(lambda m: m.group(1) + "\n" + panels + "\n" + m.group(3), text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    tabs = tables()
    panels = panels_block()
    bad = 0
    for path in FILES:
        if not path.exists():
            continue
        text = path.read_text()
        new = apply(text, tabs, panels)
        if args.check:
            if new != text:
                print(f"{path.relative_to(ROOT)}: a marked table differs from results/", file=sys.stderr)
                bad += 1
        elif new != text:
            path.write_text(new)
            print(f"rewrote the tables of {path.relative_to(ROOT)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
