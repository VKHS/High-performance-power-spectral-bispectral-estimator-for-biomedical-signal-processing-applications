"""Write the higher-order-spectra tables of docs/TRISPECTRUM.md and the README's large plots of fig38 to fig45.

    python python/scripts/make_hos_tables.py           # rewrite the marked blocks
    python python/scripts/make_hos_tables.py --check   # exit 1 if a marked block differs from what it is made from

A table sits between ``<!-- hos-table: NAME -->`` and ``<!-- /hos-table -->``; the plots between ``<!-- hos-panels -->`` and
``<!-- /hos-panels -->``.  Every number comes from ``results/hos_*.csv`` or ``data/synthetic/manifest.json``.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import defaultdict

from _common import DATA, RESULTS, ROOT

FILES = [ROOT / "README.md", ROOT / "docs" / "TRISPECTRUM.md"]
MARK = re.compile(r"(<!-- hos-table: (\w+) -->\n)((?:(?!<!-- /?hos-table).)*?)(<!-- /hos-table -->)", re.S)
PANELS = re.compile(r"(<!-- hos-panels -->\n)((?:(?!<!-- /?hos-panels).)*?)(<!-- /hos-panels -->)", re.S)


def _read(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def _n(v) -> str:
    return f"{int(round(float(v))):,}".replace(",", " ")


def _g(v, d=3) -> str:
    return f"{float(v):.{d}g}"


def _table(head, rows, align=None) -> str:
    align = align or ["---"] + ["---:"] * (len(head) - 1)
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def t_counts() -> str:
    rows = []
    for r in _read("hos_domain_counts.csv"):
        rows.append([r["n"], _n(r["psd_points"]), _n(r["bispectrum_inner"]), _n(r["bispectrum_all"]), _n(r["trispectrum_inner"]),
                     _n(r["trispectrum_all"]), _n(r["trispectrum_outer"])])
    return _table(["N", "power spectrum", "bispectrum, inner", "bispectrum, all", "trispectrum, inner", "trispectrum, all",
                   "trispectrum, outer"], rows)


def t_levels() -> str:
    rows = []
    for r in _read("hos_iid_levels.csv"):
        rows.append([r["dist"], f"{float(r['skewness_theory']):.1f}", f"{float(r['skewness_record']):.2f}",
                     f"{float(r['bispectrum_level_over_sigma3']):.2f}", f"{float(r['kurtosis_theory']):.1f}", f"{float(r['kurtosis_record']):.2f}",
                     f"{float(r['trispectrum_level_over_sigma4']):.2f}"])
    return _table(["law", "skewness", "skewness of the record", "bispectrum level / sigma^3", "excess kurtosis",
                   "kurtosis of the record", "trispectrum level / sigma^4"], rows)


def t_coupling() -> str:
    d = defaultdict(dict)
    meta = {}
    for r in _read("hos_coupling.csv"):
        d[r["record"]][int(r["segments"])] = r
        meta[r["record"]] = (r["order"], r["point"])
    ks = (4, 16, 128)
    rows = []
    for rec, by in d.items():
        order, pt = meta[rec]
        rows.append([rec, "bicoherence" if order == "3" else "tricoherence", f"({pt.replace('-', ', ')})"]
                    + [f"{float(by[k]['mean']):.4f}" for k in ks])
    return _table(["record", "statistic", "point", "K = 4", "K = 16", "K = 128"], rows, ["---", "---", "---", "---:", "---:", "---:"])


def t_resolution() -> str:
    d = defaultdict(dict)
    for r in _read("hos_resolution.csv"):
        d[(r["record"], r["order"])][int(r["segment"])] = r
    Ls = sorted({int(r["segment"]) for r in _read("hos_resolution.csv")})
    rows = []
    for (rec, order), by in d.items():
        rows.append([rec, "bispectrum" if order == "3" else "trispectrum"] + [_g(by[L]["nmse_vs_theory"]) for L in Ls])
    seg = {int(r["segment"]): r["segments"] for r in _read("hos_resolution.csv")}
    rows.append(["segments", ""] + [_n(seg[L]) for L in Ls])
    return _table(["process", "spectrum"] + [f"L = {L}" for L in Ls], rows, ["---", "---"] + ["---:"] * len(Ls))


def t_sqnr() -> str:
    d = defaultdict(dict)
    for r in _read("hos_sqnr_vs_wordlength.csv"):
        d[(r["signal"], r["estimator"])][int(r["wl"])] = r
    wls = sorted({int(r["wl"]) for r in _read("hos_sqnr_vs_wordlength.csv")})
    name = {"bispectrum": "bispectrum", "trispectrum_narrow": "trispectrum, narrow", "trispectrum_wide": "trispectrum, wide"}
    rows = [[sig, name[est]] + [f"{float(by[w]['snr_complex_db']):.1f}" for w in wls] for (sig, est), by in d.items()]
    return _table(["record", "estimator"] + [f"WL = {w}" for w in wls], rows, ["---", "---"] + ["---:"] * len(wls))


def t_engine() -> str:
    rows = []
    for r in _read("hos_engine_projection.csv"):
        rows.append([r["engine"], r["band_bins"], _n(r["points"]), r["accumulator_bits"], f"{float(r['memory_bits']) / 1e6:.2f}",
                     r["dp16kd_18kbit"], _n(r["cycles_per_frame"]), _n(r["frames_per_s"]), _n(r["eeg_channels_at_256hz"]), r["basis"]])
    return _table(["engine", "band (bins)", "points", "accumulator bits", "memory (Mbit)", "DP16KD (18 kbit)", "cycles per frame", "frames/s",
                   "EEG channels at 256 Hz", "basis"], rows, ["---"] + ["---:"] * 8 + ["---"])


def t_dataset() -> str:
    man = json.loads((DATA / "synthetic" / "manifest.json").read_text())
    rows = []
    for name, r in man["records"].items():
        st = r["stored_statistics"]
        fs = "-" if r["fs_hz"] is None else f"{r['fs_hz']:.0f}"
        rows.append([f"`{name}`", fs, r["describe"], f"{st['skewness']:+.2f}", f"{st['excess_kurtosis']:+.2f}"])
    return _table(["record", "fs (Hz)", "what is known", "skewness", "excess kurtosis"], rows, ["---", "---:", "---", "---:", "---:"])


def tables() -> dict[str, str]:
    return {"counts": t_counts(), "levels": t_levels(), "coupling": t_coupling(), "resolution": t_resolution(), "sqnr": t_sqnr(),
            "engine": t_engine(), "dataset": t_dataset()}


def panels_block() -> str:
    """The README lines of the large plots of the higher-order-spectra sheets, in the manifest's order, one per row."""
    man = json.loads((ROOT / "docs" / "figures" / "panels" / "manifest.json").read_text())
    out = []
    for m in man:
        if re.match(r"docs/figures/fig(3[89]|4[0-5])_", m["source"]):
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
                print(f"{path.relative_to(ROOT)}: marked blocks are stale")
                bad += 1
        elif new != text:
            path.write_text(new)
            print(f"rewrote {path.relative_to(ROOT)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
