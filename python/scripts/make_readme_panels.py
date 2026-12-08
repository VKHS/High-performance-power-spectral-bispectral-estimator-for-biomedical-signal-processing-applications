"""Single-plot images of the signal figures for the README, large enough to read.

GitHub shows a README at most about 880 pixels wide.  A figure sheet puts several plots side by side and labels them in
4 to 6 pt type, so there each plot comes out a few hundred pixels wide with type of 5 to 8 pixels.  This script makes one
image per signal plot, sized for the README column:

* Sheets fig01, fig13, fig22, fig29 and fig31: the scripts that draw them run again with ``btpsd.viz.SAVE_HOOK`` set.
  The hook receives each finished sheet instead of writing it, shows one plot at a time on a canvas of README size,
  scales its type to 10.5 pt tick labels (the other text in proportion) and its lines to match, and writes it at
  200 dpi.  Data, curves, limits, colours and labels are those of the sheet; the maps of fig13 get the sheet's colour bar.
* Paper Figs. 18-20 and 24-32 (the recorded EEG-1, EOG-1 and EMG-1 signals, their PSDs and bispectra): each image is
  cut into its plots, the bispectra at the white gaps between them.  In Figs. 18-20 the PSD's axis label touches the
  signal plot and the signal plot's last tick label runs under it, so the cut follows the signal plot's right frame
  and the stray piece of the other plot on each side is painted white; nothing else is changed.

Writes docs/figures/panels/*.png, docs/paper_figures/panels/*.jpg and docs/figures/panels/manifest.json (file, source,
caption, display width in pixels), from which README.md shows them.  Run with ``python python/scripts/make_readme_panels.py``.
"""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import ScalarFormatter
from PIL import Image

from _common import FIGS, ROOT

from btpsd import viz

PANELS = FIGS / "panels"
PAPER = ROOT / "docs" / "paper_figures"
PAPER_PANELS = PAPER / "panels"
DPI = 200
TICK_PT = 10.5
WIDE = (7.6, 3.4)  # plot box of a curve, inches (100 px per inch on the page)
TALL = (6.4, 4.2)  # plot box of a narrow curve of the sheet
MAP = (5.0, 5.0)  # plot box of a 2-D map

# sheet -> (script that draws it, [(axes index on the sheet, file stem, box, caption)])
SHEETS = {
    "fig01": ("make_diagrams_a", [
        (2, "fig01_b_psd", (7.0, 4.0), "`fig01` (b): PSD of a synthetic record, the floating-point Welch average and the model at WL = 12"),
        (3, "fig01_c_bispectrum", MAP, "`fig01` (c): |B(f1, f2)| in dB of the same kind of record, model at WL = 14"),
    ]),
    "fig22": ("make_signal_figures", [
        (1, "fig22_a_record", WIDE, "`fig22` (a) EEG-like: the record"),
        (2, "fig22_a_psd", WIDE, "`fig22` (a) EEG-like: PSD of the model at WL = 10 against the floating-point Welch average"),
        (3, "fig22_b_record", WIDE, "`fig22` (b) AR(2) narrow-band: the record"),
        (4, "fig22_b_psd", WIDE, "`fig22` (b) AR(2) narrow-band: PSD"),
        (5, "fig22_c_record", WIDE, "`fig22` (c) white noise: the record"),
        (6, "fig22_c_psd", WIDE, "`fig22` (c) white noise: PSD"),
    ]),
    "fig13": ("make_plots", [
        (1 + 4 * r + c, f"fig13_{sig}_{view}", MAP, f"`fig13` {name}: {head}")
        for r, (sig, name) in enumerate([("eeg", "EEG-like with a phase-locked harmonic"), ("qpc", "quadratic phase coupling"),
                                         ("pink", "pink noise, no coupling")])
        for c, (view, head) in enumerate([("overview", "overview, Hann window"), ("rect", "zoom, rectangular window"),
                                          ("hann", "zoom, Hann window"), ("hamming", "zoom, Hamming window")])
    ]),
    "fig29": ("make_spectral_figures", [
        (1, "fig29_a_tone_zoom", WIDE, "`fig29` (a) a tone between two bins: bins 276 to 326"),
        (2, "fig29_a_tone_band", WIDE, "`fig29` (a) a tone between two bins: the whole one-sided band"),
        (3, "fig29_b_leakage", (7.0, 4.4), "`fig29` (b) leakage floor against tone position (solid: hardware, dashed: exact)"),
        (4, "fig29_c_equal", TALL, "`fig29` (c) resolving two tones of equal amplitude: valley depth between the peaks"),
        (5, "fig29_c_20db", TALL, "`fig29` (c) resolving two tones, the second 20 dB lower: valley depth between the peaks"),
        (6, "fig29_d_averaging", (7.0, 4.4), "`fig29` (d) averaging: spread of the PSD estimate of white noise, Hann window"),
    ]),
    "fig31": ("make_mc_figures", [
        (2, "fig31_d_record", WIDE, "`fig31` (d) the self-test record of the in-fabric generator (first 160 samples)"),
        (3, "fig31_e_spectrum", WIDE, "`fig31` (e) its spectrum: exact Welch average, floating-point six-tap merge and the model's words"),
    ]),
}
COLOURBAR = {"fig13": 13}  # axes index of the colour bar that the maps of the sheet share


def _own_y_axis(ax) -> None:
    """fig29 (c), right plot: on the sheet it leaves its y tick labels and label to its left neighbour."""
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylabel("valley depth (dB)", fontsize=ax.xaxis.label.get_fontsize())


FIXES = {"fig29_c_20db": _own_y_axis}  # changes a plot needs once it stands alone

# paper figure -> (number of plots, [(file stem, caption)])
SIGNALS = {"eeg1": "EEG-1", "eog1": "EOG-1", "emg1": "EMG-1"}
WINDOWS = {"rectangular": "rectangular window", "hann": "Hann window", "hamming": "Hamming window"}


def paper_specs() -> dict:
    specs = {}
    for n, sig in zip((18, 19, 20), SIGNALS):
        specs[n] = [(f"paperfig{n}_a_signal", f"Paper Fig. {n}: the recorded {SIGNALS[sig]} signal"),
                    (f"paperfig{n}_b_psd", f"Paper Fig. {n}: PSD of {SIGNALS[sig]}: 64-bit floating-point periodogram, the proposed "
                                           "Blackman-Tukey estimator at WL = 10 and a floating-point ARMA(18,20) estimator")]
    n = 24
    for sig in SIGNALS:
        for win in WINDOWS:
            what = f"Paper Fig. {n}: {SIGNALS[sig]}, {WINDOWS[win]}"
            specs[n] = [(f"paperfig{n}_a_cumulant", f"{what}: third-order cumulant"),
                        (f"paperfig{n}_b_magnitude", f"{what}: bispectrum magnitude"),
                        (f"paperfig{n}_c_phase", f"{what}: bispectrum phase")]
            n += 1
    return specs


# ---------------------------------------------------------------------------------------------------------------
# sheets
# ---------------------------------------------------------------------------------------------------------------
def _tick_pt(ax) -> float:
    for axis in (ax.xaxis, ax.yaxis):
        ticks = axis.get_major_ticks()
        if ticks:
            return ticks[0].label1.get_fontsize()
    return 6.0


def _scale(ax, k: float) -> None:
    """Type times k, lines and marks times sqrt(k), legend redrawn at the new size."""
    m = k ** 0.5
    for t in [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label, ax.xaxis.get_offset_text(),
              ax.yaxis.get_offset_text(), *ax.texts]:
        t.set_fontsize(t.get_fontsize() * k)
    tick = ax.yaxis.get_major_ticks()[0] if ax.yaxis.get_major_ticks() else None
    ax.tick_params(axis="both", which="both", labelsize=_tick_pt(ax) * k)
    if tick is not None:
        ax.tick_params(axis="both", which="major", length=tick.tick1line.get_markersize() * m,
                       width=tick.tick1line.get_markeredgewidth() * m, pad=tick.get_pad() * m)
    for ln in ax.lines:
        ln.set_linewidth(ln.get_linewidth() * m)
        ln.set_markersize(ln.get_markersize() * m)
        ln.set_markeredgewidth(ln.get_markeredgewidth() * m)
    for p in ax.patches:
        p.set_linewidth(p.get_linewidth() * m)
    for c in ax.collections:
        c.set_linewidths(np.atleast_1d(c.get_linewidths()) * m)
    for s in ax.spines.values():
        s.set_linewidth(s.get_linewidth() * m)
    leg = ax.get_legend()
    if leg is not None:
        handles = list(leg.legend_handles)
        for h in handles:
            if hasattr(h, "set_linewidth"):
                h.set_linewidth(h.get_linewidth() * m)
            if hasattr(h, "set_markersize"):
                h.set_markersize(h.get_markersize() * m)
        labels = [t.get_text() for t in leg.get_texts()]
        ax.legend(handles, labels, loc=leg._loc, fontsize=leg._fontsize * k, frameon=leg.get_frame_on(), ncols=leg._ncols,
                  handlelength=leg.handlelength, handletextpad=leg.handletextpad, borderpad=leg.borderpad,
                  labelspacing=leg.labelspacing, columnspacing=leg.columnspacing, markerscale=leg.markerscale)


def _draw_single(d, ax, box, out: Path, cbar=None) -> tuple[int, int]:
    """Show only ``ax`` (and ``cbar``) on the sheet's figure at README size and write it; returns the PNG size."""
    fig = d.fig
    for a in fig.axes:
        a.set_visible(False)
    left, bottom, top, right = 1.0, 0.75, 0.45, 0.3
    w, h = box
    extra = 0.0 if cbar is None else 1.1
    fw, fh = left + w + right + extra, bottom + h + top
    fig.set_size_inches(fw, fh)
    ax.set_position([left / fw, bottom / fh, w / fw, h / fh])
    ax.set_visible(True)
    if cbar is not None:
        cbar.set_position([(left + w + 0.22) / fw, bottom / fh, 0.24 / fw, h / fh])
        cbar.set_visible(True)
    fig.savefig(out, dpi=DPI, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.1)
    ax.set_visible(False)
    if cbar is not None:
        cbar.set_visible(False)
    with Image.open(out) as im:
        return im.size


def sheet_hook(manifest: list):
    def hook(d, stem: Path) -> None:
        pre = stem.name.split("_")[0]
        if pre not in SHEETS:
            return
        axes = d.fig.axes
        cbar = None
        if pre in COLOURBAR:
            cbar = axes[COLOURBAR[pre]]
            _scale(cbar, TICK_PT / _tick_pt(cbar))
            cbar.set_ylabel("dB relative to the peak", fontsize=TICK_PT, labelpad=6)
        for idx, name, box, caption in SHEETS[pre][1]:
            ax = axes[idx]
            if name in FIXES:
                FIXES[name](ax)
            _scale(ax, TICK_PT / _tick_pt(ax))
            out = PANELS / f"{name}.png"
            w, h = _draw_single(d, ax, box, out, cbar if pre in COLOURBAR else None)
            manifest.append(dict(file=out.relative_to(ROOT).as_posix(), source=f"docs/figures/{stem.name}.png", caption=caption,
                                 width=int(round(w * 100 / DPI)), height=int(round(h * 100 / DPI))))
            print(f"wrote {out.relative_to(ROOT)}")
    return hook


def make_sheet_panels(manifest: list) -> None:
    PANELS.mkdir(parents=True, exist_ok=True)
    viz.SAVE_HOOK = sheet_hook(manifest)
    argv = sys.argv
    try:
        for script in dict.fromkeys(s for s, _ in SHEETS.values()):
            sys.argv = [script]
            runpy.run_path(str(Path(__file__).with_name(f"{script}.py")), run_name="__main__")
    finally:
        viz.SAVE_HOOK = None
        sys.argv = argv


# ---------------------------------------------------------------------------------------------------------------
# paper figures
# ---------------------------------------------------------------------------------------------------------------
def _white_runs(white: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, v in enumerate(white):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(white)))
    return runs


def cut_points(gray: np.ndarray, n: int) -> list[int]:
    """Columns between the n plots of a strip: the middles of the n - 1 widest white gaps away from the edges."""
    width = gray.shape[1]
    white = (gray > 225).mean(axis=0) > 0.995
    gaps = [r for r in _white_runs(white) if r[0] > 0.15 * width and r[1] < 0.85 * width]
    gaps = sorted(sorted(gaps, key=lambda r: r[1] - r[0], reverse=True)[:n - 1])
    return [(a + b) // 2 for a, b in gaps]


def _ink_runs(ink: np.ndarray) -> list[tuple[int, int]]:
    return _white_runs(ink)


def cut_signal_psd(im: Image.Image, gray: np.ndarray) -> list[Image.Image]:
    """Paper Figs. 18-20: the signal plot and the PSD plot, separated along the signal plot's right frame."""
    height, width = gray.shape
    dark = gray < 170
    xf = max(range(int(0.40 * width), int(0.60 * width)), key=lambda x: dark[:, x].mean())  # right frame of the signal plot
    frame = gray < 215  # frames may be drawn in light grey
    yb = max(range(int(0.6 * height), height), key=lambda y: frame[y, 60:xf - 20].mean())  # its bottom frame
    band = (gray[yb + 2:, :] < 226).any(axis=0)
    tail = next(e for s, e in _ink_runs(band) if e > xf + 3)  # its last tick label runs past the frame up to here
    cut = xf + 3
    a = np.asarray(im).copy()
    left = a[:, :tail + 2].copy()
    left[:yb, cut:] = 255  # the PSD's axis label
    right = a[:, cut:].copy()
    right[yb + 2:, :tail + 2 - cut] = 255  # the tail of the signal plot's last tick label
    return [Image.fromarray(left), Image.fromarray(right)]


def _trim(gray: np.ndarray, margin: int = 12) -> tuple[int, int, int, int]:
    ink = gray <= 225
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    return (max(cols[0] - margin, 0), max(rows[0] - margin, 0), min(cols[-1] + 1 + margin, gray.shape[1]),
            min(rows[-1] + 1 + margin, gray.shape[0]))


def make_paper_panels(manifest: list) -> None:
    PAPER_PANELS.mkdir(parents=True, exist_ok=True)
    for n, plots in paper_specs().items():
        src = next(PAPER.glob(f"paperfig{n}_*.jpg"))
        im = Image.open(src).convert("RGB")
        gray = np.asarray(im.convert("L")).astype(int)
        if n in (18, 19, 20):
            pieces = cut_signal_psd(im, gray)
        else:
            edges = [0, *cut_points(gray, len(plots)), gray.shape[1]]
            pieces = [im.crop((x0, 0, x1, gray.shape[0])) for x0, x1 in zip(edges[:-1], edges[1:])]
        for (stem, caption), piece in zip(plots, pieces):
            a, b, c, e = _trim(np.asarray(piece.convert("L")).astype(int))
            out = PAPER_PANELS / f"{stem}.jpg"
            panel = piece.crop((a, b, c, e))
            panel.save(out, quality=95, subsampling=0, optimize=True)
            wide = panel.size[0] > 1.25 * panel.size[1]
            manifest.append(dict(file=out.relative_to(ROOT).as_posix(), source=src.relative_to(ROOT).as_posix(), caption=caption,
                                 width=min(panel.size[0], 880) if wide else 640, height=None))
            print(f"wrote {out.relative_to(ROOT)}")


def main() -> None:
    manifest: list[dict] = []
    make_sheet_panels(manifest)
    make_paper_panels(manifest)
    (PANELS / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(manifest)} panels, manifest in {(PANELS / 'manifest.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
