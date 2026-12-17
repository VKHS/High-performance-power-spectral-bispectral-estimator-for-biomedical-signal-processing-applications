"""Figure sheets 38-45: higher-order spectra, the bispectrum and the trispectrum (model on synthetic signals).

* fig38: one order up: what the power spectrum, the bispectrum and the trispectrum measure, and how many points each has
* fig39: symmetry and principal domains: twelve images of a bispectral coupling, 48 of a trispectral one, the tetrahedron
* fig40: phase coupling: the same power spectrum, a quadratic coupling seen by the bispectrum, a cubic one by the trispectrum
* fig41: closed forms: linear processes and i.i.d. noise against the estimators, and the price of frequency resolution
* fig42: trispectrum atlas of the fixed-point model: signal class x window
* fig43: word length: the paper's Table 10 (bispectrum, recordings), the model's bispectrum and trispectrum
* fig44: a trispectrum engine on the memory-based FFT: block diagram and projected cost (not implemented)
* fig45: the synthetic data set of data/synthetic: records, ground truth, references against the closed forms

Every number is this repository's model on synthetic signals (``results/hos_*.csv``, ``data/synthetic``) except the
hollow black diamonds of fig43 (a), which are the paper's Table 10 as printed, and the projections of fig44, which are
labelled as such.  Run with ``python python/scripts/make_hos_figures.py`` (``--only fig40,fig42`` for some sheets).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from _common import DATA, FIGS, RESULTS
from _sheet import PAPER, card, cmap_blue, labels, legend
from btpsd import bispectrum as B
from btpsd import signals as sg
from btpsd import synthetic as SY
from btpsd import trispectrum as T
from btpsd.metrics import snr_complex_db
from btpsd.reference import get_window
from btpsd.viz import GRID, INK, INK2, KIND, MUTED, PAL, Diagram, tint

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (PAL[k] for k in ("blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red"))
#: colour follows the order of the spectrum on every sheet (and the block colour of its header in fig38)
ORDER = {2: GREEN, 3: BLUE, 4: ORANGE}
KIND.update({"order2": "green", "order3": "blue", "order4": "orange"})
DIST = {"gaussian": MUTED, "laplace": ORANGE, "uniform": AQUA, "exponential": VIOLET}
DIST_LS = {"gaussian": "-", "laplace": "--", "uniform": "-.", "exponential": ":"}
SYN = DATA / "synthetic"


def _n(v) -> str:
    return f"{int(round(v)):,}".replace(",", " ")


def _read(name: str) -> list[dict]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def _records() -> dict[str, np.ndarray]:
    return SY.read_records(SYN)


def _manifest() -> dict:
    return json.loads((SYN / "manifest.json").read_text())


def _cbar(D, im, x, y, h, label=None, ticks=None, fmt=None, w=1.4, fs=5.2):
    cax = D.inset(x, y, w, h, grid=False)
    cb = D.fig.colorbar(im, cax=cax, ticks=ticks, format=fmt)
    cb.outline.set_edgecolor(MUTED)
    cb.outline.set_linewidth(0.6)
    cax.tick_params(labelsize=fs, length=2, pad=1)
    if label:
        cax.set_ylabel(label, fontsize=fs + 0.2, labelpad=2, color=INK2)
    return cax


def _db(v, ref):
    return 20 * np.log10(np.abs(v) / ref + 1e-12)


# ---------------------------------------------------------------------------------------------------------------
# computations shared by the sheets
# ---------------------------------------------------------------------------------------------------------------
def bicoherence_grid(x, L=512, hop=None, window="hann", n=128, full=False):
    """Bicoherence on ``0 <= f1, f2 < n`` (``full``: the whole two-sided grid of an ``L``-point DFT)."""
    F, _, _ = T.segment_dfts(x, L, hop or L, window)
    f = np.arange(L) if full else np.arange(n)
    X1 = F[:, f][:, :, None]
    X2 = F[:, f][:, None, :]
    X3 = F[:, (f[:, None] + f[None, :]) % L]
    num = np.abs(np.sum(X1 * X2 * np.conj(X3), axis=0)) ** 2
    return num / (np.sum(np.abs(X1 * X2) ** 2, axis=0) * np.sum(np.abs(X3) ** 2, axis=0))


def gaussian_planes(pts, L, guard=2):
    """Points within ``guard`` bins of a plane where two of the four frequencies cancel (the moment form of the
    tricoherence is near 1 there for any strong line, whatever the coupling)."""
    s = np.asarray(pts) % L
    s = np.where(s > L // 2, s - L, s)

    def near(a):
        a = ((a + L // 2) % L) - L // 2
        return np.abs(a) <= guard

    return near(s[:, 0] + s[:, 1]) | near(s[:, 0] + s[:, 2]) | near(s[:, 1] + s[:, 2])


def tricoherence_slice(x, k3, n=64, L=512, hop=None, window="hann"):
    """Tricoherence on the slice ``k3`` (``0 <= k1, k2 < n``), NaN on the Gaussian planes."""
    pts = T.slice_points(k3, n)
    _, t2 = T.tricoherence(x, pts=pts, L=L, hop=hop or L, window=window)
    t2 = np.where(gaussian_planes(pts, L), np.nan, t2)
    return t2.reshape(n, n)


def psd(x, L=512, window="hann"):
    F, s2, _ = T.segment_dfts(x, L, L // 2, window)
    return T.psd_density(F, s2)


# ---------------------------------------------------------------------------------------------------------------
# fig38: the family of spectra
# ---------------------------------------------------------------------------------------------------------------
def fig38_family():
    counts = {int(r["n"]): {k: int(v) for k, v in r.items()} for r in _read("hos_domain_counts.csv")}
    c512 = counts[512]
    W, H = 150, 120
    D = Diagram(W, H, "One order up: what the power spectrum, the bispectrum and the trispectrum measure",
                subtitle="Moments, cumulants and spectra of order 2, 3 and 4 of a zero-mean stationary signal x(n); the trispectrum is the "
                         "paper's bispectrum extended by one factor.  Numbers: this repository's model on synthetic signals.")
    # ---- (a) the ladder
    y0, h = 62.0, 49.0
    D.card(1.5, y0, W - 3.0, h)
    D.panel(3.3, y0 + h - 3.3, "(a)", "Moment, cumulant, spectrum: three orders side by side", fs=8.2)
    cols = [(2, "Power spectrum  P(f)", "order 2"), (3, "Bispectrum  B(f1, f2)", "order 3"), (4, "Trispectrum  T(f1, f2, f3)", "order 4")]
    rows = [
        ("cumulant", ["c2(t) = E[x(n) x(n+t)]", "c3(t1, t2) = E[x x(n+t1) x(n+t2)]",
                      "c4(t1, t2, t3) = E[x x1 x2 x3]\n - c2(t1) c2(t3-t2) - c2(t2) c2(t3-t1) - c2(t3) c2(t2-t1)"]),
        ("spectrum", ["P(f) = sum c2(t) e^(-j2 pi f t)", "B = sum c3(t1, t2) e^(-j2 pi (f1 t1 + f2 t2))",
                      "T = sum c4(t1, t2, t3) e^(-j2 pi (f1 t1 + f2 t2 + f3 t3))"]),
        ("from the FFT", ["<|X(f)|^2>", "<X(f1) X(f2) X*(f1+f2)>",
                          "<X1 X2 X3 X4*> - <X1 X2><X3 X4*>\n - <X1 X3><X2 X4*> - <X1 X4*><X2 X3>,  f4 = f1+f2+f3"]),
        ("zero for", ["(never, for a non-zero signal)", "Gaussian and symmetric\ndistributions", "Gaussian signals"]),
        ("detects", ["how power is spread over f", "quadratic phase coupling,\nskewness", "cubic phase coupling, kurtosis,\nsymmetric non-Gaussianity"]),
        ("independent points, N = 512", [f"{_n(c512['psd_points'])}",
                                         f"{_n(c512['bispectrum_all'])}  ({_n(c512['bispectrum_inner'])} inner)",
                                         f"{_n(c512['trispectrum_all'])}  ({_n(c512['trispectrum_inner'])} inner)"]),
    ]
    xl, cw, gap = 24.0, 39.0, 2.5
    for j, (order, head, sub) in enumerate(cols):
        x = xl + j * (cw + gap)
        D.box(x, y0 + h - 12.0, cw, 6.0, f"{head}\n{sub}", kind=f"order{order}", fs=6.6)
        if j < 2:
            D.arrow([(x + cw + 0.2, y0 + h - 9.0), (x + cw + gap - 0.2, y0 + h - 9.0)], color=INK2, lw=0.9)
        for i, (_, cells) in enumerate(rows):
            yy = y0 + h - 18.0 - i * 5.6
            D.text(x + cw / 2, yy, cells[j], fs=5.4 if j == 2 and i in (0, 2) else 5.8, color=INK, mono=i in (0, 1, 2))
    for i, (name, _) in enumerate(rows):
        D.text(4.0, y0 + h - 18.0 - i * 5.6, name, fs=6.0, ha="left", color=INK2, bold=True)
    for i in range(len(rows) + 1):
        yy = y0 + h - 15.2 - i * 5.6
        D.ax.plot([3.5, W - 3.5], [yy, yy], color=GRID, lw=0.6, zorder=1)
    # ---- (b) interactions on the frequency axis
    yb, hb = 2.0, 58.0
    card(D, 1.5, yb, 47.0, hb, "(b)", "Which frequencies interact", "test records: a quadratic triad and a cubic quartet (bins of 512)", plot=False)
    ax = D.inset(5.0, yb + 7.0, 40.5, hb - 17.0, grid=False)
    ax.set_xlim(0, 150)
    ax.set_ylim(-1.15, 1.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for yy, tones, col, name, eq in ((0.55, (32, 104, 136), ORDER[3], "bispectrum", "32 + 104 = 136"),
                                     (-0.6, (20, 40, 56, 116), ORDER[4], "trispectrum", "56 + 40 + 20 = 116")):
        ax.axhline(yy, color=GRID, lw=0.8)
        for f in tones:
            ax.plot([f, f], [yy, yy + 0.28], color=col, lw=1.6, solid_capstyle="butt")
            ax.text(f, yy + 0.33, str(f), ha="center", va="bottom", fontsize=5.2, color=INK)
        top = tones[-1]
        for f in tones[:-1]:
            mid = (f + top) / 2
            ax.annotate("", xy=(top, yy - 0.02), xytext=(f, yy - 0.02),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, connectionstyle="arc3,rad=0.35", shrinkA=1, shrinkB=1))
        ax.text(2, yy - 0.42, f"{name}: {eq}, phases locked", fontsize=5.6, color=INK, ha="left")
    ax.set_xlabel("frequency (bin of a 512-point FFT)", fontsize=5.8, labelpad=1)
    # ---- (c) distributions of the i.i.d. records
    rec = _records()
    man = _manifest()["records"]
    card(D, 50.5, yb, 47.0, hb, "(c)", "Four i.i.d. records, four shapes", "density of the stored samples; sigma = 0.12 for all four",
         plot=False)
    ax = D.inset(56.0, yb + 7.0, 39.0, hb - 17.0)
    bins = np.linspace(-0.6, 0.6, 121)
    for d in ("gaussian", "laplace", "uniform", "exponential"):
        st = man[f"iid_{d}"]["stored_statistics"]
        h_, e = np.histogram(rec[f"iid_{d}"], bins=bins, density=True)
        ax.plot(0.5 * (e[1:] + e[:-1]), h_, color=DIST[d], lw=1.0, ls=DIST_LS[d],
                label=f"{d}: skew {st['skewness']:+.2f}, kurt {st['excess_kurtosis']:+.2f}")
    ax.set_yscale("log")
    ax.set_ylim(0.02, 30)
    ax.set_xlim(-0.6, 0.6)
    labels(ax, "sample value", "density")
    legend(ax, loc="upper left", fs=4.8)
    # ---- (d) flat levels
    lv = {r_["dist"]: r_ for r_ in _read("hos_iid_levels.csv")}
    card(D, 99.5, yb, 49.0, hb, "(d)", "Flat levels of i.i.d. noise", "measured level over the domain (bars) against c3, c4 (ticks)", plot=False)
    ax = D.inset(106.0, yb + 7.0, 40.5, hb - 17.0)
    names = ["gaussian", "laplace", "uniform", "exponential"]
    xs = np.arange(4)
    for k, (key, th, col, lab) in enumerate((("bispectrum_level_over_sigma3", "skewness_theory", ORDER[3], "bispectrum / sigma^3"),
                                            ("trispectrum_level_over_sigma4", "kurtosis_theory", ORDER[4], "trispectrum / sigma^4"))):
        v = np.array([float(lv[n_][key]) for n_ in names])
        t = np.array([float(lv[n_][th]) for n_ in names])
        ax.bar(xs + (k - 0.5) * 0.36, v, 0.32, color=tint(col, 0.35), edgecolor=col, lw=0.8, label=lab, hatch="////" if k else None)
        ax.plot(np.vstack([xs + (k - 0.5) * 0.36 - 0.17, xs + (k - 0.5) * 0.36 + 0.17]), np.vstack([t, t]), color=INK, lw=1.1)
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=5.4)
    labels(ax, None, "level (units of sigma^3, sigma^4)")
    legend(ax, loc="upper left", fs=4.9)
    ax.text(0.03, 0.80, "64-point segments, 1 279 of them\nblack ticks: skewness, excess kurtosis", transform=ax.transAxes, fontsize=4.8,
            ha="left", va="top", color=INK2)
    D.save(FIGS / "fig38_hos_family")


# ---------------------------------------------------------------------------------------------------------------
# fig39: symmetry and principal domains
# ---------------------------------------------------------------------------------------------------------------
TETRA = np.array([[0, 0, 0], [0.5, 0, 0], [1 / 6, 1 / 6, 1 / 6], [0.5, 0.5, -0.5]])  # inner domain, normalised frequency


def _tetra(ax, alpha=0.08):
    faces = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
    cols = [tint(ORANGE, 0.6), tint(MUTED, 0.3), tint(ORANGE, 0.6), tint(ORANGE, 0.6)]
    for f, c in zip(faces, cols):
        pc = Poly3DCollection([TETRA[f]], facecolor=c, edgecolor=ORANGE, lw=0.6, alpha=alpha if c != cols[1] else alpha * 2.5)
        ax.add_collection3d(pc)
    for i in range(4):
        for j in range(i + 1, 4):
            ax.plot(*TETRA[[i, j]].T, color=ORANGE, lw=0.9)


def _style3d(ax, fs=5.4):
    ax.set_facecolor("#ffffff")
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("#fbfbfa")
        a.pane.set_edgecolor(GRID)
        a._axinfo["grid"]["color"] = GRID
        a._axinfo["grid"]["linewidth"] = 0.5
    ax.tick_params(labelsize=fs - 0.6, pad=0)


def cube_images(n=64, bins=(48, 40, 16), thr=0.5):
    """Tricoherence of a cubic-coupling record on the whole n^3 grid (rectangular window, bin-centred tones); the points
    above ``thr`` away from the Gaussian planes are the images of the coupling under the 48 symmetries."""
    x, b = sg.cpc(512 * 32, bins=bins, coupled=True, seed=0)
    L = n
    F, _, _ = T.segment_dfts(x, L, L, "rect")
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    t = T.cumulant_terms(F, g, chunk=131072)
    t2 = np.abs(t["m4"]) ** 2 / (np.real(t["n123"]) * np.real(t["n4"]))
    s = np.where(g > n // 2, g - n, g)

    def near(a):
        a = ((a + n // 2) % n) - n // 2
        return np.abs(a) <= 1

    gauss = near(s[:, 0] + s[:, 1]) | near(s[:, 0] + s[:, 2]) | near(s[:, 1] + s[:, 2])
    hi = (t2 > thr) & ~gauss
    k = tuple(v * n // 512 for v in b[:3])
    imgs, conj = T.symmetry_images(np.array([k]), n)
    imgs = np.where(imgs > n // 2, imgs - n, imgs)[:, 0, :]
    return s[hi] / n, t2[hi], imgs / n, conj, k, float(np.max(t2[~gauss & ~hi]))


def fig39_domains():
    W, H = 150, 118
    D = Diagram(W, H, "Symmetry and the principal domains: twelve images of a bispectral coupling, 48 of a trispectral one",
                subtitle="A real signal's bispectrum repeats in 12 sectors of the (f1, f2) plane and its trispectrum in 48 cells of the "
                         "(f1, f2, f3) cube; an estimator needs one sector or cell.  Synthetic records; frequencies in cycles per sample.")
    # (a) bicoherence over the whole plane
    x = _records()["qpc_coupled"]
    bc = bicoherence_grid(x, L=128, hop=128, window="rect", full=True)
    bc = np.fft.fftshift(bc)
    card(D, 1.5, 59.0, 47.0, 51.0, "(a)", "Bispectrum: 12 sectors", "bicoherence of qpc_coupled on the whole plane", plot=False)
    ax = D.inset(8.0, 66.0, 33.0, 33.0, grid=False)
    f = (np.arange(128) - 64) / 128
    im = ax.imshow(bc.T, origin="lower", extent=(f[0] - 1 / 256, f[-1] + 1 / 256, f[0] - 1 / 256, f[-1] + 1 / 256), cmap=cmap_blue(),
                   vmin=0, vmax=1, interpolation="nearest", aspect="equal")
    lim = 0.5
    t = np.linspace(-lim, lim, 3)
    for sl in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2)):  # f1 = 0, f2 = 0, f3 = 0, f1 = f2, f1 = f3, f2 = f3
        a, b_ = sl  # line a f1 + b f2 = 0 drawn as points
        if b_ == 0:
            ax.plot([0, 0], [-lim, lim], color=MUTED, lw=0.5, ls=":")
        else:
            ax.plot(t, -a * t / b_, color=MUTED, lw=0.5, ls=":")
    it = np.array([[0, 0], [0.5, 0], [0.25, 0.25]])
    ot = np.array([[0.5, 0], [1 / 3, 1 / 3], [0.25, 0.25]])
    ax.add_patch(Polygon(it, closed=True, fc="none", ec=BLUE, lw=1.0))
    ax.add_patch(Polygon(ot, closed=True, fc="none", ec=BLUE, lw=0.8, ls="--"))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
    ax.set_yticks([-0.5, -0.25, 0, 0.25, 0.5])
    labels(ax, "f1", "f2")
    D.text(8.0, 62.0, "solid blue: inner triangle, dashed: outer triangle; dotted: the six lines of symmetry", fs=4.7, ha="left", color=INK2)
    _cbar(D, im, 42.5, 66.0, 33.0, "bicoherence", ticks=[0, 0.5, 1])
    # (b) the 48 images in the cube
    pts, vals, imgs, conj, k, rest = cube_images()
    card(D, 50.5, 59.0, 50.0, 51.0, "(b)", "Trispectrum: 48 images", "tricoherence > 0.5 on the whole 64^3 grid, Gaussian planes left out",
         plot=False)
    ax = D.fig.add_axes([(53.0) / W, (65.0) / H, 45.0 / W, 38.0 / H], projection="3d", zorder=3)
    ax._hos_note = (len(pts), len({tuple(np.round(v, 6)) for v in imgs.tolist()}))
    _style3d(ax)
    _tetra(ax)
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=ORDER[4], s=9, depthshade=False, edgecolors=INK, linewidths=0.25)
    kin = np.array(k) / 64
    ax.scatter([kin[0]], [kin[1]], [kin[2]], s=55, facecolors="none", edgecolors=INK, linewidths=1.0, depthshade=False)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(-0.5, 0.5)
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_yticks([0, 0.5])
    ax.set_zticks([-0.5, 0, 0.5])
    ax.set_xlabel("f1", fontsize=5.4, labelpad=-6)
    ax.set_ylabel("f2", fontsize=5.4, labelpad=-6)
    ax.set_zlabel("f3", fontsize=5.4, labelpad=-6)
    ax.view_init(elev=18, azim=-58)
    D.text(53.0, 62.0, f"{len(pts)} points above 0.5, the {ax._hos_note[1]} images of ({k[0]}, {k[1]}, {k[2]})/64 (cpc, bins 48, 40, 16 of 512); "
           f"ring: the one in the tetrahedron.\nLargest value at any other point: {rest:.2f}.  Rectangular window, 512 segments of 64.",
           fs=4.6, ha="left", color=INK2)
    # (c) the tetrahedron, annotated
    card(D, 102.5, 59.0, 46.0, 51.0, "(c)", "The inner principal domain", "f1 >= f2 >= |f3|,  f1 + f2 + f3 <= 1/2: volume 1/72", plot=False)
    ax3 = D.fig.add_axes([(104.0) / W, (65.0) / H, 43.0 / W, 38.0 / H], projection="3d", zorder=3)
    _style3d(ax3)
    _tetra(ax3, alpha=0.18)
    names = ["0", "A (1/2, 0, 0)", "B (1/6, 1/6, 1/6)", "C (1/2, 1/2, -1/2)"]
    offs = [(-0.03, 0, 0.03), (0.02, -0.02, -0.16), (0.0, 0.0, 0.05), (-0.20, 0.06, 0.14)]
    for p, nm, o in zip(TETRA, names, offs):
        ax3.text(p[0] + o[0], p[1] + o[1], p[2] + o[2], nm, fontsize=4.8, color=INK, ha="center")
    for (a_, b_, c_), nm, col in (((56, 40, 20), "cubic coupling\n(56, 40, 20)/512", ORDER[4]), ((20, 20, 20), "third harmonic\n(20, 20, 20)/512", VIOLET)):
        ax3.scatter([a_ / 512], [b_ / 512], [c_ / 512], s=16, color=col, depthshade=False, edgecolors=INK, linewidths=0.3)
    ax3.text(56 / 512 + 0.02, 40 / 512, 20 / 512 - 0.07, "(56, 40, 20)", fontsize=4.6, color=INK)
    ax3.text(20 / 512 - 0.03, 20 / 512, 20 / 512 + 0.05, "(20, 20, 20)", fontsize=4.6, color=INK)
    ax3.set_xlim(0, 0.5)
    ax3.set_ylim(0, 0.5)
    ax3.set_zlim(-0.5, 0.2)
    ax3.set_xticks([0, 0.25, 0.5])
    ax3.set_yticks([0.25, 0.5])
    ax3.set_zticks([-0.5, -0.25, 0, 0.2])
    ax3.set_xlabel("f1", fontsize=5.4, labelpad=-6)
    ax3.set_ylabel("f2", fontsize=5.4, labelpad=-6)
    ax3.set_zlabel("f3", fontsize=5.4, labelpad=-6)
    ax3.view_init(elev=16, azim=-62)
    D.text(104.0, 62.0, "grey face 0-A-C: f3 = -f2, where the four frequencies pair up (Gaussian face)", fs=4.7, ha="left", color=INK2)
    # (d) counts against N
    cnt = _read("hos_domain_counts.csv")
    card(D, 1.5, 2.0, 72.0, 55.0, "(d)", "Points to compute per segment", "exact counts: Burnside's lemma (all), enumeration (inner)", plot=False)
    ax = D.inset(10.0, 9.5, 60.0, 37.5)
    n = np.array([int(r["n"]) for r in cnt])
    series = [("psd_points", "power spectrum, N/2 + 1", ORDER[2], "o", "-"),
              ("bispectrum_all", "bispectrum, all (~N^2/12)", ORDER[3], "s", "-"), ("bispectrum_inner", "bispectrum, inner (~N^2/16)", ORDER[3], "s", "--"),
              ("trispectrum_all", "trispectrum, all (~N^3/48)", ORDER[4], "^", "-"), ("trispectrum_inner", "trispectrum, inner (~N^3/72)", ORDER[4], "^", "--")]
    for key, lab, col, mk, ls in series:
        v = np.array([int(r[key]) for r in cnt])
        ax.plot(n, v, ls, color=col, marker=mk, ms=3.2, lw=1.0, label=lab, mfc="#ffffff" if ls == "--" else col)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([str(v) for v in n])
    labels(ax, "FFT size N", "independent points")
    legend(ax, loc="upper left", fs=4.9)
    c = {int(r["n"]): r for r in cnt}[512]
    ax.annotate(f"N = 512: {_n(int(c['trispectrum_all']))}", xy=(512, int(c["trispectrum_all"])), xytext=(70, 4e6), fontsize=4.9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.annotate(f"N = 512: {_n(int(c['bispectrum_all']))}", xy=(512, int(c["bispectrum_all"])), xytext=(300, 900), fontsize=4.9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    # (e) the Gaussian face: moment against cumulant
    x = _records()["pink"]
    F, _, s4 = T.segment_dfts(x, 512, 256, "hann")
    k1, k2 = 48, 24
    k3 = np.arange(-k2, k2 + 1)
    pts = np.stack([np.full(len(k3), k1), np.full(len(k3), k2), k3], 1)
    tt = T.cumulant_terms(F, pts)
    tri = np.abs(tt["m4"]) ** 2 / (np.real(tt["n123"]) * np.real(tt["n4"]))
    card(D, 75.5, 2.0, 73.0, 55.0, "(e)", "On the Gaussian face the pairs must come off", f"pink noise (Gaussian), k1 = {k1}, k2 = {k2}, k3 = -{k2} .. {k2}",
         plot=False)
    ax = D.inset(84.0, 9.5, 52.0, 37.5)
    ax.plot(k3, np.abs(tt["m4"] / s4), color=MUTED, lw=1.0, marker="o", ms=2.0, label="|fourth moment| / sum w^4")
    ax.plot(k3, np.abs(tt["cum"] / s4), color=ORDER[4], lw=1.2, marker="^", ms=2.4, label="|T|, pairs removed")
    ax.set_yscale("log")
    ax.axvline(-k2, color=INK2, lw=0.6, ls=":")
    ax.annotate("k3 = -k2: the Gaussian face", xy=(-k2, float(np.abs(tt["m4"][0] / s4))), xytext=(-k2 + 5, float(np.abs(tt["m4"][0] / s4)) * 1.6),
                fontsize=4.9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    labels(ax, "k3 (bin of 512)", "magnitude")
    legend(ax, loc="upper right", fs=4.9)
    ax.text(0.30, 0.03, "elsewhere both are estimation noise, larger where the 1/f spectrum is large (k3 near 0)", transform=ax.transAxes,
            fontsize=4.7, color=INK2)
    ax2 = ax.twinx()
    ax2.plot(k3, tri, color=BLUE, lw=0.8, ls="--", label="tricoherence (moment form)")
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(labelsize=5.0, length=2, pad=1, colors=BLUE)
    ax2.set_ylabel("tricoherence", fontsize=5.6, color=BLUE, labelpad=1)
    for s in ("top",):
        ax2.spines[s].set_visible(False)
    ax2.spines["right"].set_color(BLUE)
    D.save(FIGS / "fig39_hos_domains")


# ---------------------------------------------------------------------------------------------------------------
# fig40: phase coupling
# ---------------------------------------------------------------------------------------------------------------
def _stack3d(ax, x, ks=(0, 10, 20, 30), n=64):
    zs = []
    for k3 in ks:
        t2 = tricoherence_slice(x, k3, n=n, L=512, hop=512, window="hann")
        zs.append((k3, t2))
    X, Y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    cm = cmap_blue()
    for k3, t2 in zs:
        fc = cm(np.clip(np.nan_to_num(t2), 0, 1))
        fc[..., 3] = np.where(np.nan_to_num(t2) > 0.08, 0.95, 0.18)
        ax.plot_surface(X, Y, np.full_like(X, k3, dtype=float), facecolors=fc, rstride=1, cstride=1, shade=False, linewidth=0,
                        antialiased=False)
        ax.plot([0, n, n, 0, 0], [0, 0, n, n, 0], [k3] * 5, color=MUTED, lw=0.5)
    return zs


def fig40_coupling():
    rec = _records()
    W, H = 150, 136
    D = Diagram(W, H, "Phase coupling: the same power spectrum, a quadratic coupling seen at third order, a cubic one only at fourth",
                subtitle="Records of data/synthetic: tones whose phases are redrawn every 512 samples, either locked (coupled) or independent.  "
                         "Hann window, 512-point segments aligned with the phase blocks.")
    # (a) spectra
    card(D, 1.5, 92.0, 48.0, 36.0, "(a)", "Power spectra: coupled = uncoupled", "Welch average, 63 segments", plot=False)
    ax = D.inset(9.0, 98.5, 38.0, 21.0)
    for name, col, ls in (("qpc_coupled", ORDER[3], "-"), ("qpc_uncoupled", ORDER[3], ":"), ("cpc_coupled", ORDER[4], "-"), ("cpc_uncoupled", ORDER[4], ":")):
        p = psd(rec[name])[:160]
        ax.plot(np.arange(160), 10 * np.log10(p / p.max() + 1e-12), color=col, lw=0.9 if ls == "-" else 1.2, ls=ls, label=name.replace("_", " "))
    ax.set_ylim(-70, 5)
    labels(ax, "bin (of 512)", "dB re peak")
    legend(ax, loc="lower right", fs=4.6, ncols=2)
    # (b) bicoherence maps
    for j, (name, sub) in enumerate((("qpc_coupled", "quadratic coupling at (104, 32): bicoherence 1"), ("cpc_coupled", "cubic coupling only: nothing at third order"))):
        x0 = 51.5 + j * 49.0
        card(D, x0, 92.0, 47.5, 36.0, f"(b{j + 1})", f"Bicoherence, {name.replace('_', ' ')}", sub, plot=False)
        bc = bicoherence_grid(rec[name], L=512, hop=512, n=128)
        ax = D.inset(x0 + 11.0, 95.5, 24.0, 24.0, grid=False)
        im = ax.imshow(bc.T, origin="lower", extent=(-0.5, 127.5, -0.5, 127.5), cmap=cmap_blue(), vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([0, 32, 64, 96, 127])
        ax.set_yticks([0, 32, 64, 96, 127])
        labels(ax, "f1 (bin)", "f2 (bin)")
        if j == 0:
            ax.plot([104, 32], [32, 104], "o", ms=7, mfc="none", mec=INK, mew=0.7)
        _cbar(D, im, x0 + 37.0, 95.5, 24.0, "bicoherence", ticks=[0, 0.5, 1])
    # (c) tricoherence slices
    for j, (name, sub) in enumerate((("cpc_coupled", "rings: (56, 40) and its mirror; white: Gaussian planes"), ("cpc_uncoupled", "independent phases: nothing"))):
        x0 = 1.5 + j * 49.0
        card(D, x0, 50.0, 47.5, 39.0, f"(c{j + 1})", f"Tricoherence, {name.replace('_', ' ')}", "slice k3 = 20, " + sub, plot=False)
        t2 = tricoherence_slice(rec[name], 20, n=64)
        ax = D.inset(x0 + 11.0, 53.5, 26.0, 26.0, grid=False)
        im = ax.imshow(t2.T, origin="lower", extent=(-0.5, 63.5, -0.5, 63.5), cmap=cmap_blue(), vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([0, 20, 40, 56, 63])
        ax.set_yticks([0, 20, 40, 63])
        labels(ax, "k1 (bin)", "k2 (bin)")
        ax.plot([56, 40], [40, 56], "o", ms=7, mfc="none", mec=INK, mew=0.7)
        _cbar(D, im, x0 + 39.0, 53.5, 26.0, "tricoherence", ticks=[0, 0.5, 1])
    # (d) stacked slices in 3-D
    card(D, 99.5, 50.0, 49.0, 39.0, "(d)", "Four slices of the cube", "tricoherence of cpc coupled at k3 = 0, 10, 20, 30", plot=False)
    ax3 = D.fig.add_axes([101.0 / W, 51.0 / H, 46.0 / W, 29.5 / H], projection="3d", zorder=3)
    _style3d(ax3)
    _stack3d(ax3, rec["cpc_coupled"])
    ax3.set_xlim(0, 64)
    ax3.set_ylim(0, 64)
    ax3.set_zlim(0, 30)
    ax3.set_xticks([0, 32, 64])
    ax3.set_yticks([32, 64])
    ax3.set_zticks([0, 10, 20, 30])
    ax3.set_xlabel("k1", fontsize=5.4, labelpad=-6)
    ax3.set_ylabel("k2", fontsize=5.4, labelpad=-6)
    ax3.set_zlabel("k3", fontsize=5.4, labelpad=-6)
    ax3.view_init(elev=24, azim=-60)
    # (e) detection against the number of segments
    cp = defaultdict(dict)
    for r_ in _read("hos_coupling.csv"):
        cp[r_["record"]][int(r_["segments"])] = (float(r_["mean"]), float(r_["min"]), float(r_["max"]))
    card(D, 1.5, 2.0, 73.0, 45.0, "(e)", "Coupled stays at 1, uncoupled falls as 1/K",
         "coherence at the coupling point against the number K of 512-sample segments; mean of 10 seeds, bars: min to max", plot=False)
    ax = D.inset(10.0, 8.5, 60.0, 28.0)
    for name, col, mk, ls in (("qpc_coupled", ORDER[3], "s", "-"), ("qpc_uncoupled", ORDER[3], "s", ":"), ("cpc_coupled", ORDER[4], "^", "-"),
                              ("cpc_uncoupled", ORDER[4], "^", ":"), ("eeg_coupled", BLUE, "o", "--"), ("eeg_cubic", ORANGE, "D", "--")):
        K = np.array(sorted(cp[name]))
        m = np.array([cp[name][k][0] for k in K])
        lo = np.array([cp[name][k][1] for k in K])
        hi = np.array([cp[name][k][2] for k in K])
        ax.plot(K, m, ls, color=col, marker=mk, ms=3.0, lw=1.0, label=name.replace("_", " ") + (" (bi)" if "qpc" in name or name == "eeg_coupled" else " (tri)"),
                mfc="#ffffff" if ls == ":" else col)
        if ls == ":":
            ax.vlines(K * (1.04 if "cpc" in name else 0.96), lo, hi, color=col, lw=0.6)
    K = np.array([4, 128])
    ax.plot(K, 1.0 / K, color=INK2, lw=0.7, ls="-.", label="1/K")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["4", "8", "16", "32", "64", "128"])
    ax.set_ylim(1e-4, 2)
    labels(ax, "segments K", "coherence")
    legend(ax, loc="lower left", fs=4.6, ncols=2)
    # (f) EEG-like: second harmonic in the bispectrum, third harmonic in the trispectrum
    card(D, 76.5, 2.0, 72.0, 45.0, "(f)", "EEG-like: the harmonic decides the order",
         "fs = 256 Hz, bin 20 = 10 Hz; rings at (20, 20) and (20, 20, 20)", plot=False)
    for i, name in enumerate(("eeg_coupled", "eeg_cubic")):
        x = rec[name]
        maps = (bicoherence_grid(x, L=512, hop=512, n=64), tricoherence_slice(x, 20, n=64))
        D.text(79.0, 29.5 - i * 18.5, name.replace("_", " "), fs=5.8, ha="left", color=INK, bold=True)
        D.text(79.0, 26.8 - i * 18.5, "2nd harmonic locked" if i == 0 else "3rd harmonic locked", fs=4.8, ha="left", color=INK2)
        for j, (m, lab) in enumerate(zip(maps, ("bicoherence", "tricoherence, k3 = 20"))):
            ax = D.inset(100.0 + j * 24.0, 22.0 - i * 18.5, 15.0, 15.0, grid=False)
            ax.imshow(m[:48, :48].T, origin="lower", extent=(-0.5, 47.5, -0.5, 47.5), cmap=cmap_blue(), vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([0, 20, 40])
            ax.set_yticks([0, 20, 40])
            ax.tick_params(labelsize=4.6)
            if i == 0:
                ax.set_title(lab, fontsize=5.2, color=INK, pad=2)
            ax.plot([20], [20], "o", ms=5, mfc="none", mec=INK, mew=0.6)
    D.save(FIGS / "fig40_hos_coupling")


# ---------------------------------------------------------------------------------------------------------------
# fig41: closed forms
# ---------------------------------------------------------------------------------------------------------------
def fig41_closed_forms():
    W, H = 150, 118
    D = Diagram(W, H, "Closed forms: linear processes against the estimators, and what frequency resolution costs",
                subtitle="x = h * w with i.i.d. w has B = c3_w H(f1) H(f2) H*(f1+f2) and T = c4_w H(f1) H(f2) H(f3) H*(f1+f2+f3).  "
                         "Long synthetic records (40 960 samples), Hann window; theory drawn from the filter.")
    x, (b, a) = sg.eog_like(512 * 80, seed=3)
    Lg = 64
    F, _, s4 = T.segment_dfts(x, Lg, Lg // 2, "hann")
    s3 = float(np.sum(get_window("hann", Lg) ** 3))
    f = np.arange(16)
    X1 = F[:, f][:, :, None]
    X2 = F[:, f][:, None, :]
    X3 = F[:, (f[:, None] + f[None, :]) % Lg]
    Best = np.mean(X1 * X2 * np.conj(X3), axis=0) / s3
    F1, F2 = np.meshgrid(f, f, indexing="ij")
    Bth = B.bispectrum_linear(b, a, 2.0 * 0.1**3, F1, F2, Lg)
    pk = np.abs(Bth).max()
    # (a) bispectrum of the EOG-like process
    card(D, 1.5, 59.0, 72.0, 51.0, "(a)", "EOG-like (skewed, linear): bispectrum", "|B| in dB re the peak of the closed form; 64-point segments, bins 1-10",
         plot=False)
    for j, (m, lab) in enumerate(((Best, "estimate, 1 279 segments"), (Bth, "closed form"))):
        ax = D.inset(9.0 + j * 30.0, 64.0, 26.0, 33.0, grid=False)
        im = ax.imshow(np.clip(_db(m, pk), -40, 0)[1:11, 1:11].T, origin="lower", extent=(0.5, 10.5, 0.5, 10.5), cmap=cmap_blue(), vmin=-40,
                       vmax=0, interpolation="nearest", aspect="auto")
        ax.set_title(lab, fontsize=5.6, color=INK, loc="left", pad=2)
        ax.set_xticks([1, 4, 7, 10])
        ax.set_yticks([1, 4, 7, 10])
        labels(ax, "f1 (bin of 64; 4 Hz)", "f2 (bin)" if j == 0 else None)
    _cbar(D, im, 67.0, 64.0, 33.0, "dB", ticks=[-40, -20, 0])
    # (b) trispectrum of the EMG-like process: slice k3 = 4
    x, (b, a) = sg.emg_like(512 * 80, seed=3)
    k3 = 4
    pts = T.slice_points(k3, 16)
    _, Te = T.trispectrum_direct(x, pts=pts, L=Lg, hop=Lg // 2, window="hann")
    Tth = T.trispectrum_linear(b, a, 3.0 * 0.1**4, pts, Lg)
    Te, Tth = Te.reshape(16, 16), Tth.reshape(16, 16)
    pk = np.abs(Tth).max()
    card(D, 76.5, 59.0, 72.0, 51.0, "(b)", "EMG-like (symmetric, linear): trispectrum", f"|T| on the slice k3 = {k3} (64 Hz), dB re the closed form's peak, "
         "bins 1-15", plot=False)
    for j, (m, lab) in enumerate(((Te, "estimate, 1 279 segments"), (Tth, "closed form"))):
        ax = D.inset(84.0 + j * 30.0, 64.0, 26.0, 33.0, grid=False)
        im = ax.imshow(np.clip(_db(m, pk), -40, 0)[1:, 1:].T, origin="lower", extent=(0.5, 15.5, 0.5, 15.5), cmap=cmap_blue(), vmin=-40, vmax=0,
                       interpolation="nearest", aspect="auto")
        ax.set_title(lab, fontsize=5.6, color=INK, loc="left", pad=2)
        ax.set_xticks([1, 5, 10, 15])
        ax.set_yticks([1, 5, 10, 15])
        labels(ax, "k1 (bin of 64; 16 Hz)", "k2 (bin)" if j == 0 else None)
    _cbar(D, im, 142.0, 64.0, 33.0, "dB", ticks=[-40, -20, 0])
    # (c) resolution against accuracy
    res = _read("hos_resolution.csv")
    card(D, 1.5, 2.0, 72.0, 54.0, "(c)", "Finer frequency, larger error", "error of the estimate against the closed form, same 40 960 samples", plot=False)
    ax = D.inset(10.0, 9.0, 60.0, 36.0)
    for rec, order, col, mk, ls in (("eog_like", 3, ORDER[3], "s", "-"), ("eog_like", 4, ORDER[4], "^", "-"), ("emg_like", 4, ORDER[4], "v", "--")):
        rr = [r_ for r_ in res if r_["record"] == rec and int(r_["order"]) == order]
        Ls = np.array([int(r_["segment"]) for r_ in rr])
        e = np.array([float(r_["nmse_vs_theory"]) for r_ in rr])
        ax.plot(Ls, e, ls, color=col, marker=mk, ms=3.4, lw=1.1, label=f"{rec.replace('_', '-')}, {'bispectrum' if order == 3 else 'trispectrum'}",
                mfc="#ffffff" if ls == "--" else col)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([32, 64, 128, 256, 512])
    ax.set_xticklabels(["32", "64", "128", "256", "512"])
    ax.axhline(1.0, color=MUTED, lw=0.7, ls=":")
    ax.text(33, 1.15, "error = signal", fontsize=4.8, color=INK2)
    labels(ax, "segment length L (samples; resolution fs/L)", "normalised squared error")
    legend(ax, loc="upper left", fs=4.9)
    r512 = [r_ for r_ in res if r_["record"] == "eog_like" and int(r_["segment"]) == 512 and int(r_["order"]) == 4][0]
    ax.text(0.98, 0.04, f"L = 512: {r512['segments']} segments, {_n(int(r512['points']))} points", transform=ax.transAxes, fontsize=4.8, ha="right",
            color=INK2)
    # (d) estimate against closed form, point by point
    card(D, 76.5, 2.0, 72.0, 54.0, "(d)", "Point by point, at two resolutions", "Re T of eog-like, estimate against the closed form (inner domain)",
         plot=False)
    ax = D.inset(85.0, 9.0, 55.0, 36.0)
    x, (b, a) = sg.eog_like(512 * 80, seed=3)
    out = {}
    for Lg, col, mk, al in ((512, MUTED, "o", 0.25), (64, ORDER[4], "o", 0.8)):
        pts = T.inner_domain(Lg, Lg // 4)
        pts = pts[pts[:, 1] > 0]
        _, te = T.trispectrum_direct(x, pts=pts, L=Lg, hop=Lg // 2, window="hann")
        th = T.trispectrum_linear(b, a, 6.0 * 0.1**4, pts, Lg)
        if len(pts) > 6000:
            sel = np.random.default_rng(0).choice(len(pts), 6000, replace=False)
            te, th = te[sel], th[sel]
        ax.plot(th.real * 1e5, te.real * 1e5, mk, color=col, ms=2.4 if Lg == 64 else 1.6, alpha=al, label=f"L = {Lg}", mew=0)
        out[Lg] = float(np.mean((te.real * 1e5 < -2.0) | (te.real * 1e5 > 4.0)))
    lim = 2.4
    ax.plot([-lim, lim], [-lim, lim], color=INK, lw=0.7)
    ax.set_xlim(-0.6, lim)
    ax.set_ylim(-2.0, 4.0)
    ax.text(0.98, 0.04, f"outside the axes: {100 * out[512]:.0f} % of the L = 512 points, {100 * out[64]:.0f} % at L = 64", transform=ax.transAxes,
            fontsize=4.8, ha="right", color=INK2)
    labels(ax, "closed form, Re T (x 1e-5)", "estimate, Re T (x 1e-5)")
    legend(ax, loc="upper left", fs=4.9)
    D.save(FIGS / "fig41_hos_closed_forms")


# ---------------------------------------------------------------------------------------------------------------
# fig42: trispectrum atlas of the fixed-point model
# ---------------------------------------------------------------------------------------------------------------
ATLAS = [("eeg_cubic", "EEG-like, phase-locked third harmonic", "alpha 10 Hz (bin 20) and its third harmonic; slice k3 = 20", 20, [(20, 20)],
          (8, 32, 8, 32)),
         ("cpc_coupled", "Cubic phase coupling", "tones at 56, 40, 20 and 116 (bins), the fourth locked; slice k3 = 20", 20, [(56, 40), (40, 56)],
          (32, 64, 28, 60)),
         ("emg_like", "EMG-like, linear, Laplacian drive", "band-pass 20-180 Hz at fs = 1 024 Hz (bins 10-90); slice k3 = 16", 16, [],
          (0, 64, 0, 64)),
         ("pink", "Pink noise (Gaussian)", "the true trispectrum is zero; what is left is estimation noise; slice k3 = 20", 20, [], (0, 32, 0, 32))]


def atlas_data(name, k3, window, wl=14, n=64):
    rec = _records()
    x = rec[name]
    if name == "emg_like":
        x = sg.scale_peak(x)
    pts = T.slice_points(k3, n)
    _, ref = T.trispectrum_direct(x, pts=pts, L=512, hop=256, window=window)
    hw = T.trispectrum_fixed_to_float(T.trispectrum_fixed(x, pts, T.TrispecConfig(wl=wl, window=window)), window)
    return ref.reshape(n, n), hw.reshape(n, n), snr_complex_db(ref, hw)


def fig42_atlas():
    wins = [("rect", "rectangular"), ("hann", "Hann"), ("hamming", "Hamming")]
    W, H = 132, 156
    D = Diagram(W, H, "Trispectrum atlas of the fixed-point model: signal class x window",
                subtitle="|T(k1, k2, k3)| on one k3 slice, dB re the peak of the floating-point estimate with the same window; 512-point segments,\n"
                         "hop 256, WL = 14, wide partial products.  Records of data/synthetic (EMG-like scaled to a 0.9 peak).")
    s = 24.0
    xs = [9.0 + k * 29.4 for k in range(4)]
    heads = ["overview, Hann window", "zoom, rectangular", "zoom, Hann", "zoom, Hamming"]
    for k in range(4):
        D.text(xs[k] + s / 2, H - 12.4, heads[k], fs=7.2, color=INK, bold=True)
    rowh = 34.5
    last = None
    for i, (name, title, sub, k3, marks, (x0, x1, y0, y1)) in enumerate(ATLAS):
        yb = H - 15.0 - (i + 1) * rowh + 4.0
        D.text(2.0, yb + s + 5.2, title, fs=7.4, ha="left", color=INK, bold=True)
        D.text(2.0, yb + s + 2.6, sub, fs=5.6, ha="left", color=INK2)
        data = {w_: atlas_data(name, k3, w_) for w_, _ in wins}
        ref, hw, _ = data["hann"]
        pk = np.abs(ref).max()
        ax = D.inset(xs[0], yb, s, s, grid=False)
        last = ax.imshow(np.clip(_db(hw, pk), -60, 0).T, origin="lower", extent=(-0.5, 63.5, -0.5, 63.5), cmap=cmap_blue(), vmin=-60, vmax=0,
                         interpolation="nearest", aspect="equal")
        if (x1 - x0, y1 - y0) != (64, 64):
            ax.add_patch(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, fc="none", ec=INK, lw=0.7))
        ax.set_xticks([0, 32, 63])
        ax.set_yticks([0, 32, 63])
        ax.set_ylabel("k2 (bin)", fontsize=5.6, labelpad=1.0)
        if i == len(ATLAS) - 1:
            ax.set_xlabel("k1 (bin)", fontsize=5.6, labelpad=1.0)
        for j, (wkey, _) in enumerate(wins):
            ref, hw, q = data[wkey]
            pk = np.abs(ref).max()
            ax = D.inset(xs[j + 1], yb, s, s, grid=False)
            sub_img = np.clip(_db(hw, pk)[x0:x1, y0:y1], -60, 0)
            ax.imshow(sub_img.T, origin="lower", extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5), cmap=cmap_blue(), vmin=-60, vmax=0,
                      interpolation="nearest", aspect="equal")
            ax.set_xticks([x0, (x0 + x1) // 2, x1 - 1])
            ax.set_yticks([y0, (y0 + y1) // 2, y1 - 1])
            for (a_, b_) in marks:
                if x0 <= a_ < x1 and y0 <= b_ < y1:
                    ax.plot([a_], [b_], "o", ms=7.0, mfc="none", mec=INK, mew=0.7)
            ax.text(0.97, 0.04, f"SNR {q:.0f} dB", transform=ax.transAxes, ha="right", fontsize=5.0, color=INK,
                    bbox=dict(fc="#ffffff", ec="none", pad=0.8, alpha=0.85))
            if i == len(ATLAS) - 1:
                ax.set_xlabel("k1 (bin)", fontsize=5.6, labelpad=1.0)
    _cbar(D, last, xs[3] + s + 2.4, H - 15.0 - len(ATLAS) * rowh + 4.0, len(ATLAS) * rowh - 10.0, ticks=[-60, -50, -40, -30, -20, -10, 0])
    D.text(W - 1.8, H - 15.0 - 2.0 * rowh + 4.0, "dB re peak", fs=5.6, rot=90, color=INK2)
    D.text(2.0, 3.2, "Rings: coupling points contained in the records by construction (and their mirror k1 <-> k2); the faint lines through them are "
           "estimation noise of the products with the strong lines.\nSNR: complex trispectrum of the model against the floating-point direct estimator "
           "(same window).  The bispectrum counterpart is fig13.", fs=5.5, ha="left", color=INK2)
    D.save(FIGS / "fig42_trispectrum_atlas")


# ---------------------------------------------------------------------------------------------------------------
# fig43: word length
# ---------------------------------------------------------------------------------------------------------------
def fig43_wordlength():
    rows = _read("hos_sqnr_vs_wordlength.csv")
    d = defaultdict(dict)
    for r_ in rows:
        d[(r_["signal"], r_["estimator"])][int(r_["wl"])] = (float(r_["snr_complex_db"]), int(r_["widest_register_bits"]))
    sigs = [("qpc_coupled", "s"), ("cpc_coupled", "^"), ("eeg_coupled", "o"), ("eeg_cubic", "D"), ("emg_like", "v"), ("pink", "P")]
    sigcol = {"qpc_coupled": BLUE, "cpc_coupled": ORANGE, "eeg_coupled": AQUA, "eeg_cubic": VIOLET, "emg_like": MAGENTA, "pink": MUTED}
    W, H = 150, 112
    D = Diagram(W, H, "Word length: rounding that is harmless at third order breaks the fourth",
                subtitle="SNR of the bit-accurate model against floating point, complex, over f1, f2 < 128 (bispectrum) and the inner domain with "
                         "k1 < 64 (trispectrum); 32 chunks per record, Hann window.  (a) is the paper, as printed.")
    # (a) paper Table 10
    t10 = list(csv.DictReader(open(DATA / "paper_table10_bispectrum_sqnr.csv")))
    card(D, 1.5, 56.0, 46.0, 48.0, "(a)", "Paper, Table 10: bispectrum", "recordings, three cases each; as printed", plot=False)
    ax = D.inset(9.0, 62.0, 36.0, 30.0)
    for r_ in t10:
        ax.plot(int(r_["wl"]) + (int(r_["case"]) - 2) * 0.18, float(r_["sqnr_db"]), **{**PAPER, "ms": 2.6, "mew": 0.6})
    ax.set_xticks([10, 12, 14, 16, 18])
    ax.set_ylim(0, 60)
    labels(ax, "word length (bits)", "SQNR (dB), paper's definition")
    ax.plot([], [], label="paper-reported (EEG, EOG, EMG)", **{**PAPER, "ms": 3.0})
    legend(ax, loc="upper left", fs=4.8)
    # (b) model bispectrum
    card(D, 49.5, 56.0, 49.0, 48.0, "(b)", "Model: bispectrum", "one rounding per point (P12 back to WL bits)", plot=False)
    ax = D.inset(58.0, 62.0, 38.0, 30.0)
    for s_, mk in sigs:
        v = d[(s_, "bispectrum")]
        wl = sorted(v)
        ax.plot(wl, [v[w][0] for w in wl], "-", color=sigcol[s_], marker=mk, ms=3.0, lw=1.0, label=s_.replace("_", " "))
    ax.set_xticks([10, 12, 14, 16, 18])
    ax.set_ylim(-10, 80)
    labels(ax, "word length (bits)", "SNR (dB)")
    legend(ax, loc="upper left", fs=4.6, ncols=2)
    # (c) model trispectrum, narrow against wide
    card(D, 100.5, 56.0, 48.0, 48.0, "(c)", "Model: trispectrum", "narrow (dotted): P12, P123 rounded to WL bits; wide: 2 WL", plot=False)
    ax = D.inset(109.0, 62.0, 37.0, 30.0)
    for s_, mk in sigs:
        for est, ls, mfc in (("trispectrum_narrow", ":", "#ffffff"), ("trispectrum_wide", "-", None)):
            v = d[(s_, est)]
            wl = sorted(v)
            ax.plot(wl, [v[w][0] for w in wl], ls, color=sigcol[s_], marker=mk, ms=3.0, lw=1.0, mfc=mfc or sigcol[s_],
                    label=s_.replace("_", " ") if est.endswith("wide") else None)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks([10, 12, 14, 16, 18])
    ax.set_ylim(-10, 80)
    labels(ax, "word length (bits)", "SNR (dB)")
    legend(ax, loc="upper left", fs=4.6, ncols=2)
    # (d) widest register
    card(D, 1.5, 2.0, 72.0, 51.0, "(d)", "Register width in use", "widest accumulator before the averaging shift, over the six records, and the bounds",
         plot=False)
    ax = D.inset(10.0, 9.0, 60.0, 32.0)
    wls = np.array([10, 12, 14, 16, 18])
    for est, col, mk, lab in (("bispectrum", ORDER[3], "s", "bispectrum"), ("trispectrum_narrow", ORDER[4], "^", "trispectrum, narrow"),
                              ("trispectrum_wide", VIOLET, "v", "trispectrum, wide")):
        mx = [max(d[(s_, est)][w][1] for s_, _ in sigs) for w in wls]
        ax.plot(wls, mx, "-", color=col, marker=mk, ms=3.2, lw=1.0, label=lab + " (measured)")
    ax.plot(wls, 2 * wls + 10, "--", color=ORDER[3], lw=0.8, label="2 WL + 10 (RTL bispectrum accumulator)")
    ax.plot(wls, 3 * wls + 6, "--", color=VIOLET, lw=0.8, label="3 WL + log2 S (wide, bound)")
    ax.set_xticks(wls)
    labels(ax, "word length (bits)", "bits")
    legend(ax, loc="upper left", fs=4.7)
    # (e) where the narrow datapath fails
    x = _records()["cpc_coupled"]
    pts = T.slice_points(20, 64)
    _, ref = T.trispectrum_direct(x, pts=pts, L=512, hop=256, window="hann")
    card(D, 75.5, 2.0, 73.0, 51.0, "(e)", "Where the narrow datapath loses it", "error |T_model - T_float| on the slice k3 = 20, cpc coupled, WL = 12",
         plot=False)
    pk = np.abs(ref).max()
    for j, inter in enumerate(("narrow", "wide")):
        hw = T.trispectrum_fixed_to_float(T.trispectrum_fixed(x, pts, T.TrispecConfig(wl=12, intermediate=inter)), "hann")
        err = _db(hw - ref, pk).reshape(64, 64)
        ax = D.inset(83.0 + j * 31.0, 9.0, 24.0, 24.0, grid=False)
        im = ax.imshow(np.clip(err, -100, 0).T, origin="lower", extent=(-0.5, 63.5, -0.5, 63.5), cmap=cmap_blue(), vmin=-100, vmax=0,
                       interpolation="nearest")
        ax.set_title(f"{inter}: SNR {snr_complex_db(ref, hw):.0f} dB", fontsize=5.6, color=INK, loc="left", pad=2)
        ax.set_xticks([0, 32, 63])
        ax.set_yticks([0, 32, 63])
        labels(ax, "k1 (bin)", "k2 (bin)" if j == 0 else None)
    _cbar(D, im, 140.0, 9.0, 24.0, "dB re peak |T|", ticks=[-100, -50, 0])
    D.save(FIGS / "fig43_hos_wordlength")


# ---------------------------------------------------------------------------------------------------------------
# fig44: a trispectrum engine (proposed, not implemented)
# ---------------------------------------------------------------------------------------------------------------
def fig44_engine():
    prov = json.loads((RESULTS / "hos_provenance.json").read_text())
    m = prov["bispectrum_engine_measured"]
    proj = defaultdict(dict)
    for r_ in _read("hos_engine_projection.csv"):
        proj[r_["engine"]][int(r_["band_bins"])] = r_
    W, H = 150, 120
    D = Diagram(W, H, "A trispectrum engine on the memory-based FFT: block diagram and projected cost",
                subtitle="Proposed, not implemented in RTL: the sequential style of rtl/bispectrum_engine.v with one more factor.  Cycles, memory and "
                         "throughput are projected from the measured bispectrum engine (Icarus Verilog cycles, nextpnr Fmax on an ECP5).")
    # (a) block diagram
    y0 = 62.0
    D.card(1.5, y0, W - 3.0, 50.0)
    D.panel(3.3, y0 + 46.7, "(a)", "Datapath of one frame (dashed: not implemented)", fs=8.2)
    v = D.view(0, y0)
    fft = v.box(4.0, 24.0, 18.0, 13.0, "FFT memory\n8 banks, 512 words\nunload port (exists)", kind="memory", fs=6.0)
    win = v.box(27.0, 24.0, 18.0, 13.0, "window\n5-tap kernel, 16 cycles\nper bin (measured)", kind="compute", fs=6.0)
    ram = v.box(50.0, 24.0, 19.0, 13.0, "spectrum RAM x 2\nF(k), k < 3B\ntwo reads a cycle", kind="memory", fs=6.0, dashed=True)
    agu = v.box(50.0, 5.0, 19.0, 12.0, "domain walker\nk1 >= k2 >= |k3|,\nk4 = k1+k2+k3", kind="control", fs=6.0, dashed=True)
    mul = v.box(74.0, 22.0, 25.0, 17.0, "product chain\nP12 = F1 F2 (2 WL)\nP123 = rnd(P12 F3) (2 WL)\nM4 = P123 F4* (3 WL)", kind="compute",
                fs=6.0, dashed=True)
    acc = v.box(104.0, 24.0, 19.0, 13.0, "accumulator RAM\nP x 2 x (3 WL + log2 S)\none per point", kind="accum", fs=6.0, dashed=True)
    pair = v.box(74.0, 4.0, 25.0, 12.0, "pair moments, Gaussian face\n|k2 + k3| <= 2 only", kind="accum", fs=6.0, dashed=True)
    post = v.box(127.0, 17.0, 18.0, 20.0, "once per record\ncum = M4 - pairs\n/ sum w^4\n(tricoherence)", kind="io", fs=6.0, dashed=True)
    v.arrow([fft.r, win.l], bus="WL")
    v.arrow([win.r, ram.l], bus="WL")
    v.arrow([ram.r, (mul.x, ram.r[1])], bus="4 x WL")
    v.arrow([agu.t, ram.b], "k1, k2, k3, k4", lpos=0.5, loff=(5.8, 0))
    v.arrow([(agu.r[0], agu.r[1]), (pair.x, agu.r[1])], None)
    v.arrow([mul.r, (acc.x, mul.r[1])], bus="3 WL")
    v.arrow([acc.r, (post.x, acc.r[1])], None)
    v.arrow([pair.r, (post.x + 4.0, pair.r[1]), (post.x + 4.0, post.y)], None)
    v.text(111.0, 42.0, f"cycles per point: {PROJ_POINT(m):.0f} (projected:\nbispectrum engine {m['cycles_per_point']:.0f}, measured, x 3/2)",
           fs=5.4, color=INK2)
    # (b) points and memory against band
    bands = sorted(proj["trispectrum"])
    card(D, 1.5, 2.0, 48.0, 57.0, "(b)", "Accumulator memory per band", "band B: k1 < B (trispectrum), f1, f2 < B (bispectrum); WL = 12, 64 frames",
         plot=False)
    ax = D.inset(10.0, 9.0, 37.0, 38.0)
    ax.plot(bands, [int(proj["trispectrum"][b_]["memory_bits"]) for b_ in bands], "--^", color=ORDER[4], ms=3.4, lw=1.1, mfc="#ffffff",
            label="trispectrum, P x 2 x 42 bits (projected)")
    ax.plot(bands, [int(proj["bispectrum"][b_]["memory_bits"]) for b_ in bands], "-s", color=ORDER[3], ms=3.0, lw=1.0,
            label="bispectrum, B^2 x 2 x 34 bits (RTL width)")
    for b_ in bands:
        ax.text(b_ * (0.93 if b_ == bands[-1] else 1.07), int(proj["trispectrum"][b_]["memory_bits"]) * 0.62,
                f"{_n(int(proj['trispectrum'][b_]['points']))} pts", fontsize=4.5, color=INK, ha="right" if b_ == bands[-1] else "left")
    cap = m["ecp5_dp16kd_available"] * 18432
    ax.axhline(cap, color=INK2, lw=0.8, ls=":")
    ax.text(16.5, cap * 1.3, f"LFE5U-85F block RAM: {m['ecp5_dp16kd_available']} x 18 kbit", fontsize=4.7, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(bands)
    ax.set_xticklabels([str(b_) for b_ in bands])
    labels(ax, "band B (bins of 512)", "bits")
    legend(ax, loc="upper left", fs=4.6)
    # (c) cycles per frame
    card(D, 51.0, 2.0, 48.0, 57.0, "(c)", "Clock cycles per frame", "points x cycles per point + window stage", plot=False)
    ax = D.inset(60.0, 9.0, 37.0, 38.0)
    xb = np.arange(len(bands))
    tri = [float(proj["trispectrum"][b_]["cycles_per_frame"]) for b_ in bands]
    bis = [float(proj["bispectrum"][b_]["cycles_per_frame"]) for b_ in bands]
    ax.bar(xb - 0.19, bis, 0.36, color=tint(ORDER[3], 0.35), edgecolor=ORDER[3], lw=0.8, label="bispectrum engine")
    ax.bar(xb + 0.19, tri, 0.36, color=tint(ORDER[4], 0.55), edgecolor=ORDER[4], lw=0.8, hatch="////", label="trispectrum engine (projected)")
    for i, b_ in enumerate(bands):
        basis = proj["bispectrum"][b_]["basis"]
        if basis == "measured":
            ax.text(i - 0.19, bis[i] * 1.25, "measured", fontsize=4.4, color=INK, ha="center", rotation=90, va="bottom")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([str(b_) for b_ in bands])
    labels(ax, "band B (bins of 512)", "cycles per 512-sample frame")
    legend(ax, loc="upper left", fs=4.6)
    # (d) throughput
    card(D, 100.5, 2.0, 48.0, 57.0, "(d)", "EEG channels one engine serves", f"at {m['fmax_mhz']:.1f} MHz (the bispectrum engine's routed Fmax), hop 256, "
         "fs = 256 Hz", plot=False)
    ax = D.inset(110.0, 9.0, 36.0, 38.0)
    for eng, col, mk, ls in (("bispectrum", ORDER[3], "s", "-"), ("trispectrum", ORDER[4], "^", "--")):
        ys = [float(proj[eng][b_]["eeg_channels_at_256hz"]) for b_ in bands]
        ax.plot(bands, ys, ls, color=col, marker=mk, ms=3.4, lw=1.1,
                label="trispectrum engine (projected)" if eng == "trispectrum" else f"bispectrum engine (measured at B = {m['max_bin']}, scaled elsewhere)",
                mfc="#ffffff" if ls == "--" else col)
        for b_, y_ in zip(bands, ys):
            if eng == "trispectrum":
                ax.text(b_ * 1.08, y_, _n(y_), fontsize=4.6, color=INK, va="center")
    ax.axhline(64, color=MUTED, lw=0.7, ls=":")
    ax.text(17, 70, "64 channels", fontsize=4.6, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(bands)
    ax.set_xticklabels([str(b_) for b_ in bands])
    labels(ax, "band B (bins of 512; 0.5 Hz each at 256 Hz)", "channels")
    legend(ax, loc="lower left", fs=4.6)
    D.save(FIGS / "fig44_trispectrum_engine")


def PROJ_POINT(m) -> float:
    return 1.5 * m["cycles_per_point"]


# ---------------------------------------------------------------------------------------------------------------
# fig45: the synthetic data set
# ---------------------------------------------------------------------------------------------------------------
def fig45_dataset():
    rec = _records()
    man = _manifest()
    W, H = 150, 130
    D = Diagram(W, H, "The synthetic data set (data/synthetic): 14 records with a known answer, references and golden outputs",
                subtitle="Each record: 16 384 samples, six decimals; its ground truth by construction is in manifest.json.  References: floating point at 512- "
                         "and 64-point segments, three windows; goldens: integer registers of the bit-accurate models at WL = 12.")
    names = [r_.name for r_ in SY.RECORDS]
    tags = {"qpc_coupled": "bispectrum peak (104, 32)", "qpc_uncoupled": "no coupling", "cpc_coupled": "trispectrum peak (56, 40, 20)",
            "cpc_uncoupled": "no coupling", "eeg_coupled": "bispectrum peak (20, 20)", "eeg_cubic": "trispectrum peak (20, 20, 20)",
            "eog_like": "linear: B and T in closed form", "emg_like": "linear: B = 0, T closed form", "cubic_nonlinear": "non-linear, symmetric",
            "pink": "Gaussian: B = T = 0", "iid_gaussian": "c3 = 0, c4 = 0", "iid_laplace": "c3 = 0, c4 = 3 sigma^4",
            "iid_uniform": "c3 = 0, c4 = -1.2 sigma^4", "iid_exponential": "c3 = 2 sigma^3, c4 = 6 sigma^4"}
    # (a) the records
    card(D, 1.5, 47.0, 72.0, 75.0, "(a)", "The records", "first 256 samples of each; ground truth on the right", plot=False)
    for i, nm in enumerate(names):
        col_ = i // 7
        row = i % 7
        x0 = 4.0 + col_ * 35.0
        y0 = 110.0 - row * 9.2
        ax = D.inset(x0, y0 - 6.0, 15.0, 5.6, grid=False)
        x = rec[nm][:256]
        col = ORDER[4] if ("cpc" in nm or "cubic" in nm or nm == "emg_like") else (ORDER[3] if ("qpc" in nm or nm in ("eeg_coupled", "eog_like")) else INK2)
        ax.plot(np.arange(256), x, color=col, lw=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        fs = man["records"][nm]["fs_hz"]
        D.text(x0 + 16.0, y0 - 1.6, nm.replace("_", " "), fs=5.4, ha="left", color=INK, bold=True)
        D.text(x0 + 16.0, y0 - 4.2, tags[nm] + (f", {fs:.0f} Hz" if fs else ""), fs=4.6, ha="left", color=INK2)
    # (b) reference against the closed form
    card(D, 75.5, 47.0, 73.0, 75.0, "(b)", "References against the closed forms", "linear and i.i.d. records, Hann window; |estimate| against |closed form|",
         plot=False)
    rows = list(csv.DictReader(open(SYN / "trispectrum_reference.csv")))
    brows = list(csv.DictReader(open(SYN / "bispectrum_reference.csv")))
    ax = D.inset(84.0, 55.0, 58.0, 52.0)
    allv = []
    for seg, mk, al in (("512", "o", 0.3), ("64", "o", 0.85)):
        for kind, rr, col in (("trispectrum", rows, ORDER[4]), ("bispectrum", brows, ORDER[3])):
            e, t = [], []
            for r_ in rr:
                if r_["segment"] == seg and r_["window"] == "hann" and r_["theory_re"] != "" and r_["record"] in ("eog_like", "emg_like", "iid_laplace",
                                                                                                                   "iid_exponential", "iid_uniform"):
                    th = abs(complex(float(r_["theory_re"]), float(r_["theory_im"])))
                    if th > 0:
                        e.append(float(r_["t_abs" if kind == "trispectrum" else "b_abs"]))
                        t.append(th)
            ax.plot(t, e, mk, color=col, ms=2.6 if seg == "64" else 1.5, alpha=al, mew=0, label=f"{kind}, {seg}-point segments")
            allv += e + t
    lo, hi = 10.0 ** np.floor(np.log10(min(allv))), 10.0 ** np.ceil(np.log10(max(allv)))
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    labels(ax, "|closed form|", "|reference estimate|")
    legend(ax, loc="upper left", fs=4.8)
    # (c) coupling ground truth in the reference values
    card(D, 1.5, 2.0, 72.0, 42.0, "(c)", "Coherence at the designed points", "Hann window, 512-point segments, hop 256 (references as stored)", plot=False)
    ax = D.inset(10.0, 9.5, 60.0, 23.0)
    bco = {r_["record"]: float(r_["bicoherence"]) for r_ in brows if r_["segment"] == "512" and r_["window"] == "hann" and (r_["f1"], r_["f2"]) == ("104", "32")}
    bce = {r_["record"]: float(r_["bicoherence"]) for r_ in brows if r_["segment"] == "512" and r_["window"] == "hann" and (r_["f1"], r_["f2"]) == ("20", "20")}
    tco = {r_["record"]: float(r_["tricoherence"]) for r_ in rows if r_["segment"] == "512" and r_["window"] == "hann" and (r_["k1"], r_["k2"], r_["k3"]) == ("56", "40", "20")}
    tce = {r_["record"]: float(r_["tricoherence"]) for r_ in rows if r_["segment"] == "512" and r_["window"] == "hann" and (r_["k1"], r_["k2"], r_["k3"]) == ("20", "20", "20")}
    show = ["qpc_coupled", "qpc_uncoupled", "cpc_coupled", "cpc_uncoupled", "eeg_coupled", "eeg_cubic", "pink"]
    xb = np.arange(len(show))
    for k, (vals, col, lab, hatch) in enumerate(((bco, ORDER[3], "bicoherence (104, 32)", None), (bce, BLUE, "bicoherence (20, 20)", "...."),
                                                 (tco, ORDER[4], "tricoherence (56, 40, 20)", "////"), (tce, ORANGE, "tricoherence (20, 20, 20)", "xxxx"))):
        ax.bar(xb + (k - 1.5) * 0.2, [vals[s_] for s_ in show], 0.18, color=tint(col, 0.4), edgecolor=col, lw=0.7, hatch=hatch, label=lab)
    ax.set_xticks(xb)
    ax.set_xticklabels([s_.replace("_", "\n") for s_ in show], fontsize=4.8)
    ax.set_ylim(0, 1.05)
    labels(ax, None, "coherence")
    legend(ax, loc="upper right", fs=4.4, ncols=2)
    # (d) the files
    card(D, 75.5, 2.0, 73.0, 42.0, "(d)", "Files", "data/synthetic; SHA-256 in manifest.json; regenerate: python python/scripts/gen_synthetic.py", plot=False)
    files = man["files"]
    sizes = {f_: (SYN / f_).stat().st_size for f_ in files}
    desc = {"records.csv": "14 records x 16 384 samples, six decimals",
            "bispectrum_reference.csv": "B, bicoherence, closed form; 2 segment lengths x 3 windows",
            "trispectrum_reference.csv": "T, tricoherence, closed form; 2 segment lengths x 3 windows",
            "bispectrum_golden_wl12.csv": "integer B registers, WL 12, Hann (bispectrum_fixed)",
            "trispectrum_golden_wl12.csv": "integer M4 and pair registers, WL 12, Hann, wide"}
    for i, f_ in enumerate(["records.csv", "bispectrum_reference.csv", "trispectrum_reference.csv", "bispectrum_golden_wl12.csv",
                            "trispectrum_golden_wl12.csv"]):
        yy = 33.0 - i * 5.6
        D.text(78.0, yy, f_, fs=5.4, ha="left", color=INK, mono=True)
        D.text(110.0, yy, f"{sizes[f_] / 1024:.0f} kB", fs=5.2, ha="right", color=INK2)
        D.text(112.0, yy, desc[f_], fs=4.8, ha="left", color=INK2)
    D.save(FIGS / "fig45_synthetic_dataset")


SHEETS = {"fig38": fig38_family, "fig39": fig39_domains, "fig40": fig40_coupling, "fig41": fig41_closed_forms, "fig42": fig42_atlas,
          "fig43": fig43_wordlength, "fig44": fig44_engine, "fig45": fig45_dataset}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", help="comma-separated sheets, e.g. fig40,fig42")
    a = ap.parse_args(argv)
    for name in (a.only.split(",") if a.only else SHEETS):
        SHEETS[name]()
        print(f"wrote docs/figures/{name}_*")


if __name__ == "__main__":  # no SystemExit: make_readme_panels.py runs this file and goes on afterwards
    main()
