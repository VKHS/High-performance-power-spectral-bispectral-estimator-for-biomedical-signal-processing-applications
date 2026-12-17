"""Higher-order-spectra experiments (bispectrum and trispectrum, model on synthetic signals) -> ``results/hos_*.csv``.

    python python/scripts/run_hos_experiments.py            # all experiments (a few minutes)
    python python/scripts/run_hos_experiments.py --only sqnr,coupling

* ``hos_domain_counts.csv``    independent points of the PSD, the bispectrum and the trispectrum against the FFT size
* ``hos_iid_levels.csv``       flat levels of i.i.d. noise against the third and fourth cumulants
* ``hos_resolution.csv``       error against the closed-form spectra of linear processes, against the segment length
* ``hos_coupling.csv``         bicoherence / tricoherence at the coupling point against the number of segments
* ``hos_sqnr_vs_wordlength.csv``  bit-accurate bispectrum and trispectrum against floating point, word lengths 10-18
* ``hos_engine_projection.csv``  a trispectrum engine in the style of the RTL bispectrum engine: points, memory, cycles
  (projected from the measured cycles and Fmax of the bispectrum engine in ``results/hw_*.csv``)

Everything is this repository's model on synthetic signals; nothing comes from the paper.  ``results/hos_provenance.json``
records the versions, the parameters and the SHA-256 of every file written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time

import numpy as np
import scipy

from _common import RESULTS, ROOT
from btpsd import bispectrum as B
from btpsd import signals as sg
from btpsd import trispectrum as T
from btpsd.metrics import snr_complex_db, sqnr_db
from btpsd.reference import get_window

LONG = 512 * 80  # samples of the long records (levels, resolution)
WLS = (10, 12, 14, 16, 18)
SEGS = (4, 8, 16, 32, 64, 128)  # numbers of segments of the coupling experiment
NSEEDS = 10
RES_L = (32, 64, 128, 256, 512)
BANDS = (16, 32, 64, 128)
PROJ_WL = 12
PROJ_FRAMES = 64  # frames per record of the projection (accumulator width)
PROJ_CYCLES_PER_POINT_FACTOR = 1.5  # three complex products per point instead of two (projection assumption)
OUT = RESULTS  # where the files go (the tests point it at a temporary folder); the hardware results are read from RESULTS


def write(name: str, header: list[str], rows: list[list]) -> None:
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote results/{name} ({len(rows)} rows)")


def r(v: float, n: int = 4):
    return float(f"{v:.{n}g}")


# ---------------------------------------------------------------------------------------------------------------
def exp_domain_counts():
    rows = []
    for n in (8, 16, 32, 64, 128, 256, 512, 1024):
        ti, to = T.inner_count(n), T.orbit_count(n)
        rows.append([n, n // 2 + 1, T.bispectrum_inner_count(n), T.bispectrum_orbit_count(n), ti, to, to - ti])
    write("hos_domain_counts.csv", ["n", "psd_points", "bispectrum_inner", "bispectrum_all", "trispectrum_inner",
                                    "trispectrum_all", "trispectrum_outer"], rows)


def _bis_domain(F, s3, nfft, f_max):
    pts = np.array([(a, b) for a in range(1, f_max) for b in range(1, a + 1)])
    X1, X2, X3 = F[:, pts[:, 0]], F[:, pts[:, 1]], F[:, (pts[:, 0] + pts[:, 1]) % nfft]
    return pts, np.mean(X1 * X2 * np.conj(X3), axis=0) / s3


def exp_iid_levels():
    rows = []
    for d in ("gaussian", "laplace", "uniform", "exponential"):
        x = sg.iid(LONG, d, seed=5, sigma=0.12)
        c = x - x.mean()
        s = c.std()
        F, _, s4 = T.segment_dfts(x, 64, 32, "hann")
        s3 = float(np.sum(get_window("hann", 64) ** 3))
        _, b = _bis_domain(F, s3, 64, 16)
        pts = T.inner_domain(64, 16)
        pts = pts[(pts[:, 1] > 0)]
        t = T.cumulant_terms(F, pts)["cum"] / s4
        rows.append([d, 0.12, sg.SKEWNESS[d], sg.KURTOSIS[d], r(np.mean(c**3) / s**3), r(np.mean(c**4) / s**4 - 3),
                     r(np.mean(b.real) / 0.12**3), r(np.std(b.real) / 0.12**3), r(np.mean(t.real) / 0.12**4), r(np.std(t.real) / 0.12**4),
                     len(b), len(t)])
    write("hos_iid_levels.csv", ["dist", "sigma", "skewness_theory", "kurtosis_theory", "skewness_record", "kurtosis_record",
                                 "bispectrum_level_over_sigma3", "bispectrum_spread_over_sigma3", "trispectrum_level_over_sigma4",
                                 "trispectrum_spread_over_sigma4", "bispectrum_points", "trispectrum_points"], rows)


def _nmse(est, th):
    return float(np.sum(np.abs(est - th) ** 2) / np.sum(np.abs(th) ** 2))


RESOLUTION_HEADER = ["record", "order", "segment", "segments", "points", "nmse_vs_theory", "correlation"]


def resolution_rows(names=("eog_like", "emg_like"), lengths=RES_L) -> list[list]:
    rows = []
    gens = {"eog_like": sg.eog_like, "emg_like": sg.emg_like}
    c3 = {"eog_like": 2.0 * 0.1**3, "emg_like": 0.0}
    c4 = {"eog_like": 6.0 * 0.1**4, "emg_like": 3.0 * 0.1**4}
    for name in names:
        x, (b, a) = gens[name](LONG, seed=3)
        for Lg in lengths:
            fm = Lg // 4
            F, _, s4 = T.segment_dfts(x, Lg, Lg // 2, "hann")
            K = F.shape[0]
            if c3[name]:
                s3 = float(np.sum(get_window("hann", Lg) ** 3))
                pb, bb = _bis_domain(F, s3, Lg, fm)
                th = B.bispectrum_linear(b, a, c3[name], pb[:, 0], pb[:, 1], Lg)
                rows.append([name, 3, Lg, K, len(pb), r(_nmse(bb, th)), r(float(np.real(np.vdot(th, bb)) / np.linalg.norm(th) / np.linalg.norm(bb)))])
            pts = T.inner_domain(Lg, fm)
            pts = pts[pts[:, 1] > 0]
            t = T.cumulant_terms(F, pts)["cum"] / s4
            th = T.trispectrum_linear(b, a, c4[name], pts, Lg)
            rows.append([name, 4, Lg, K, len(pts), r(_nmse(t, th)), r(float(np.real(np.vdot(th, t)) / np.linalg.norm(th) / np.linalg.norm(t)))])
    return rows


def exp_resolution():
    write("hos_resolution.csv", RESOLUTION_HEADER, resolution_rows())


def _coherence_at(x, order, pt, L=512):
    F, _, _ = T.segment_dfts(x, L, L, "hann")
    if order == 3:
        f1, f2 = pt
        X1, X2, X3 = F[:, f1], F[:, f2], F[:, (f1 + f2) % L]
        num = np.abs(np.sum(X1 * X2 * np.conj(X3))) ** 2
        return float(num / (np.sum(np.abs(X1 * X2) ** 2) * np.sum(np.abs(X3) ** 2)))
    t = T.cumulant_terms(F, np.array([pt]))
    return float(np.abs(t["m4"][0]) ** 2 / (np.real(t["n123"][0]) * np.real(t["n4"][0])))


def exp_coupling():
    cases = [("qpc_coupled", 3, (104, 32), lambda n, s: sg.qpc(n, coupled=True, seed=s)[0]),
             ("qpc_uncoupled", 3, (104, 32), lambda n, s: sg.qpc(n, coupled=False, seed=s)[0]),
             ("cpc_coupled", 4, (56, 40, 20), lambda n, s: sg.cpc(n, coupled=True, seed=s)[0]),
             ("cpc_uncoupled", 4, (56, 40, 20), lambda n, s: sg.cpc(n, coupled=False, seed=s)[0]),
             ("eeg_coupled", 3, (20, 20), lambda n, s: sg.eeg_coupled(n, seed=s)),
             ("eeg_cubic", 4, (20, 20, 20), lambda n, s: sg.eeg_cubic(n, seed=s))]
    rows = []
    for name, order, pt, gen in cases:
        for K in SEGS:
            v = np.array([_coherence_at(gen(512 * K, s), order, pt) for s in range(NSEEDS)])
            rows.append([name, order, "-".join(map(str, pt)), K, r(v.mean()), r(v.std()), r(np.min(v)), r(np.max(v))])
    write("hos_coupling.csv", ["record", "order", "point", "segments", "mean", "std", "min", "max"], rows)


def _sqnr_signals():
    n = 512 * 32
    return {"qpc_coupled": sg.qpc(n, coupled=True, seed=0)[0], "cpc_coupled": sg.cpc(n, coupled=True, seed=0)[0],
            "eeg_coupled": sg.eeg_coupled(n, seed=0), "eeg_cubic": sg.eeg_cubic(n, seed=0),
            "emg_like": sg.scale_peak(sg.emg_like(n, seed=0)[0]), "pink": sg.pink(n, seed=0)}


SQNR_HEADER = ["signal", "estimator", "wl", "snr_complex_db", "sqnr_magnitude_db", "widest_register_bits"]


def sqnr_rows(names=None, wls=WLS) -> list[list]:
    rows = []
    pts = T.inner_domain(512, 64)
    for name, x in _sqnr_signals().items():
        if names is not None and name not in names:
            continue
        refb = B.bispectrum_direct(x, L=512, hop=256, nfft=512, max_bin=128, window="hann")
        _, reft = T.trispectrum_direct(x, pts=pts, L=512, hop=256, window="hann")
        for wl in wls:
            re, im, S, sh = B.bispectrum_fixed(x, B.BispecConfig(wl=wl, window="hann"))
            hw = B.bispectrum_hw_to_float(re, im, wl, S, sh)
            bits = max(int(np.abs(re).max()).bit_length(), int(np.abs(im).max()).bit_length()) + 1 + sh
            rows.append([name, "bispectrum", wl, r(snr_complex_db(refb, hw)), r(sqnr_db(np.abs(refb), np.abs(hw))), bits])
            for inter in ("narrow", "wide"):
                res = T.trispectrum_fixed(x, pts, T.TrispecConfig(wl=wl, window="hann", intermediate=inter))
                hwt = T.trispectrum_fixed_to_float(res, "hann")
                rows.append([name, f"trispectrum_{inter}", wl, r(snr_complex_db(reft, hwt)), r(sqnr_db(np.abs(reft), np.abs(hwt))),
                             res["bits"]])
    return rows


def exp_sqnr():
    write("hos_sqnr_vs_wordlength.csv", SQNR_HEADER, sqnr_rows())


def _measured_bispectrum_engine() -> dict:
    """Cycles per point and per bin of the RTL bispectrum engine (Icarus run) and its routed Fmax (nextpnr, ECP5)."""
    cyc = [row for row in csv.DictReader(open(RESULTS / "hw_cycles.csv")) if row["tag"] == "bsp_wl12_hann_r1" and row["unit"] == "engine"]
    frames = int(cyc[0]["frames"])
    vh = (ROOT / "sim" / "vectors" / "bsp_wl12.vh").read_text()
    maxb = int(vh.split("BSP_MAX_BIN")[1].split()[0])
    st = {row["state"]: int(row["cycles"]) for row in cyc}
    per_point = sum(st[k] for k in ("T_A", "T_B", "T_C", "T_D")) / (frames * maxb * maxb)
    per_bin = sum(st[k] for k in ("W_A", "W_B", "W_C", "W_F")) / (frames * 2 * maxb)
    pnr = [row for row in csv.DictReader(open(RESULTS / "hw_pnr_ecp5.csv")) if row["tag"].startswith("ecp5_bspeng_wl12")]
    fmax = float(pnr[0]["fmax_mhz"])
    rep = json.loads((RESULTS / "hw" / "ecp5" / f"{pnr[0]['tag']}.report.json").read_text())
    return {"frames": frames, "max_bin": maxb, "cycles_per_point": per_point, "cycles_per_bin": per_bin, "fmax_mhz": fmax,
            "pnr_tag": pnr[0]["tag"], "ecp5_dp16kd_available": int(rep["utilization"]["DP16KD"]["available"])}


def exp_engine_projection():
    m = _measured_bispectrum_engine()
    rows = []
    acc = 3 * PROJ_WL + int(np.ceil(np.log2(PROJ_FRAMES)))  # wide partial products: bound of one accumulator component
    for band in BANDS:
        pts = T.inner_domain(512, band)
        face = int(np.sum(np.abs(pts[:, 1] + pts[:, 2]) <= 2))
        cyc = PROJ_CYCLES_PER_POINT_FACTOR * m["cycles_per_point"] * len(pts) + m["cycles_per_bin"] * 3 * band
        fps = m["fmax_mhz"] * 1e6 / cyc
        mem = len(pts) * 2 * acc
        rows.append(["trispectrum", band, len(pts), face, acc, mem, int(np.ceil(mem / 18432)), r(cyc, 6), r(fps, 5), r(fps * 256, 5),
                     r(fps * 256 / 256.0, 4), "projected"])
        bpts = band * band
        bcyc = m["cycles_per_point"] * bpts + m["cycles_per_bin"] * 2 * band
        bacc = 2 * PROJ_WL + 10
        bfps = m["fmax_mhz"] * 1e6 / bcyc
        rows.append(["bispectrum", band, bpts, 0, bacc, bpts * 2 * bacc, int(np.ceil(bpts * 2 * bacc / 18432)), r(bcyc, 6), r(bfps, 5),
                     r(bfps * 256, 5), r(bfps, 4), "measured" if band == m["max_bin"] else "projected"])
    write("hos_engine_projection.csv", ["engine", "band_bins", "points", "gaussian_face_points", "accumulator_bits", "memory_bits",
                                        "dp16kd_18kbit", "cycles_per_frame", "frames_per_s", "samples_per_s", "eeg_channels_at_256hz",
                                        "basis"], rows)
    return m


EXPERIMENTS = {"domain": exp_domain_counts, "iid": exp_iid_levels, "resolution": exp_resolution, "coupling": exp_coupling,
               "sqnr": exp_sqnr, "engine": exp_engine_projection}


def provenance(anchor: dict | None):
    files = sorted(p.name for p in OUT.glob("hos_*.csv"))
    prov = {"script": "python/scripts/run_hos_experiments.py", "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "date": time.strftime("%Y-%m-%d"),
            "note": "model on synthetic signals; the engine projection uses the measured bispectrum engine of results/hw_*",
            "parameters": {"long_record": LONG, "word_lengths": list(WLS), "segments": list(SEGS), "seeds": NSEEDS,
                           "resolution_segments": list(RES_L), "bands": list(BANDS), "projection_wl": PROJ_WL,
                           "projection_frames": PROJ_FRAMES, "cycles_per_point_factor": PROJ_CYCLES_PER_POINT_FACTOR},
            "bispectrum_engine_measured": anchor,
            "files": {f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files}}
    old = OUT / "hos_provenance.json"
    if anchor is None and old.is_file():
        prov["bispectrum_engine_measured"] = json.loads(old.read_text()).get("bispectrum_engine_measured")
    (OUT / "hos_provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n")
    print(f"  wrote results/hos_provenance.json ({len(files)} files)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", help="comma-separated: " + ",".join(EXPERIMENTS))
    a = ap.parse_args(argv)
    names = a.only.split(",") if a.only else list(EXPERIMENTS)
    anchor = None
    for n in names:
        t0 = time.time()
        out = EXPERIMENTS[n]()
        if n == "engine":
            anchor = out
        print(f"{n}: {time.time() - t0:.1f} s")
    provenance(anchor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
