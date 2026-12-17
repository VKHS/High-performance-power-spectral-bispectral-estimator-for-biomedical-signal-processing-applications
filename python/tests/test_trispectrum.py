"""The trispectrum (``python/btpsd/trispectrum.py``), the higher-order-spectra results (``results/hos_*``), the synthetic
data set (``data/synthetic``) and the documents built from them (``docs/TRISPECTRUM.md``, the README)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "synthetic"
sys.path.insert(0, str(ROOT / "python" / "scripts"))

import make_hos_tables as MT  # noqa: E402
import run_hos_experiments as R  # noqa: E402
from btpsd import bispectrum as B  # noqa: E402
from btpsd import signals as sg  # noqa: E402
from btpsd import synthetic as SY  # noqa: E402
from btpsd import trispectrum as T  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
GUIDE = (ROOT / "docs" / "TRISPECTRUM.md").read_text(encoding="utf-8")


def _rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def _raw_rows(path: Path) -> list[list[str]]:
    with path.open() as f:
        return list(csv.reader(f))


def _grid(n: int) -> np.ndarray:
    return np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)


def _coherence(t: dict) -> np.ndarray:
    return np.abs(t["m4"]) ** 2 / (np.real(t["n123"]) * np.real(t["n4"]))


# ---------------------------------------------------------------------------------------------------------------
# symmetry and principal domain
# ---------------------------------------------------------------------------------------------------------------
def test_the_symmetry_group_has_48_elements_and_is_closed():
    G = T.group_matrices()
    keys = {(A.tobytes(), c) for A, c in G}
    assert len(G) == len(keys) == 48
    assert all(((A1 @ A2).tobytes(), c1 ^ c2) in keys for A1, c1 in G for A2, c2 in G)
    assert sum(c for _, c in G) == 24  # half of the elements conjugate


@pytest.mark.parametrize("n", [8, 12, 16, 20, 24])
def test_burnside_counts_equal_a_brute_force_count_of_the_orbits(n):
    g = _grid(n)
    im, _ = T.symmetry_images(g, n)
    lin = (im[..., 0] * n + im[..., 1]) * n + im[..., 2]
    assert len(np.unique(lin.min(axis=0))) == T.orbit_count(n)
    # the bispectrum: 12 elements, permutations of (k1, k2, -(k1 + k2)) and the sign
    E = np.array([[1, 0], [0, 1], [-1, -1]])
    g2 = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2)
    imgs = [(g2 @ (s * E[list(p[:2])]).T) % n for s in (1, -1) for p in permutations(range(3))]
    lin2 = np.stack([a[:, 0] * n + a[:, 1] for a in imgs])
    assert len(np.unique(lin2.min(axis=0))) == T.bispectrum_orbit_count(n)


@pytest.mark.parametrize("n", [16, 32, 64, 512])
def test_no_orbit_has_two_points_in_the_inner_domain(n):
    u = T.inner_uniqueness(n)
    assert u["points"] == T.inner_count(n) and u["clashes"] == 0


def test_the_inner_domain_is_the_tetrahedron_and_its_counts_are_those_of_the_results():
    pts = T.inner_domain(64)
    k1, k2, k3 = pts.T
    assert np.all((k1 >= k2) & (k2 >= np.abs(k3)) & (k1 + k2 + k3 <= 32))
    assert len(pts) == T.inner_count(64) and len(T.inner_domain(64, 20)) == T.inner_count(64, 20)
    # volume 1/72 (inner) and 1/144 (outer), the boundary terms halving as n doubles
    dev = [abs(T.inner_count(n) / n**3 * 72 - 1) for n in (256, 512, 1024)]
    assert dev[0] > dev[1] > dev[2] and dev[2] < 0.015
    outer = [abs((T.orbit_count(n) - T.inner_count(n)) / n**3 * 144 - 1) for n in (256, 512, 1024)]
    assert outer[0] > outer[1] > outer[2] and outer[2] < 0.005
    row = {r["n"]: r for r in _rows(RESULTS / "hos_domain_counts.csv")}["512"]
    assert (row["psd_points"], row["bispectrum_inner"], row["bispectrum_all"]) == ("257", "16641", "22102")
    assert (row["trispectrum_inner"], row["trispectrum_all"], row["trispectrum_outer"]) == ("1908168", "2845697", "937529")


def test_the_estimate_has_the_48_symmetries():
    rng = np.random.default_rng(3)
    F, _, _ = T.segment_dfts(rng.standard_normal(32 * 40) ** 3, 32, 32, "hann")
    p = np.array([[7, 4, -2]])
    im, conj = T.symmetry_images(p, 32)
    base = T.cumulant_terms(F, p)["cum"][0]
    vals = T.cumulant_terms(F, im[:, 0, :])["cum"]
    assert np.max(np.abs(vals - np.where(conj, np.conj(base), base))) <= 1e-12 * abs(base)


def test_a_cubic_coupling_appears_at_exactly_its_48_images():
    n = 32
    x, b = sg.cpc(512 * 32, bins=(80, 48, 16), coupled=True, seed=0)  # (5, 3, 1) and 9 at 32 points: no triad among them
    g = _grid(n)
    s = np.where(g > n // 2, g - n, g)

    def near(a):
        return np.abs(((a + n // 2) % n) - n // 2) <= 1

    gauss = near(s[:, 0] + s[:, 1]) | near(s[:, 0] + s[:, 2]) | near(s[:, 1] + s[:, 2])
    t2 = _coherence(T.cumulant_terms(T.segment_dfts(x, n, n, "rect")[0], g))
    imgs, _ = T.symmetry_images(np.array([5, 3, 1]), n)
    assert {tuple(v) for v in g[(t2 > 0.5) & ~gauss]} == {tuple(v) for v in imgs} and len({tuple(v) for v in imgs}) == 48
    assert t2[(t2 <= 0.5) & ~gauss].max() < 0.1
    x0, _ = sg.cpc(512 * 32, bins=(80, 48, 16), coupled=False, seed=0)
    assert _coherence(T.cumulant_terms(T.segment_dfts(x0, n, n, "rect")[0], g))[~gauss].max() < 0.5


# ---------------------------------------------------------------------------------------------------------------
# theory: Gaussian, i.i.d. and linear processes, phase coupling
# ---------------------------------------------------------------------------------------------------------------
def test_iid_laws_have_the_moments_their_levels_are_compared_with():
    for d in ("gaussian", "laplace", "uniform", "exponential"):
        x = sg.iid(400_000, d, seed=11, sigma=0.12)
        c = x - x.mean()
        assert abs(c.std() - 0.12) < 0.002, d
        assert abs(np.mean(c**3) / c.std() ** 3 - sg.SKEWNESS[d]) < 0.1, d
        assert abs(np.mean(c**4) / c.std() ** 4 - 3 - sg.KURTOSIS[d]) < 0.1 * max(1.0, sg.KURTOSIS[d]), d


def test_iid_levels_are_skewness_and_excess_kurtosis():
    for r in _rows(RESULTS / "hos_iid_levels.csv"):
        sk, ku = float(r["skewness_record"]), float(r["kurtosis_record"])
        assert abs(float(r["bispectrum_level_over_sigma3"]) - sk) <= 0.1 * max(1.0, abs(sk)), r["dist"]
        assert abs(float(r["trispectrum_level_over_sigma4"]) - ku) <= 0.1 * max(1.0, abs(ku)), r["dist"]


def test_the_direct_and_the_indirect_estimator_meet_the_closed_form_of_a_linear_process():
    rng = np.random.default_rng(1)
    b = np.array([1.0, 0.5, -0.3])
    x = np.convolve(rng.laplace(0, 0.1 / np.sqrt(2), 64 * 800), b)[: 64 * 800]  # MA(2), Laplacian, c4 = 3 sigma^4
    pts = T.inner_domain(32, 9)
    pts = pts[pts[:, 1] > 0]
    th = T.trispectrum_linear(b, [1.0], 3 * 0.1**4, pts, 32)

    def nmse(v):
        return float(np.sum(np.abs(v - th) ** 2) / np.sum(np.abs(th) ** 2))

    assert nmse(T.trispectrum_indirect(x, pts, maxlag=2, L=64, hop=64, nfft=32, lag_window="rect")) < 0.05
    assert nmse(T.trispectrum_direct(x, pts=pts, L=32, hop=16, window="hann")[1]) < 0.15


def test_the_bispectrum_of_a_linear_process_meets_its_closed_form():
    from btpsd.reference import get_window

    rng = np.random.default_rng(2)
    b = np.array([1.0, 0.5, -0.3])
    x = np.convolve(rng.exponential(0.1, 64 * 800) - 0.1, b)[: 64 * 800]  # MA(2), centred exponential, c3 = 2 sigma^3
    F, _, _ = T.segment_dfts(x, 32, 16, "hann")
    f1, f2 = np.array([(i, j) for i in range(1, 9) for j in range(1, i + 1)]).T
    est = np.mean(F[:, f1] * F[:, f2] * np.conj(F[:, f1 + f2]), axis=0) / float(np.sum(get_window("hann", 32) ** 3))
    th = B.bispectrum_linear(b, [1.0], 2 * 0.1**3, f1, f2, 32)
    assert float(np.sum(np.abs(est - th) ** 2) / np.sum(np.abs(th) ** 2)) < 0.05
    assert np.allclose(B.bispectrum_linear([1.0], [1.0], 2e-3, f1, f2, 32), 2e-3)  # i.i.d.: flat at c3


def test_finer_resolution_costs_the_trispectrum_variance():
    rows = _rows(RESULTS / "hos_resolution.csv")
    for rec in ("eog_like", "emg_like"):
        tri = [float(r["nmse_vs_theory"]) for r in rows if r["record"] == rec and r["order"] == "4"]
        assert tri == sorted(tri) and tri[-1] > 100 * tri[0], rec
    eog = {(r["order"], r["segment"]): float(r["nmse_vs_theory"]) for r in rows if r["record"] == "eog_like"}
    assert eog[("3", "64")] <= 0.15 and eog[("4", "64")] <= 0.5 and eog[("4", "512")] > 10


def test_the_coupling_of_sheet_fig39_appears_at_its_48_images_on_the_whole_cube():
    import make_hos_figures as MF

    s, t2, imgs, _, k, rest = MF.cube_images()
    found = {tuple(int(round(v)) for v in p * 64) for p in s}
    assert k == (6, 5, 2) and found == {tuple(int(round(v)) for v in p * 64) for p in imgs} and len(found) == 48
    assert np.all(t2 > 0.5) and rest <= 0.06
    assert f"exactly its 48 images (tricoherence above 0.5; {rest:.2f} at most anywhere else)" in GUIDE.replace("\n", " ")


def test_cubic_coupling_is_seen_by_the_tricoherence_and_not_by_the_bicoherence():
    rec = SY.read_records(DATA)
    pt = np.array([[56, 40, 20]])
    on = _coherence(T.cumulant_terms(T.segment_dfts(rec["cpc_coupled"], 512, 512, "hann")[0], pt))[0]
    off = _coherence(T.cumulant_terms(T.segment_dfts(rec["cpc_uncoupled"], 512, 512, "hann")[0], pt))[0]
    assert on > 0.99 and off < 0.2
    bc = B.bicoherence(rec["cpc_coupled"], L=512, hop=512, nfft=512)
    bu = B.bicoherence(rec["cpc_uncoupled"], L=512, hop=512, nfft=512)
    assert f"{np.nanmax(bc):.2f}" == f"{np.nanmax(bu):.2f}" == "0.25"  # the README's number: no peak in either
    assert B.bicoherence(rec["qpc_coupled"], L=512, hop=512, nfft=512)[104, 32] > 0.99


def test_the_cubic_coupling_record_locks_no_phase_at_second_order():
    _, b = sg.cpc(512, coupled=True, seed=0)
    tones = set(b)
    for u in tones:  # no tone at the sum or difference of two others
        for v in tones - {u}:
            assert not {u + v, abs(u - v)} & (tones - {u, v}), (u, v)
    assert {2 * u for u in tones} & tones == {40}  # the one frequency triad, 20 + 20 = 40, has independent phases
    for coupled in (True, False):
        x, _ = sg.cpc(512 * 64, coupled=coupled, seed=4)
        assert B.bicoherence(x, L=512, hop=512, nfft=512)[20, 20] < 0.2


# ---------------------------------------------------------------------------------------------------------------
# the bit-accurate model
# ---------------------------------------------------------------------------------------------------------------
def test_the_fixed_point_trispectrum_is_scaled_like_the_floating_point_one():
    from btpsd.metrics import snr_complex_db

    x = SY.read_records(DATA)["cpc_coupled"]
    pts = np.array(SY.T_POINTS[512])
    _, ref = T.trispectrum_direct(x, pts=pts, L=512, hop=256, window="hann")
    q = {}
    for inter in ("wide", "narrow"):
        res = T.trispectrum_fixed(x, pts, T.TrispecConfig(wl=16, intermediate=inter))
        assert res["S"] == 63 and res["shift"] == 6 and res["m4"][0].dtype == np.int64
        q[inter] = snr_complex_db(ref, T.trispectrum_fixed_to_float(res, "hann"))
    assert q["wide"] > 50 and q["narrow"] < q["wide"] - 20


def test_wide_partial_products_are_never_worse_and_narrow_ones_fail():
    rows = _rows(RESULTS / "hos_sqnr_vs_wordlength.csv")
    v = {(r["signal"], r["estimator"], int(r["wl"])): float(r["snr_complex_db"]) for r in rows}
    bits = {(r["signal"], r["estimator"], int(r["wl"])): int(r["widest_register_bits"]) for r in rows}
    for (sig, est, wl), q in v.items():
        if est == "trispectrum_wide":
            assert q >= v[(sig, "trispectrum_narrow", wl)], (sig, wl)
            assert bits[(sig, est, wl)] <= 3 * wl + 7, (sig, wl)  # 3 (wl - 1) + complex growth + log2(63) + sign
    four = ("qpc_coupled", "cpc_coupled", "eeg_coupled", "eeg_cubic")
    assert min(v[(s, "trispectrum_wide", 12)] for s in four) >= 40
    assert max(v[(s, "trispectrum_narrow", 12)] for s in four) < 5
    assert all(v[(s, "trispectrum_wide", 16)] > 40 for s in four + ("emg_like", "pink"))
    proj = {r["band_bins"]: r for r in _rows(RESULTS / "hos_engine_projection.csv") if r["engine"] == "trispectrum"}
    assert max(bits[(s, "trispectrum_wide", 12)] for s in four) <= int(proj["32"]["accumulator_bits"]) == 42


def test_the_ceiling_of_the_wide_datapath_is_the_rotation_tolerance_of_the_fft():
    from btpsd.metrics import snr_complex_db

    rows = _rows(RESULTS / "hos_sqnr_vs_wordlength.csv")
    top = [float(r["snr_complex_db"]) for r in rows if r["estimator"] == "trispectrum_wide" and r["wl"] in ("16", "18")
           and r["signal"] in ("qpc_coupled", "cpc_coupled", "eeg_coupled", "eeg_cubic")]
    text = GUIDE.replace("\n", " ")
    assert f"level off between {int(np.floor(min(top)))} and {int(np.ceil(max(top)))} dB from WL = 16 on" in text
    x = sg.cpc(512 * 32, coupled=True, seed=0)[0]
    pts = T.inner_domain(512, 64)
    _, ref = T.trispectrum_direct(x, pts=pts, L=512, hop=256, window="hann")
    q = [snr_complex_db(ref, T.trispectrum_fixed_to_float(T.trispectrum_fixed(x, pts, T.TrispecConfig(wl=18, rom_tol=tol)), "hann"))
         for tol in (T.PAPER_TOL, 0.001)]
    assert q[1] > q[0] + 5
    assert f"reaches {q[1]:.1f} dB at WL = 18 instead of {q[0]:.1f} dB" in text


def test_the_golden_registers_are_the_model_bit_for_bit():
    x = SY.read_records(DATA)["cpc_coupled"]
    gb, gt = SY.goldens(x)
    rows = [r for r in _raw_rows(DATA / "trispectrum_golden_wl12.csv")[1:] if r[0] == "cpc_coupled"]
    assert len(rows) == len(SY.T_POINTS[512])
    for i, (r, p) in enumerate(zip(rows, SY.T_POINTS[512])):
        assert tuple(map(int, r[1:4])) == p
        assert [int(v) for v in r[4:]] == [int(gt[k][j][i]) for k in ("m4", "m12", "m34", "m13", "m24", "m14", "m23") for j in (0, 1)]
    brows = [r for r in _raw_rows(DATA / "bispectrum_golden_wl12.csv")[1:] if r[0] == "cpc_coupled"]
    assert [(int(r[3]), int(r[4])) for r in brows] == list(zip(map(int, gb["B_re"]), map(int, gb["B_im"])))


# ---------------------------------------------------------------------------------------------------------------
# results/hos_*: recomputed
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["domain", "iid", "coupling", "engine"])
def test_the_quick_experiments_reproduce_their_files(name, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "OUT", tmp_path)
    R.EXPERIMENTS[name]()
    (f,) = tmp_path.glob("hos_*.csv")
    assert f.read_bytes() == (RESULTS / f.name).read_bytes()


def test_the_resolution_rows_of_short_segments_are_reproduced():
    stored = _raw_rows(RESULTS / "hos_resolution.csv")
    assert stored[0] == R.RESOLUTION_HEADER
    fresh = [[str(v) for v in row] for row in R.resolution_rows(lengths=(32, 64, 128))]
    assert fresh == [r for r in stored[1:] if int(r[2]) <= 128]


def test_the_word_length_rows_of_one_signal_are_reproduced():
    stored = _raw_rows(RESULTS / "hos_sqnr_vs_wordlength.csv")
    assert stored[0] == R.SQNR_HEADER
    fresh = [[str(v) for v in row] for row in R.sqnr_rows(names=("cpc_coupled",), wls=(12, 16))]
    assert fresh == [r for r in stored[1:] if r[0] == "cpc_coupled" and r[2] in ("12", "16")]


def test_the_provenance_matches_the_files_and_the_measured_engine():
    prov = json.loads((RESULTS / "hos_provenance.json").read_text())
    files = sorted(p.name for p in RESULTS.glob("hos_*.csv"))
    assert sorted(prov["files"]) == files and len(files) == 6
    for f in files:
        assert prov["files"][f] == hashlib.sha256((RESULTS / f).read_bytes()).hexdigest(), f
    assert prov["bispectrum_engine_measured"] == R._measured_bispectrum_engine()
    p = prov["parameters"]
    assert (p["word_lengths"], p["segments"], p["seeds"], p["bands"]) == (list(R.WLS), list(R.SEGS), R.NSEEDS, list(R.BANDS))
    m = prov["bispectrum_engine_measured"]
    assert (m["cycles_per_point"], m["cycles_per_bin"], m["fmax_mhz"], m["ecp5_dp16kd_available"]) == (4.0, 16.0, 51.48, 208)
    eng = {(r["engine"], r["band_bins"]): r for r in _rows(RESULTS / "hos_engine_projection.csv")}
    assert eng[("bispectrum", str(m["max_bin"]))]["basis"] == "measured"
    assert all(r["basis"] == "projected" for (e, _), r in eng.items() if e == "trispectrum")


# ---------------------------------------------------------------------------------------------------------------
# data/synthetic
# ---------------------------------------------------------------------------------------------------------------
def test_the_synthetic_data_set_is_current():
    assert SY.check_dataset(DATA) == []


def test_the_data_set_manifest_and_readme_describe_every_file_and_record():
    man = json.loads((DATA / "manifest.json").read_text())
    for name, digest in man["files"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    assert sorted(man["records"]) == sorted(r.name for r in SY.RECORDS) and len(man["records"]) == 14
    text = (DATA / "README.md").read_text()
    for name in list(man["files"]) + ["manifest.json"]:
        assert f"`{name}`" in text, name
    for name in man["records"]:
        assert name in text, name
    assert sorted(p.name for p in DATA.iterdir()) == sorted(list(man["files"]) + ["manifest.json", "README.md"])


def test_the_references_meet_the_known_answers():
    rows = _rows(DATA / "trispectrum_reference.csv")

    def level(rec, seg="64"):
        rr = [r for r in rows if r["record"] == rec and r["segment"] == seg and r["window"] == "hann"]
        th = {float(r["theory_re"]) for r in rr}
        return float(np.mean([float(r["t_re"]) for r in rr])), th

    c4 = {d: sg.KURTOSIS[d] * 0.12**4 for d in ("laplace", "uniform", "exponential")}
    for d, c in c4.items():
        est, th = level(f"iid_{d}")
        assert th == {float(f"{c:.9e}")} and abs(est - c) <= 0.15 * abs(c), d
    assert abs(level("iid_gaussian")[0]) < 0.1 * c4["laplace"]
    brows = _rows(DATA / "bispectrum_reference.csv")
    b = [r for r in brows if r["record"] == "iid_exponential" and r["segment"] == "64" and r["window"] == "hann"]
    assert abs(np.mean([float(r["b_re"]) for r in b]) / (2 * 0.12**3) - 1) < 0.1

    def coh(table, rec, pt, col):
        return [float(r[col]) for r in table if r["record"] == rec and r["segment"] == "512"
                and tuple(int(r[k]) for k in (("k1", "k2", "k3") if len(pt) == 3 else ("f1", "f2"))) == pt]

    # 512-sample segments, hop 256: half of them straddle two phase blocks, so a locked point sits below 1
    lock = coh(rows, "cpc_coupled", (56, 40, 20), "tricoherence") + coh(rows, "eeg_cubic", (20, 20, 20), "tricoherence")
    lock += coh(brows, "qpc_coupled", (104, 32), "bicoherence") + coh(brows, "eeg_coupled", (20, 20), "bicoherence")
    free = coh(rows, "cpc_uncoupled", (56, 40, 20), "tricoherence") + coh(brows, "qpc_uncoupled", (104, 32), "bicoherence")
    assert len(lock) == 12 and len(free) == 6
    text = (DATA / "README.md").read_text().replace("\n", " ")
    assert f"come out at {min(lock):.2f} to {max(lock):.2f}, the unlocked ones below {np.ceil(max(free) * 100) / 100:.2f}" in text


# ---------------------------------------------------------------------------------------------------------------
# the documents
# ---------------------------------------------------------------------------------------------------------------
def test_the_tables_and_plots_in_the_documents_are_current():
    tabs, panels = MT.tables(), MT.panels_block()
    for path in MT.FILES:
        text = path.read_text()
        assert MT.apply(text, tabs, panels) == text, path.name
    assert README.count("<!-- hos-panels -->") == 1 and panels in README
    for name in tabs:
        assert f"<!-- hos-table: {name} -->" in GUIDE, name


def _num(v: float) -> str:
    return f"{v:,}".replace(",", " ")


def test_the_numbers_in_the_prose_are_those_of_the_results():
    coup = {(r["record"], r["segments"]): float(r["mean"]) for r in _rows(RESULTS / "hos_coupling.csv")}
    assert f"tricoherence\n   {coup[('cpc_coupled', '128')]:.4f} at the coupled point over 128 segments, " \
           f"{coup[('cpc_uncoupled', '128')]:.4f} with independent phases" in README
    lv = {r["dist"]: r for r in _rows(RESULTS / "hos_iid_levels.csv")}
    lap, uni = lv["laplace"], lv["uniform"]
    assert (f"(levels {float(lap['bispectrum_level_over_sigma3']):.2f} and\n   {float(uni['bispectrum_level_over_sigma3']):.2f} "
            f"of sigma^3) and trispectrum levels of {float(lap['trispectrum_level_over_sigma4']):.2f} and "
            f"{float(uni['trispectrum_level_over_sigma4']):.2f} of sigma^4") in README
    cnt = {r["n"]: r for r in _rows(RESULTS / "hos_domain_counts.csv")}["512"]
    assert (f"holds {_num(int(cnt['trispectrum_inner']))} of the {_num(int(cnt['trispectrum_all']))}\n   independent points "
            f"at N = 512 (the bispectrum has {_num(int(cnt['bispectrum_all']))})") in README
    v = {(r["signal"], r["estimator"], r["wl"]): float(r["snr_complex_db"]) for r in _rows(RESULTS / "hos_sqnr_vs_wordlength.csv")}
    four = ("qpc_coupled", "cpc_coupled", "eeg_coupled", "eeg_cubic")

    def span(est, wl):
        q = [v[(s, est, wl)] for s in four]
        return f"{min(q):.1f} to {max(q):.1f}"

    assert f"leaves {span('trispectrum_narrow', '12')} dB at WL = 12" in README
    assert f"gives {span('trispectrum_wide', '12')} dB" in README
    assert f"At WL = 12 the wide datapath reaches {span('trispectrum_wide', '12')} dB" in GUIDE
    assert f"the narrow one {span('trispectrum_narrow', '12')} dB" in GUIDE
    assert f"the narrow one is still {span('trispectrum_narrow', '16')} dB" in GUIDE
    eng = {r["band_bins"]: r for r in _rows(RESULTS / "hos_engine_projection.csv") if r["engine"] == "trispectrum"}
    b32, b64 = eng["32"], eng["64"]
    assert (f"needs {_num(int(b32['points']))} points and {int(b32['memory_bits']) / 1e6:.2f} Mbit of accumulators and serves "
            f"{float(b32['eeg_channels_at_256hz']):.0f} EEG channels at 51.48 MHz") in README.replace("\n   ", " ")
    assert f"64 bins need {int(b64['memory_bits']) / 1e6:.2f} Mbit, about twice the block RAM" in README.replace("\n   ", " ")
    assert 1.8 < int(b64["dp16kd_18kbit"]) / 208 < 2.2
    res = {(r["record"], r["order"], r["segment"]): float(r["nmse_vs_theory"]) for r in _rows(RESULTS / "hos_resolution.csv")}
    words = {18: "eighteen"}
    assert (f"within\n   {res[('eog_like', '4', '64')]:.2f} (NMSE) of its closed form at 64-point segments; at 512-point segments "
            f"the error is {words[round(res[('eog_like', '4', '512')])]} times the signal") in README
    assert f"is within {res[('eog_like', '4', '64')]:.2f} of its closed form" in GUIDE.replace("\n", " ")


def test_the_sheets_exist_and_are_shown_and_catalogued():
    catalogue = (ROOT / "docs" / "figures" / "README.md").read_text()
    stems = ["fig38_hos_family", "fig39_hos_domains", "fig40_hos_coupling", "fig41_hos_closed_forms", "fig42_trispectrum_atlas",
             "fig43_hos_wordlength", "fig44_trispectrum_engine", "fig45_synthetic_dataset"]
    for s in stems:
        for ext in ("png", "svg"):
            assert (ROOT / "docs" / "figures" / f"{s}.{ext}").is_file(), (s, ext)
        assert f"| `{s}` |" in catalogue and f"](docs/figures/{s}.png)" in README, s
    assert len(list((ROOT / "docs" / "figures").glob("fig*.png"))) == 45
    assert "Forty-five sheets" in catalogue


def test_the_guide_cites_the_paper_and_brillinger():
    refs = GUIDE.split("## References", 1)[1]
    assert "https://doi.org/10.1016/j.vlsi.2024.102241" in refs and "https://doi.org/10.1214/aoms/1177699896" in refs
    assert re.search(r"Brillinger.*1965", refs, re.S)
