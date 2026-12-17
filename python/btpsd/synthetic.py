"""The synthetic data set of ``data/synthetic``: test records with a known ground truth for the bispectrum and the
trispectrum, their floating-point reference values, and integer golden outputs of the bit-accurate models.

Everything here is *synthetic*: no record is a recording and none is the paper's data.  ``python/scripts/gen_synthetic.py``
writes the files; :func:`check_dataset` recomputes them and reports any difference (used by the smoke test and the unit
tests).  The references are computed from the records *as stored* (rounded to six decimals), so anyone who reads the CSV
can reproduce them.

Conventions (also in ``data/synthetic/README.md``):

* segments of 512 samples, hop 256 (the FFT of the hardware), and of 64 samples, hop 32 (eight times coarser in frequency,
  eight times more segments: the estimates settle near the theory); periodic windows (rectangular, Hann, Hamming), the
  record's mean removed;
* bispectrum ``B = <F1 F2 F3*> / sum w^3`` and trispectrum ``T = cum<F1, F2, F3, F4*> / sum w^4`` (fourth-order sample
  cumulant of the windowed DFTs, see :mod:`btpsd.trispectrum`), so that i.i.d. noise gives the flat levels ``c3`` and
  ``c4`` for every window; bicoherence and tricoherence in the Kim & Powers form (in [0, 1]);
* golden outputs: :func:`btpsd.bispectrum.bispectrum_fixed` and :func:`btpsd.trispectrum.trispectrum_fixed` at WL = 12
  with the Hann window (trispectrum partial products ``"wide"``), integer registers as the hardware would hold them.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import bispectrum as B
from . import signals as sg
from . import trispectrum as T
from .reference import get_window

N_REC = 16384  # samples per record: 32 chunks of 512, 63 segments at hop 256
L = 512
HOP = 256
SEGMENTS = (512, 64)  # segment lengths of the references (hop = half of it)
WINDOWS = ("rect", "hann", "hamming")
DECIMALS = 6
GOLDEN_WL = 12


@dataclass(frozen=True)
class Record:
    name: str
    make: Callable[[], np.ndarray]
    call: str  # the generator call, as text
    fs: float | None  # Hz, None for records defined in cycles per sample
    truth: dict  # ground truth by construction
    linear: tuple | None = None  # (b, a, c3_w, c4_w) of a linear process x = (b/a) * w
    describe: str = ""


def _emg():
    x, ba = sg.emg_like(N_REC, seed=0)
    return x, ba


def _eog():
    x, ba = sg.eog_like(N_REC, seed=0)
    return x, ba


_EMG_BA = sg.emg_like(64, seed=0)[1]
_EOG_BA = sg.eog_like(64, seed=0)[1]

RECORDS: list[Record] = [
    Record("qpc_coupled", lambda: sg.qpc(N_REC, coupled=True, seed=0)[0], "signals.qpc(16384, coupled=True, seed=0)", None,
           {"tones_bins": [32, 104, 136], "bispectrum_coupling": [104, 32], "phases": "p3 = p1 + p2, redrawn every 512 samples"},
           describe="three tones, the third phase-locked to the sum of the first two: quadratic phase coupling"),
    Record("qpc_uncoupled", lambda: sg.qpc(N_REC, coupled=False, seed=0)[0], "signals.qpc(16384, coupled=False, seed=0)", None,
           {"tones_bins": [32, 104, 136], "bispectrum_coupling": None, "phases": "independent, redrawn every 512 samples"},
           describe="the same tones with independent phases: no coupling, the same power spectrum"),
    Record("cpc_coupled", lambda: sg.cpc(N_REC, coupled=True, seed=0)[0], "signals.cpc(16384, coupled=True, seed=0)", None,
           {"tones_bins": [56, 40, 20, 116], "trispectrum_coupling": [56, 40, 20], "bispectrum_coupling": None,
            "phases": "p4 = p1 + p2 + p3, redrawn every 512 samples"},
           describe="four tones, the fourth phase-locked to the sum of the other three: cubic phase coupling, none at second order"),
    Record("cpc_uncoupled", lambda: sg.cpc(N_REC, coupled=False, seed=0)[0], "signals.cpc(16384, coupled=False, seed=0)", None,
           {"tones_bins": [56, 40, 20, 116], "trispectrum_coupling": None, "bispectrum_coupling": None,
            "phases": "independent, redrawn every 512 samples"},
           describe="the same tones with independent phases"),
    Record("eeg_coupled", lambda: sg.eeg_coupled(N_REC, seed=0), "signals.eeg_coupled(16384, seed=0)", 256.0,
           {"alpha_hz": 10.0, "harmonic": "second, phase-locked (p2 = 2 p1)", "bispectrum_coupling": [20, 20]},
           describe="1/f background, 10 Hz alpha and its phase-locked second harmonic, an independent 15 Hz tone"),
    Record("eeg_cubic", lambda: sg.eeg_cubic(N_REC, seed=0), "signals.eeg_cubic(16384, seed=0)", 256.0,
           {"alpha_hz": 10.0, "harmonic": "third, phase-locked (p3 = 3 p1)", "trispectrum_coupling": [20, 20, 20],
            "bispectrum_coupling": None},
           describe="1/f background, 10 Hz alpha and its phase-locked third harmonic, an independent 15 Hz tone"),
    Record("eog_like", lambda: _eog()[0], "signals.eog_like(16384, seed=0)", 256.0,
           {"process": "linear: centred exponential i.i.d. noise through a 2nd-order Butterworth low-pass at 12 Hz",
            "sigma": 0.1, "c3_w": 2.0 * 0.1**3, "c4_w": 6.0 * 0.1**4},
           linear=(_EOG_BA[0], _EOG_BA[1], 2.0 * 0.1**3, 6.0 * 0.1**4),
           describe="skewed linear process: bispectrum and trispectrum both known in closed form"),
    Record("emg_like", lambda: _emg()[0], "signals.emg_like(16384, seed=0)", 1024.0,
           {"process": "linear: Laplacian i.i.d. noise through a 2nd-order Butterworth band-pass 20-180 Hz",
            "sigma": 0.1, "c3_w": 0.0, "c4_w": 3.0 * 0.1**4},
           linear=(_EMG_BA[0], _EMG_BA[1], 0.0, 3.0 * 0.1**4),
           describe="symmetric heavy-tailed linear process: zero bispectrum, known trispectrum"),
    Record("cubic_nonlinear", lambda: sg.cubic_nonlinear(N_REC, seed=0), "signals.cubic_nonlinear(16384, seed=0)", 1024.0,
           {"process": "Gaussian band-pass process z through y = z + 0.6 z^3 (memoryless, non-linear)"},
           describe="symmetric and non-linear: zero bispectrum, non-zero trispectrum"),
    Record("pink", lambda: sg.pink(N_REC, seed=0), "signals.pink(16384, seed=0)", None,
           {"process": "Gaussian 1/f noise", "c3": 0.0, "c4": 0.0},
           describe="Gaussian: bispectrum and trispectrum zero"),
] + [
    Record(f"iid_{d}", (lambda d=d: sg.iid(N_REC, d, seed=0, sigma=0.12)), f"signals.iid(16384, {d!r}, seed=0, sigma=0.12)", None,
           {"sigma": 0.12, "skewness": sg.SKEWNESS[d], "excess_kurtosis": sg.KURTOSIS[d],
            "c3": sg.SKEWNESS[d] * 0.12**3, "c4": sg.KURTOSIS[d] * 0.12**4},
           linear=(np.array([1.0]), np.array([1.0]), sg.SKEWNESS[d] * 0.12**3, sg.KURTOSIS[d] * 0.12**4),
           describe=f"i.i.d. {d} noise: flat bispectrum c3 and flat trispectrum c4")
    for d in ("gaussian", "laplace", "uniform", "exponential")
]

_B_GRID = {(f1, f2) for f1 in (8, 24, 40, 56, 72, 88, 104, 120) for f2 in (8, 24, 40, 56) if f2 <= f1}
_T_GRID = {(k1, k2, k3) for k1 in (16, 32, 48, 64) for k2 in (8, 24, 40, 56) for k3 in (-16, -8, 8, 16) if k2 <= k1 and abs(k3) <= k2}
#: reference points of the bispectrum, ``f2 <= f1``, per segment length (bins of that length): at 512 a grid plus the
#: coupling points of the records, at 64 the same grid one eighth as fine
B_POINTS = {512: sorted(_B_GRID | {(104, 32), (20, 20), (40, 20), (56, 20)}),
            64: sorted({(f1 // 8, f2 // 8) for f1, f2 in _B_GRID})}
#: reference points of the trispectrum, ``k1 >= k2 >= |k3|``: a grid, the coupling points and points on the Gaussian
#: face k3 = -k2 (where the pair correction matters)
T_POINTS = {512: sorted(_T_GRID | {(56, 40, 20), (20, 20, 20), (40, 24, -24), (20, 20, -20)}),
            64: sorted({(a // 8, b // 8, c // 8) for a, b, c in _T_GRID} | {(5, 3, -3)})}


def records() -> dict[str, np.ndarray]:
    """The records as stored: generated, then rounded to six decimals."""
    return {r.name: np.round(r.make(), DECIMALS) for r in RECORDS}


def _fmt(v: float) -> str:
    return f"{v:.9e}"


def bispectrum_reference(x: np.ndarray, window: str, seg: int = L) -> dict[str, np.ndarray]:
    F, _, _ = T.segment_dfts(x, seg, seg // 2, window)
    s3 = float(np.sum(get_window(window, seg) ** 3))
    f1 = np.array([p[0] for p in B_POINTS[seg]])
    f2 = np.array([p[1] for p in B_POINTS[seg]])
    X1, X2, X3 = F[:, f1], F[:, f2], F[:, (f1 + f2) % seg]
    m = np.mean(X1 * X2 * np.conj(X3), axis=0)
    bic = np.abs(np.sum(X1 * X2 * np.conj(X3), axis=0)) ** 2 / (np.sum(np.abs(X1 * X2) ** 2, axis=0) * np.sum(np.abs(X3) ** 2, axis=0))
    return {"B": m / s3, "bicoherence": bic}


def trispectrum_reference(x: np.ndarray, window: str, seg: int = L) -> dict[str, np.ndarray]:
    pts = np.array(T_POINTS[seg], dtype=np.int64)
    F, _, s4 = T.segment_dfts(x, seg, seg // 2, window)
    t = T.cumulant_terms(F, pts)
    tri = np.abs(t["m4"]) ** 2 / (np.real(t["n123"]) * np.real(t["n4"]))
    return {"T": t["cum"] / s4, "tricoherence": tri}


def theory(rec: Record, seg: int = L) -> tuple[np.ndarray | None, np.ndarray | None]:
    """True bispectrum and trispectrum at the reference points for the linear and i.i.d. records (else ``None``)."""
    if rec.linear is None:
        if rec.name == "pink":
            return np.zeros(len(B_POINTS[seg]), complex), np.zeros(len(T_POINTS[seg]), complex)
        return None, None
    b, a, c3, c4 = rec.linear
    f1 = np.array([p[0] for p in B_POINTS[seg]])
    f2 = np.array([p[1] for p in B_POINTS[seg]])
    return B.bispectrum_linear(b, a, c3, f1, f2, seg), T.trispectrum_linear(b, a, c4, np.array(T_POINTS[seg]), seg)


def goldens(x: np.ndarray) -> tuple[dict, dict]:
    """Integer registers of the bit-accurate bispectrum and trispectrum (WL 12, Hann) at the reference points."""
    re, im, S, sh = B.bispectrum_fixed(x, B.BispecConfig(wl=GOLDEN_WL, window="hann"))
    f1 = np.array([p[0] for p in B_POINTS[L]])
    f2 = np.array([p[1] for p in B_POINTS[L]])
    gb = {"B_re": re[f1, f2], "B_im": im[f1, f2], "S": S, "shift": sh}
    res = T.trispectrum_fixed(x, np.array(T_POINTS[L]), T.TrispecConfig(wl=GOLDEN_WL, window="hann", intermediate="wide"))
    return gb, res


def stats(x: np.ndarray) -> dict:
    c = x - x.mean()
    s = c.std()
    return {"mean": float(x.mean()), "std": float(s), "skewness": float(np.mean(c**3) / s**3),
            "excess_kurtosis": float(np.mean(c**4) / s**4 - 3.0), "peak": float(np.max(np.abs(x)))}


def _csv(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def build(recs: dict[str, np.ndarray] | None = None) -> dict[str, str]:
    """All files of the data set as ``{file name: text}`` (the README is written by hand and not included)."""
    recs = records() if recs is None else recs
    names = [r.name for r in RECORDS]
    out = {}
    cols = np.stack([recs[n] for n in names], axis=1)
    lines = ["n," + ",".join(names)] + [f"{i}," + ",".join(f"{v:.{DECIMALS}f}" for v in row) for i, row in enumerate(cols)]
    out["records.csv"] = "\n".join(lines) + "\n"
    brows, trows, gbrows, gtrows = [], [], [], []
    man = {"generator": "python/scripts/gen_synthetic.py", "samples_per_record": N_REC, "segments": list(SEGMENTS),
           "windows": list(WINDOWS), "decimals": DECIMALS, "golden_wl": GOLDEN_WL, "records": {}}
    for rec in RECORDS:
        x = recs[rec.name]
        for seg in SEGMENTS:
            thb, tht = theory(rec, seg)
            for win in WINDOWS:
                rb = bispectrum_reference(x, win, seg)
                for i, (f1, f2) in enumerate(B_POINTS[seg]):
                    v = rb["B"][i]
                    th = ["", ""] if thb is None else [_fmt(thb[i].real), _fmt(thb[i].imag)]
                    brows.append([rec.name, seg, win, f1, f2, _fmt(v.real), _fmt(v.imag), _fmt(abs(v)), _fmt(rb["bicoherence"][i]), *th])
                rt = trispectrum_reference(x, win, seg)
                for i, (k1, k2, k3) in enumerate(T_POINTS[seg]):
                    v = rt["T"][i]
                    th = ["", ""] if tht is None else [_fmt(tht[i].real), _fmt(tht[i].imag)]
                    trows.append([rec.name, seg, win, k1, k2, k3, _fmt(v.real), _fmt(v.imag), _fmt(abs(v)), _fmt(rt["tricoherence"][i]), *th])
        gb, gt = goldens(x)
        for i, (f1, f2) in enumerate(B_POINTS[L]):
            gbrows.append([rec.name, f1, f2, int(gb["B_re"][i]), int(gb["B_im"][i])])
        regs = ("m4", "m12", "m34", "m13", "m24", "m14", "m23")
        for i, (k1, k2, k3) in enumerate(T_POINTS[L]):
            gtrows.append([rec.name, k1, k2, k3] + [int(gt[r][j][i]) for r in regs for j in (0, 1)])
        man["records"][rec.name] = {"call": rec.call, "fs_hz": rec.fs, "describe": rec.describe, "truth": _jsonable(rec.truth),
                                    "linear_filter": None if rec.linear is None else
                                    {"b": [float(v) for v in rec.linear[0]], "a": [float(v) for v in rec.linear[1]],
                                     "c3_w": float(rec.linear[2]), "c4_w": float(rec.linear[3])},
                                    "stored_statistics": stats(x),
                                    "golden": {"bispectrum_S": int(gb["S"]), "bispectrum_shift": int(gb["shift"]),
                                               "trispectrum_S": int(gt["S"]), "trispectrum_shift": int(gt["shift"]),
                                               "trispectrum_frac": int(gt["frac"]), "trispectrum_widest_register_bits": int(gt["bits"])}}
    out["bispectrum_reference.csv"] = _csv(["record", "segment", "window", "f1", "f2", "b_re", "b_im", "b_abs", "bicoherence",
                                            "theory_re", "theory_im"], brows)
    out["trispectrum_reference.csv"] = _csv(["record", "segment", "window", "k1", "k2", "k3", "t_re", "t_im", "t_abs",
                                             "tricoherence", "theory_re", "theory_im"], trows)
    out["bispectrum_golden_wl12.csv"] = _csv(["record", "f1", "f2", "b_re", "b_im"], gbrows)
    out["trispectrum_golden_wl12.csv"] = _csv(["record", "k1", "k2", "k3"] + [f"{r}_{c}" for r in ("m4", "m12", "m34", "m13", "m24",
                                                                                                  "m14", "m23") for c in ("re", "im")], gtrows)
    man["files"] = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sorted(out.items())}
    out["manifest.json"] = json.dumps(man, indent=1, sort_keys=True) + "\n"
    return out


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(w) for k, w in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(w) for w in v]
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return int(v)
    return v


def read_records(folder: Path) -> dict[str, np.ndarray]:
    with (Path(folder) / "records.csv").open() as f:
        r = csv.reader(f)
        head = next(r)
        data = np.array([[float(v) for v in row] for row in r])
    return {name: data[:, i] for i, name in enumerate(head) if name != "n"}


def check_dataset(folder: Path, rtol: float = 1e-6) -> list[str]:
    """Differences between the files in ``folder`` and what :func:`build` makes today (empty list: the set is current).

    The records are regenerated and compared to within one unit of the sixth decimal; the references and goldens are
    recomputed from the records as stored, the integer files compared exactly and the real numbers to ``rtol``.
    """
    folder = Path(folder)
    problems = []
    stored = read_records(folder)
    fresh = records()
    for name, x in fresh.items():
        if name not in stored:
            problems.append(f"records.csv: no column {name}")
            continue
        d = float(np.max(np.abs(stored[name] - x)))
        if d > 1.5 * 10.0**-DECIMALS:
            problems.append(f"records.csv: {name} differs from its generator by {d:.2e}")
    new = build(stored)
    for fname, text in new.items():
        p = folder / fname
        if not p.is_file():
            problems.append(f"{fname}: missing")
            continue
        old = p.read_text()
        if fname == "manifest.json":
            a, b = json.loads(old), json.loads(text)
            a.pop("files", None)
            b.pop("files", None)
            if not _close_json(a, b, rtol):
                problems.append("manifest.json: differs")
            continue
        if old == text:
            continue
        ra, rb = list(csv.reader(io.StringIO(old))), list(csv.reader(io.StringIO(text)))
        if len(ra) != len(rb) or ra[0] != rb[0]:
            problems.append(f"{fname}: shape or header differs")
            continue
        for la, lb in zip(ra[1:], rb[1:]):
            if not all(_close(u, v, rtol) for u, v in zip(la, lb)):
                problems.append(f"{fname}: row {la[:5]} differs")
                break
    return problems


def _close(u: str, v: str, rtol: float) -> bool:
    if u == v:
        return True
    try:
        a, b = float(u), float(v)
    except ValueError:
        return False
    if "." not in u and "e" not in u.lower():  # integers: exact
        return False
    return abs(a - b) <= rtol * max(abs(a), abs(b)) + 1e-300


def _close_json(a, b, rtol) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close_json(a[k], b[k], rtol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close_json(u, v, rtol) for u, v in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) <= rtol * max(abs(float(a)), abs(float(b))) + 1e-12
    return a == b
