"""Write the synthetic data set ``data/synthetic`` (records, bispectrum and trispectrum references, golden outputs).

    python python/scripts/gen_synthetic.py           # write the files
    python python/scripts/gen_synthetic.py --check   # recompute and report differences, write nothing

The README of the folder is written by hand; everything else comes from :mod:`btpsd.synthetic`.
"""
from __future__ import annotations

import argparse
import sys

from _common import ROOT

from btpsd import synthetic as SY

OUT = ROOT / "data" / "synthetic"


def write_all(out=OUT) -> str:
    out.mkdir(parents=True, exist_ok=True)
    files = SY.build()
    for name, text in files.items():
        (out / name).write_text(text)
    return f"{len(files)} files written to {out}: {len(SY.RECORDS)} records of {SY.N_REC} samples"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the files in data/synthetic, write nothing")
    a = ap.parse_args(argv)
    if a.check:
        bad = SY.check_dataset(OUT)
        print("data/synthetic is current" if not bad else "\n".join(bad))
        return 1 if bad else 0
    print(write_all())
    return 0


if __name__ == "__main__":
    sys.exit(main())
