"""Shared helpers for the literature validation scripts in validation/.

Each script builds a small diagram from the normal block library (blocks/) plus the test fixtures in
validation/blocks/ and tests/blocks/, runs it through pllsim.run, and compares the result with a
closed-form expression from a published paper. Tolerances are fixed before the comparison: either
from the estimator scatter (z = error / sigma, |z| <= 4) or from a stated model error.
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
sys.path.insert(0, str(ROOT))

from pllsim import load_library, load_block_file  # noqa: E402

DB = 10 / math.log(10)            # 4.343 dB per neper


def library():
    """The normal block library plus the validation fixtures (validation/blocks, tests/blocks/ref_step)."""
    lib, errors = load_library(ROOT / "blocks")
    if errors:
        raise RuntimeError(errors)
    for p in sorted((HERE / "blocks").glob("*.py")):
        lib[p.stem] = load_block_file(p)
    lib["ref_step"] = load_block_file(ROOT / "tests" / "blocks" / "ref_step.py")
    return lib


def diagram(blocks, wires, fref=150e6, cycles=100_000, pn_cycles=50_000, seed=1):
    """blocks: [(id, type, params)], wires: [("src.port", "dst.port")] -> a PLLSim diagram dict."""
    return {"sim": {"fref": fref, "cycles": cycles, "seed": seed, "pn_cycles": pn_cycles},
            "blocks": [{"id": i, "type": t, "x": 0, "y": 0, "params": dict(p)} for i, t, p in blocks],
            "wires": [{"src": s.split("."), "dst": d.split(".")} for s, d in wires]}


def welch_segments(n):
    """Number of Welch segments pllsim.analysis uses for a record of n samples."""
    seg = max(256, min(n, int(n / 4.5)))
    return (n - seg) // (seg // 2) + 1, seg


def band_compare(f, meas, pred, lo, hi, K):
    """Integrated power of meas vs pred (both linear densities) over [lo, hi).

    Returns (error dB, sigma dB). sigma is the estimator scatter of the band power:
    4.34 dB * sqrt(1.5 / (K_eff * n_eff)), K_eff = K / 1.06 for Hann at 50 % overlap, the factor
    1.5 for the correlation of adjacent Hann bins (as in tests/crosscheck.py), and
    n_eff = (sum p)^2 / sum p^2 the effective number of bins: on a steep spectrum (1/f^2) the
    lowest bins carry most of the band power, so the band has far fewer independent bins than it
    has bins. (Checked: 20 seeds of a pure numpy random walk scatter by 0.54 dB over 0.1-75 MHz,
    where counting every bin would claim 0.02 dB.)
    """
    m = (f >= lo) & (f < hi)
    p = pred[m]
    n_eff = p.sum() ** 2 / (p ** 2).sum()
    err = 10 * math.log10(meas[m].sum() / p.sum())
    sig = DB * math.sqrt(1.5 / (K / 1.06 * max(n_eff, 1.0)))
    return err, sig


class Checks:
    def __init__(self, title):
        self.ok = True
        print(f"\n=== {title}")

    def __call__(self, name, good, detail=""):
        self.ok &= bool(good)
        print(f"{'PASS' if good else 'FAIL'}  {name:60s} {detail}")
        return good

    def done(self):
        print("all passed" if self.ok else "FAILURES")
        return 0 if self.ok else 1


def plot_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 170, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    FIG.mkdir(exist_ok=True)
    return plt
