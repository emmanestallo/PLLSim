"""Noise cross-check of the slope PD: the timestamp model vs the sampled-data linear model, source by source.

Same harness and criteria as tests/crosscheck.py (comparison A: VCO phase at kT; B: VCO-edge L(f) to 3 fref;
every log-spaced group within |z| <= 4 of the estimator scatter), on the reference-sampling cases of tests/cases.py
with the sine PD replaced by a slope_spd of the same slope at the lock point (K = 2 pi fref * amp, lock at
gm.vref = 0.5 V from v0 = 0.25 V) and five sources: reference, VCO, the charge sharing's kT/C (`pd.ktc`), the ramp's
charging element (`pd.gamma`) and the ramp's reset kT/cs (`pd.rst`), against the linear model's "sampler", "ramp
source" and "ramp reset" terms.
  - ic_narrow_hold: ideal current source on cs = 1 pF, shared into a 0.17 pF hold capacitor (Jin et al.): the
    IIR is in the loop and the sharing kT/C (set by the smaller ch) is the sampler term.
  - rc_wide_pulse: RC ramp on CS1 = 200 fF, shared into CS2 = 200 fF (Wu et al.): the reset kT/cs decays with
    the RC and the resistor fills it back up; the sampler term is kT (1/CS1 + 1/CS2).

    python3 tests/slope_crosscheck.py [--na 500000] [--plots DIR]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases  # noqa: E402
import crosscheck as cc  # noqa: E402

FREF = cases.FREF
_diagram = cases.diagram


CASES = {"ic_narrow_hold": ("ic", False, False, {"ch": 0.17e-12}),
         "rc_wide_pulse": ("rc", True, True, {"cs": 0.2e-12, "ch": 0.2e-12})}


def slope_params(kind, K, extra):
    extra = dict(extra)
    c, v0, vtop, vref = extra.pop("cs", 1e-12), 0.25, 1.0, 0.5
    p = {"shape": "ic", "i": K * c, "gsrc": 2 * K * c / 0.2} if kind == "ic" else {"shape": "rc", "r": (vtop - vref) / (K * c)}
    p.update(cs=c, v0=v0, vtop=vtop, vth=vref, gamma=1.0, rst=1, ktc=1, temp=300.0, **extra)
    return p


def make_diagram(kind, extra):
    def slope_diagram(mode, wide, pulsed, **kw):
        d = _diagram(mode, wide, pulsed, **kw)
        a = cases.design(mode, wide, pulsed)
        for b in d["blocks"]:
            if b["id"] == "pd":
                b["type"], b["params"] = "slope_spd", slope_params(kind, 2 * math.pi * FREF * a["amp"], extra)
        return d                                                # gm.vref = 0.5 V is the lock level
    return slope_diagram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--na", type=int, default=500_000)
    ap.add_argument("--pn", type=int, default=65536)
    ap.add_argument("--pre", type=int, default=20000)
    ap.add_argument("--nperseg", type=int, default=1 << 17)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plots", default=None)
    args = ap.parse_args()
    cc.SOURCES = {"reference": ("ref", "pn_dbc"), "vco": ("core", "jitter"), "sampler": ("pd", "ktc"),
                  "ramp source": ("pd", "gamma"), "ramp reset": ("pd", "rst")}
    lib = cases.library()
    allok = True
    fs = lambda x: x * 1e15
    for i, (name, (kind, wide, pulsed, extra)) in enumerate(CASES.items()):
        cases.diagram = make_diagram(kind, extra)
        seed = args.seed + i
        t0 = time.time()
        A = cc.tier_a(lib, "rs", wide, pulsed, args, seed)
        print(f"\n{name}  A: VCO phase at kT vs sampled-data, {args.na} cycles ({time.time() - t0:.0f} s)")
        for src, rows in A.items():
            ok = np.max(np.abs(rows[:, 2])) <= 4
            allok &= ok
            print(f"    {src:13s} max|z| {np.max(np.abs(rows[:, 2])):4.1f}  mean z {rows[:, 2].mean():+5.2f}"
                  f"  max|err| {np.max(np.abs(rows[:, 1])):.2f} dB  mean err {rows[:, 1].mean():+.3f} dB"
                  f"  {'ok' if ok else 'BAD'}")
        t0 = time.time()
        fc, pm, K, band, B, curves = cc.tier_b(lib, "rs", wide, pulsed, args, seed)
        print(f"{name}  B: VCO-edge L(f), {band[0] / 1e6:.2f}-{band[1] / 1e6:.0f} MHz, K = {K}, "
              f"fc {fc / 1e6:.2f} MHz, PM {pm:.1f} deg ({time.time() - t0:.0f} s)")
        for src in cc.SOURCES:
            rows = B[src]
            ok = np.max(np.abs(rows[:, 2])) <= 4
            allok &= ok
            jt, js, jc = B[src + "_jit"]
            print(f"    {src:13s} SD: max|z| {np.max(np.abs(rows[:, 2])):4.1f}  mean z {rows[:, 2].mean():+5.2f}"
                  f"  max|err| {np.max(np.abs(rows[:, 1])):.2f} dB  {'ok ' if ok else 'BAD'} |"
                  f" jitter fs: td {fs(jt):6.2f} SD {fs(js):6.2f} CT {fs(jc):6.2f}")
        if args.plots:
            import os
            os.makedirs(args.plots, exist_ok=True)
            cc.plot_case(args.plots, name, fc, pm, {k: v for k, v in curves.items() if k in ("reference", "vco", "sampler")}, band)
    print("\nevery comparison with the sampled-data model is within the estimator scatter (|z| <= 4)"
          if allok else "\nSOME COMPARISONS FAILED")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
