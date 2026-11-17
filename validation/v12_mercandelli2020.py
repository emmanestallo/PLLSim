"""V12. M. Mercandelli et al., "A 12.5GHz Fractional-N Type-I Sampling PLL Achieving 58fs Integrated
Jitter," ISSCC 2020, paper 17.5.

A DTC-based fractional-N type-I sampling PLL: the reference, delayed by a DTC that cancels the MASH 1-1
error, starts a charging ramp that the divider edge samples; the sample is shared onto the loop-filter
capacitor and tunes the VCO through an extra RC section, with no integrator (type I).

Built from: reference -> edge_noise -> dtc (core, a2 INL bow, sign-LMS gain via core bbpd + lms) ->
ramp_spd (sample on cs1, charge-shared onto cs2 = the loop-filter capacitor) -> gm -> lf_vco with R and a
huge C1 (no integral path: type I) and the R3-C3 ripple filter; N from the core dsm (MASH 1-1, qnext).

Published, used as inputs: fref 500 MHz, carrier 12.5 GHz (N = 25), MASH 1-1, DTC on the reference path
  with sign-LMS gain calibration, type-I SPD loop plus an out-of-band RC filter; PN markers, fractional
  mode (Fig. 17.5.4): 10 kHz -105.35, 100 kHz -114.10, 1 MHz -120.54, 10 MHz -124.42, 100 MHz -147.75;
  fractional spurs: near-integer -63.2 dBc at 30.4 kHz (FCWfrac ~ 2^-14), far -74 dBc at 15.67 MHz
  (FCWfrac ~ 2^-5): a 10.8 dB gap.
Assumed (not published): charge-sharing ratio cs1 / (cs1 + cs2) = 0.5 (200 fF each); RC section pole at
  4x the loop bandwidth; VCO white FM; PD-input noise white + h / f^gamma; DTC INL a parabola (its size
  cancels in the ratio below); the type-I static phase offset is zero (the paper's DPEC removes it).
Record. Run 1 was stopped by the independent review before any prediction: its RC pole sat at
  0.36 fc instead of 4 fc (with c2 = 0 the current sees R + r3, not r3), and its 10 kHz marker window
  held no FFT bin, so the fit set the coloured noise to NaN (off). Both fixed, and the far channel moved
  off the exact 2^-5, a short MASH cycle worth +2 dB.
Calibration, then frozen (markers only, ideal DTC, near-integer channel): (h, gamma) to 10 k / 100 kHz,
  VCO jitter to 100 MHz, loop gain (bandwidth) on a grid to the 1 MHz and 10 MHz markers.
Prediction, not fitted (tolerance fixed before the first run):
  P1  far / near spur ratio: line at 15.633 MHz (FCWfrac 2^-5 + 2^-16) minus line at 30.5 kHz (2^-14), same INL,
      vs the measured -10.8 dB (+-3 dB). It depends only on the loop transfer at 15.6 MHz, which the
      calibration fixes from the noise.

    python3 validation/v12_mercandelli2020.py [--plot] [--quick]
"""
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

from common import FIG, HERE, diagram, library, plot_setup
from bbpll import line_dbc, markers
from pllsim import run
from pllsim.analysis import phase_noise, welch_segment

FREF, NINT = 500e6, 25
MK_F = [1e4, 1e5, 1e6, 1e7, 1e8]
MK = [-105.35, -114.10, -120.54, -124.42, -147.75]
KSLOPE, FSR, GM, R = 5e9, 170e-12, 1e-4, 1e4
SETTLE = 60_000
MEAS_RATIO = -74.0 - (-63.2)


def build(p, frac, a2, pnc, seed=1):
    f0 = (NINT + frac) * FREF
    T = 1 / f0
    g = T / FSR
    kvco = p["kvco"]
    fp = 4 * p["fc"]                                    # RC section pole
    r3 = 1e3                                            # c2 = 0: the current sees R + r3 in series with c3
    c3 = 1 / (2 * math.pi * (R + r3) * fp)
    blocks = [("ref", "reference", {"pn_dbc": -400}),
              ("en", "edge_noise", {"sigma": 0.0, "h": p["h"], "gamma": p["gamma"]}),
              ("dsm", "dsm", {"n_int": NINT, "frac": frac, "order": 2, "bits": 16}),
              ("lms", "lms", {"mu1": 2 ** -18, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 0}),
              ("dtc", "dtc", {"fsr": FSR, "bits": 16, "gain": g, "offset": g, "a2": a2, "a3": 0.0, "sat": 1}),
              ("spd", "ramp_spd", {"kslope": KSLOPE, "vcm": 0.5, "vmax": 1.0, "cs1": 200e-15, "cs2": 200e-15}),
              ("gm", "gm", {"gm": GM, "vref": 0.5, "imax": 1e-3}),
              ("core", "lf_vco", {"tp": 0.0, "r": R, "c1": 1.0, "c2": 0.0, "r3": r3, "c3": c3, "f0": f0,
                                  "kvco": kvco, "v0": 0.5, "jitter": p["jit"], "phi0": 0.5}),
              ("bbpd", "bbpd", {"sigma": 0.0})]
    wires = [("ref.t", "en.t"), ("en.t_n", "dtc.t"), ("dsm.qnext", "lms.qacc"), ("bbpd.e", "lms.e"),
             ("lms.d", "dtc.code"), ("dtc.t_d", "spd.ref"), ("core.t", "spd.div"), ("spd.v", "gm.v"),
             ("gm.i", "core.i"), ("dsm.N", "core.N"), ("dtc.t_d", "bbpd.ref"), ("core.t", "bbpd.div")]
    return diagram(blocks, wires, fref=FREF, cycles=pnc + SETTLE, pn_cycles=pnc, seed=seed)


def kvco_for(fc):
    """VCO gain for a type-I crossover fc: loop gain per period = K_slope * lambda-filtered * KVCO / (f0 fref)."""
    f0 = NINT * FREF
    return 2 * math.pi * fc * f0 / (KSLOPE * GM * R)


def job(args):
    p, frac, a2, pnc, full = args
    r = run(build(p, frac, a2, pnc), library())
    f, L, jit, f0 = phase_noise(r.edges["core"], 1e3, 100e6)
    seg, _ = welch_segment(len(r.edges["core"]))
    res = f0 / seg
    mk = markers(f, L, MK_F)
    o = dict(frac=frac, jit=jit, mk=mk, line=line_dbc(f, L, frac * FREF, res), g1=float(r.signals["lms.g1"][-1]))
    if full:
        o["f"], o["L"] = f, L
    return o


def _fit(args):
    fc, pnc = args
    p = dict(fc=fc, kvco=kvco_for(fc), h=1e-30, gamma=0.6, jit=0.1e-15)
    for _ in range(3):
        o = job((p, 2 ** -14, 0.0, pnc, False))
        e = [t - m for t, m in zip(MK, o["mk"])]
        dg = (e[0] - e[1]) / 10
        p = dict(p, gamma=min(max(p["gamma"] + dg, 0.0), 3.0), h=p["h"] * 10 ** (e[1] / 10) * 1e5 ** dg,
                 jit=p["jit"] * 10 ** (e[4] / 20))
    o = job((p, 2 ** -14, 0.0, pnc, False))
    return p, o["mk"], o["jit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    pnc = 200_000 if a.quick else 500_000
    print("=== V12  Mercandelli et al., ISSCC 2020 (12.5 GHz type-I sampling PLL with a DTC)")
    grid = [2e6, 3e6, 4.5e6, 6.5e6, 9e6, 13e6, 18e6]
    with Pool(7) as pool:
        fits = pool.map(_fit, [(fc, pnc) for fc in grid])
    best = None
    for fc, (p, mk, j) in zip(grid, fits):
        e = [t - m for t, m in zip(MK, mk)]
        cost = abs(e[2]) + abs(e[3])
        print(f"  fc {fc / 1e6:5.1f} MHz: h {p['h']:.3g} gamma {p['gamma']:.3f} jit {p['jit'] * 1e15:.4f} fs -> err "
              + " ".join(f"{x:+.2f}" for x in e) + f" (1k-100M {j * 1e15:.1f} fs)")
        if abs(e[4]) <= 0.5 and (best is None or cost < best[3]):
            best = (p, mk, j, cost, e)
    p, mk, jc, _, e = best
    print(f"  frozen: fc {p['fc'] / 1e6:.1f} MHz, h {p['h']:.3g}, gamma {p['gamma']:.3f}, VCO jitter {p['jit'] * 1e15:.4f} fs; "
          f"marker err " + " ".join(f"{x:+.2f}" for x in e))
    a2 = -0.05
    with Pool(2) as pool:
        near, far = pool.map(job, [(p, 2 ** -14, a2, pnc, True), (p, 2 ** -5 + 2 ** -16, a2, pnc, True)])
    ratio = far["line"] - near["line"]
    good = abs(ratio - MEAS_RATIO) <= 3
    print(f"  near-integer line (30.5 kHz) {near['line']:.1f} dBc, far line (15.6 MHz) {far['line']:.1f} dBc, "
          f"LMS g1 {near['g1']:.4f} / {far['g1']:.4f}")
    print(f"{'PASS' if good else 'FAIL'}  P1 far / near spur ratio vs -10.8 dB (+-3 dB)   {ratio:+.1f} dB")
    json.dump({"params": p, "cal_err_db": e, "near": {k: v for k, v in near.items() if k not in ("f", "L")},
               "far": {k: v for k, v in far.items() if k not in ("f", "L")}, "ratio": ratio, "meas_ratio": MEAS_RATIO,
               "checks": [("P1 far/near spur ratio vs -10.8 dB (+-3 dB)", "PASS" if good else "FAIL", f"{ratio:+.1f} dB")]},
              open(HERE / "results" / "v12_mercandelli2020.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.semilogx(near["f"], near["L"], color="#1f6feb", lw=0.5, label=f"PLLSim, FCWfrac 2^-14: line {near['line']:.1f} dBc")
        ax.semilogx(far["f"], far["L"], color="#9ecbff", lw=0.5, label=f"PLLSim, FCWfrac 2^-5: line {far['line']:.1f} dBc")
        ax.plot(MK_F, MK, "o", color="k", mfc="white", ms=4, label="measured markers (calibration)")
        ax.set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", ylim=(-160, -60), xlim=(1e3, 1e8),
               title=f"type-I SPLL: far/near spur {ratio:+.1f} dB (measured -10.8 dB)")
        ax.legend(fontsize=6, loc="lower left")
        fig.tight_layout()
        fig.savefig(FIG / "v12_mercandelli2020.png")
        print(f"plot: {FIG / 'v12_mercandelli2020.png'}")
    print(f"({time.time() - t0:.0f} s)")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
