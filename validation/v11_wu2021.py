"""V11. W. Wu et al., "A 14nm Analog Sampling Fractional-N PLL with a Digital-to-Time Converter
Range-Reduction Technique Achieving 80fs Integrated Jitter and 93fs at Near-Integer Channels,"
ISSCC 2021, paper 32.2.

A DTC-based analog sampling PLL (ramp SPD, P + I loop). The paper's technique retimes the divider edge
by the VCO falling edge so the accumulated quantization error, and the DTC range it needs, is halved.
Its 10-b DTC spans 320 ps: with an ordinary MASH 1-1 (2 Tvco of error) the DTC saturates below
fvco = 2 / 320 ps = 6.25 GHz, and the measured jitter blows up there (Fig. 32.2.5).

Built from: reference -> edge_noise (reference, doubler and DTC noise, white + 1/f) -> dtc (core: 10 b,
fsr 320 ps, sat = 1, new) -> ramp_spd (two-stage sampler, kT/C on) -> gm -> lf_vco (P + I: series R-C1,
N half-integer with range reduction, new). N comes from dsm (core, MASH 1-1) or validation/blocks/
dsm_half (the paper's half-period MASH). The DTC gain is calibrated in the background by a sign-LMS
(core lms) on a bang-bang sign of the sampler's time error (core bbpd), as in the paper.

Published, used as inputs:
  fref 153.6 MHz (76.8 MHz XO doubled), MASH 1-1, DTC 10 b / 320 ps (Fig. 32.2.5 caption), channels
  5.2..7.0 GHz, measured at the /2 output (markers below are +6.02 dB to the VCO); PN markers,
  dual-core VCO, fvco = 6.2 GHz (Fig. 32.2.4): 10 kHz -112.07, 100 kHz -119.54, 1 MHz -122.52,
  10 MHz -149.00 dBc/Hz at 3.1 GHz; IPN 10 kHz-40 MHz 79.8 fs (dual core), 91.5 fs (one core: the
  dual-core VCO is 3 dB quieter, same tuning).
Assumed (not published here): ramp SPD as in Wu JSSC 2019 (K_slope 5 GV/s, Cs1 = Cs2 = 200 fF; V6);
  loop zero at BW/4 and a C2 pole (C2 || R + C1) whose position is calibrated; KVCO 100 MHz/V; VCO
  white FM with one period jitter for all channels; ideal duty cycle (the paper calibrates it); no DTC
  INL; DTC noise not scaled with its range; a 24-bit MASH with its LSB set (no short cycles).
  DTC offset (not published) is bracketed: 'one-sided' (code 0 = shortest delay, the error 0..2 Tvco
  maps to 0..2 Tvco, so only the top clips) and 'centred' (the error is centred in the 320 ps, both ends
  clip).
Calibrated once (range reduction on, dual core, 6.2 GHz, markers only), then frozen: white and 1/f
  levels of the reference-path noise (10 k / 100 kHz), VCO jitter (10 MHz), and on a grid the bandwidth
  and the C2 pole: the 10 MHz and in-band markers must fit within 0.5 dB, then the closest at 1 MHz.
Record. Run 1 (kept: results/v11_wu2021_run1.*) had no C2 (one pole above the bandwidth) and a 16-bit
  MASH. Its calibration could not meet its own markers: the only grid point meeting 10 MHz missed 1 MHz
  by 6 dB (the measured PN falls about 26 dB from 1 to 10 MHz, which a first-order roll-off cannot), so
  its predictions all failed and say nothing about the tool. Its 16-bit MASH also repeated on short
  cycles at the round channels 5.4 and 6.0 GHz (35 + 5/32, 39 + 1/16), which never reach the DTC's
  clipping range. Both were fixed before run 2.
Predictions, not fitted. Tolerances fixed before the first run:
  P1  one-core VCO (VCO noise +3 dB, nothing else changed): IPN jitter 91.5 fs (+-10 %)
  P2  with range reduction, 10 channels 5.2..7.0 GHz: every point within 15 % of Fig. 32.2.5
  P3  without range reduction: the cliff. PLLSim's jitter within 10 % of its range-reduction value at
      6.2 and 6.4 GHz and more than 10 % above it at 6.0 GHz and below (measured: 85/81, 87/86; 96/86)
  P4  without range reduction, 5.2..6.0 GHz (259, 226, 167, 121, 96 fs): measured inside the
      one-sided..centred bracket, widened by 15 %, at every channel
  P5  without range reduction, 6.6..7.0 GHz (107, 119, 117 fs): within 15 %. Expected to miss: the
      model's DTC adds no noise or INL that grows with the code range the channel uses.

    python3 validation/v11_wu2021.py [--plot] [--quick]
"""
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

from common import FIG, HERE, diagram, library, plot_setup
from bbpll import markers
from pllsim import run
from pllsim.analysis import phase_noise

FREF = 153.6e6
DB2 = 20 * math.log10(2)
MK_F = [1e4, 1e5, 1e6, 1e7]
MK = [m + DB2 for m in (-112.07, -119.54, -122.52, -149.00)]          # referred to the VCO
J2, J1 = 79.8e-15, 91.5e-15
FV = [5200, 5400, 5600, 5800, 6000, 6200, 6400, 6600, 6800, 7000]
RR = [84, 80, 81, 83, 86, 81, 86, 85, 88, 93]                          # Fig. 32.2.5, with range reduction
NORR = [259, 226, 167, 121, 96, 85, 87, 107, 119, 117]                 # without
KSLOPE, FSR, BITS, KVCO, GM = 5e9, 320e-12, 10, 100e6, 1e-5
SETTLE = 100_000


def build(fvco_mhz, p, rr=True, offset="one-sided", pn_cycles=300_000, seed=1, fz_ratio=0.25):
    nbar0 = fvco_mhz * 1e6 / FREF
    nint = int(nbar0)
    # 24-bit MASH with the LSB set (of 2*frac for the half-period MASH): no short cycles at round channels
    frac = (round((nbar0 - nint) * 2 ** 25) | 1) / 2 ** 25 if rr else (round((nbar0 - nint) * 2 ** 24) | 1) / 2 ** 24
    f0 = (nint + frac) * FREF
    T = 1 / f0
    g = T / FSR
    span = 0.5 if rr else 1.0                     # |error| <= span periods
    off = g * span if offset == "one-sided" else 0.5
    kvco_p = 2 * math.pi * f0 * p["fc"] / KSLOPE
    r = kvco_p / (KVCO * GM)
    c1 = 1 / (2 * math.pi * p["fc"] * fz_ratio * r)
    c2 = 1 / (2 * math.pi * p["kp"] * p["fc"] * r)       # C2 || (R + C1): a pole at kp * fc
    dsm = ("dsm", "dsm_half", {"n_int": nint, "frac": frac, "order": 2, "bits": 24}) if rr else \
          ("dsm", "dsm", {"n_int": nint, "frac": frac, "order": 2, "bits": 24})
    blocks = [("ref", "reference", {"pn_dbc": -400}),
              ("en", "edge_noise", {"sigma": p["sig"], "h": p["h"], "gamma": 1.0}),
              dsm,
              ("lms", "lms", {"mu1": 2 ** -18, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 0}),
              ("dtc", "dtc", {"fsr": FSR, "bits": BITS, "gain": g, "offset": off, "a2": 0.0, "a3": 0.0, "sat": 1}),
              ("spd", "ramp_spd", {"kslope": KSLOPE, "vcm": 0.5, "vmax": 1.0, "cs1": 200e-15, "cs2": 200e-15}),
              ("gm", "gm", {"gm": GM, "vref": 0.5, "imax": 1e-3}),
              ("core", "lf_vco", {"tp": 0.0, "r": r, "c1": c1, "c2": c2, "r3": 0.0, "c3": 0.0, "f0": f0,
                                  "kvco": KVCO, "v0": 0.5, "jitter": p["jit"], "phi0": 0.5}),
              ("bbpd", "bbpd", {"sigma": 0.0})]
    wires = [("ref.t", "en.t"), ("en.t_n", "dtc.t"), ("dsm.qnext", "lms.qacc"), ("bbpd.e", "lms.e"),
             ("lms.d", "dtc.code"), ("dtc.t_d", "spd.ref"), ("core.t", "spd.div"), ("spd.v", "gm.v"),
             ("gm.i", "core.i"), ("dsm.N", "core.N"), ("dtc.t_d", "bbpd.ref"), ("core.t", "bbpd.div")]
    d = diagram(blocks, wires, fref=FREF, cycles=pn_cycles + SETTLE, pn_cycles=pn_cycles, seed=seed)
    d["meta"] = {"f0": f0}
    return d


def job(args):
    fv, p, rr, offset, pnc = args
    d = build(fv, p, rr, offset, pnc)
    r = run(d, library())
    f, L, _, _ = phase_noise(r.edges["core"], 1e3, 40e6)       # from 1 kHz: the 10 kHz marker needs bins below it
    m = f >= 1e4
    jit = math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * r.blocks["core"].f0)   # 10 kHz-40 MHz
    mk = markers(f, L, MK_F)
    g1 = r.signals["lms.g1"][-pnc:]
    return dict(fv=fv, rr=rr, offset=offset, jit=jit, mk=mk, g1=float(np.mean(g1)), f=f, L=L)


def _fit(args):
    fc, kp, pnc = args
    p = dict(fc=fc, kp=kp, sig=150e-15, h=1e-28, jit=0.3e-15)
    for _ in range(4):
        o = job((6200, p, True, "one-sided", pnc))
        e = [t - m for t, m in zip(MK, o["mk"])]
        p = dict(p, h=p["h"] * 10 ** (e[0] / 10), sig=p["sig"] * 10 ** (e[1] / 20), jit=p["jit"] * 10 ** (e[3] / 20))
    o = job((6200, p, True, "one-sided", pnc))
    return p, o["mk"], o["jit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    pnc = 150_000 if a.quick else 300_000
    print("=== V11  Wu et al., ISSCC 2021 (14 nm analog sampling PLL, DTC range reduction)")
    print("calibration (range reduction on, dual core, 6.2 GHz):")
    grid = [(fc, kp) for fc in (0.71e6, 1.0e6, 1.41e6, 2.0e6, 2.83e6) for kp in (1.0, 1.5, 2.0, 3.0)]
    with Pool(4) as pool:
        fits = pool.map(_fit, [(fc, kp, pnc) for fc, kp in grid])
    best = None
    for (fc, kp), (p, mk, j) in zip(grid, fits):
        e = [t - m for t, m in zip(MK, mk)]
        ok = max(abs(e[3]), abs(e[0]), abs(e[1])) <= 0.5
        print(f"  fc {fc / 1e6:5.2f} MHz, pole {kp:.1f} fc: sigma {p['sig'] * 1e15:6.1f} fs h {p['h']:.3g} jit {p['jit'] * 1e15:.3f} fs -> "
              f"err " + " ".join(f"{x:+.2f}" for x in e) + f", IPN {j * 1e15:.1f} fs" + ("" if ok else "  (10 MHz missed)"))
        if ok and (best is None or abs(e[2]) < abs(best[1][2])):
            best = (p, e, j)
    p, e, jcal = best
    print(f"  frozen: fc {p['fc'] / 1e6:.2f} MHz, C2 pole at {p['kp']:.1f} fc, white {p['sig'] * 1e15:.1f} fs, 1/f h {p['h']:.3g}, VCO period jitter "
          f"{p['jit'] * 1e15:.3f} fs; IPN {jcal * 1e15:.1f} fs (measured 79.8 fs: a consequence of the markers, not a check)")

    jobs = [(6200, dict(p, jit=p["jit"] * math.sqrt(2)), True, "one-sided", pnc)]
    jobs += [(fv, p, True, "one-sided", pnc) for fv in FV]
    jobs += [(fv, p, False, off, pnc) for off in ("one-sided", "centred") for fv in FV]
    with Pool(4) as pool:
        outs = pool.map(job, jobs)
    one, rr = outs[0], outs[1:11]
    nrr = {"one-sided": outs[11:21], "centred": outs[21:31]}
    rows, fail = [], False

    def ck(name, good, detail):
        nonlocal fail
        fail |= not good
        rows.append((name, "PASS" if good else "FAIL", detail))
        print(f"{'PASS' if good else 'FAIL'}  {name:62s} {detail}")

    ck("P1 one-core VCO: IPN 91.5 fs (+-10 %)", abs(one["jit"] / J1 - 1) <= 0.10,
       f"{one['jit'] * 1e15:.1f} fs ({(one['jit'] / J1 - 1) * 100:+.1f} %); dual core {jcal * 1e15:.1f} fs")
    jr = [o["jit"] * 1e15 for o in rr]
    print("  fvco (MHz)          " + " ".join(f"{x:6d}" for x in FV))
    print("  RR on   PLLSim      " + " ".join(f"{x:6.1f}" for x in jr))
    print("  RR on   measured    " + " ".join(f"{x:6.1f}" for x in RR))
    jn = {k: [o["jit"] * 1e15 for o in v] for k, v in nrr.items()}
    for k in jn:
        print(f"  RR off  {k:11s} " + " ".join(f"{x:6.1f}" for x in jn[k]))
    print("  RR off  measured    " + " ".join(f"{x:6.1f}" for x in NORR))
    print("  LMS g1 (RR off, one-sided) " + " ".join(f"{o['g1']:.3f}" for o in nrr["one-sided"]))
    w = max(abs(x / y - 1) for x, y in zip(jr, RR))
    ck("P2 range reduction on: 10 channels each within 15 %", w <= 0.15, f"worst {w * 100:.1f} %")
    i62, i64, i60 = FV.index(6200), FV.index(6400), FV.index(6000)
    near = all(abs(jn[k][i] / jr[i] - 1) <= 0.10 for k in jn for i in (i62, i64))
    below = all(jn[k][i] / jr[i] - 1 > 0.10 for k in jn for i in range(i60 + 1))
    ck("P3 cliff: no extra jitter at 6.2/6.4 GHz, > 10 % extra at <= 6.0 GHz", near and below,
       "ratio RR-off / RR-on at 5.2..6.4 GHz: " + "; ".join(
           k + " " + " ".join(f"{jn[k][i] / jr[i]:.2f}" for i in range(i64 + 1)) for k in jn))
    inside = []
    for i in range(i60 + 1):
        lo, hi = sorted((jn["one-sided"][i], jn["centred"][i]))
        inside.append(lo / 1.15 <= NORR[i] <= hi * 1.15)
    ck("P4 RR off 5.2..6.0 GHz: measured inside the offset bracket (+-15 %)", all(inside),
       " ".join(f"{fv}:{'in' if ok else 'out'}" for fv, ok in zip(FV, inside)))
    hi_i = [FV.index(x) for x in (6600, 6800, 7000)]
    w5 = max(abs(jn[k][i] / NORR[i] - 1) for k in jn for i in hi_i)
    ck("P5 RR off 6.6..7.0 GHz within 15 % (expected miss, see docstring)", w5 <= 0.15, f"worst {w5 * 100:.1f} %")

    out = {"params": p, "cal_err_db": e, "ipn_dual": jcal, "ipn_one": one["jit"], "rr_on": jr, "rr_off": jn,
           "meas_rr_on": RR, "meas_rr_off": NORR, "fvco": FV, "checks": rows,
           "g1_rr_off": {k: [o["g1"] for o in v] for k, v in nrr.items()}}
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "results" / "v11_wu2021.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
        o = outs[1 + FV.index(6200)]
        ax[0].semilogx(o["f"], o["L"] - DB2, color="#1f6feb", lw=0.5, label=f"PLLSim dual core: {jcal * 1e15:.1f} fs")
        ax[0].semilogx(one["f"], one["L"] - DB2, color="#9ecbff", lw=0.5, label=f"PLLSim one core: {one['jit'] * 1e15:.1f} fs")
        ax[0].plot(MK_F, [m - DB2 for m in MK], "o", color="k", mfc="white", ms=4, label="measured markers (calibration)")
        ax[0].set(xlabel="offset (Hz)", ylabel="L(f) at 3.1 GHz (dBc/Hz)", ylim=(-160, -100),
                  title="6.2 GHz channel (measured: 79.8 / 91.5 fs)")
        ax[0].legend(fontsize=7, loc="lower left")
        ax[1].plot(FV, RR, "^", color="k", mfc="white", label="measured, RR on")
        ax[1].plot(FV, NORR, "v", color="#cf222e", mfc="white", label="measured, RR off")
        ax[1].plot(FV, jr, "-", color="k", lw=1.2, label="PLLSim, RR on")
        ax[1].fill_between(FV, jn["one-sided"], jn["centred"], color="#cf222e", alpha=0.25, lw=0)
        ax[1].plot(FV, jn["one-sided"], "-", color="#cf222e", lw=1.0, label="PLLSim, RR off (one-sided..centred)")
        ax[1].plot(FV, jn["centred"], "--", color="#cf222e", lw=1.0)
        ax[1].axvline(6250, color="#5e6b80", lw=0.8, ls=":")
        ax[1].text(6270, 240, "2 Tvco = 320 ps", fontsize=7, color="#5e6b80")
        ax[1].set(xlabel="fvco (MHz)", ylabel="rms jitter 10 kHz-40 MHz (fs)", title="Fig. 32.2.5: DTC range reduction",
                  ylim=(60, 300))
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "v11_wu2021.png")
        print(f"plot: {FIG / 'v11_wu2021.png'}")
    print(f"({time.time() - t0:.0f} s)")
    print("FAILURES" if fail else "all passed")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
