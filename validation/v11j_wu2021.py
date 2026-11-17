"""V11j. The sampling PLL of V11 rebuilt from its journal version: W. Wu et al., "A 14-nm Ultra-Low Jitter
Fractional-N PLL Using a DTC Range Reduction Technique and a Reconfigurable Dual-Core VCO," IEEE JSSC
56(12), Dec. 2021.

Published, used as inputs (journal):
  loop bandwidth 1.2 MHz (Section V); fref 153.6 MHz (76.8 MHz XO doubled); XO phase-noise floor
  -160 dBc/Hz at 1 MHz (Section III-D); DTC 10 b, measured Tres 330 fs (Section V; the text also calls
  the range 320 ps), its simulated phase noise at mid-code about -162 dBc/Hz at 153.6 MHz (8 dB under the
  XO, Fig. 11(b)) -> 102 fs per edge; DTC INL an inverted parabola, 4 LSB pp over the full code range,
  1 LSB over the half range reduction uses (Fig. 11(b)); the DTC code is centred in its range with and
  without range reduction (Fig. 10(b)); open-loop VCO noise, dual core, at 3 GHz: -128.5 dBc/Hz at 1 MHz,
  -149.6 at 10 MHz (Fig. 15; 1/f^2 from 1 MHz up) -> 1.35 fs period jitter at 6.2 GHz, x sqrt(2) for one
  core; PN markers at 6.2 GHz (Fig. 16(a), as V11); IPN 10 kHz-100 MHz: 83.4 fs dual core, 96.3 fs one core.
Assumed (not published): loop zero at BW/4; the sampler is the V6 ramp with a two-stage sampler.
  Bracketed before the run, two unknowns that push the no-range-reduction jitter in opposite directions:
    corner A (most jitter):  DTC full scale 320 ps (as stated), sampler linear range +-100 ps (V6)
    corner B (least jitter): DTC full scale 338 ps (1024 x the measured 330 fs), linear range +-30 ps (the
                             paper's "typically < 30 ps" for an SPD)
  DTC noise does not change with code; the XO and DTC noise are white; VCO 1/f^3 not modelled.
Calibrated (range reduction on, dual core, 6.2 GHz): the reference-buffer noise in excess of the XO and
  DTC (white + 1/f, to the 10 k / 100 kHz markers) and the position of a C2 pole (grid, to the 1 MHz
  marker; it shapes the roll-off above the bandwidth). Loop gain and VCO noise are fixed by the paper.
Predictions, tolerances fixed before the first run:
  P1  IPN 10 kHz-100 MHz, dual core: 83.4 fs (+-15 %)
  P2  one core (VCO +3 dB): 96.3 fs (+-10 %)
  P3  PN at 10 MHz (3.1 GHz output): -149.0 dBc/Hz (+-2 dB)
  P4  range reduction on, 10 channels 5.2-7.0 GHz, 10 kHz-40 MHz: each within 15 % of Fig. 18(b)
  P5  range reduction off, 5.2-6.0 GHz: measured inside the A..B bracket (+-15 %)
  P6  range reduction off, 6.6-7.0 GHz (now with the full-range INL): each within 15 % (both corners)

Record. Run 1 (results/v11j_wu2021.*) took 1.2 MHz as the open-loop crossover. No C2 pole met the 1 MHz
  marker (best -1.9 dB, model high) and the pole it froze put the 10 MHz marker 4.9 dB high; its rule also
  left the 10 MHz marker unchecked. The calibration is therefore invalid and its P1-P4 are not scored.
  Run 2 (--bw3db, results/v11j_wu2021_bw3db.*) reads the 1.2 MHz as the closed-loop -3 dB bandwidth (the
  usual meaning in JSSC papers; this paper does not say which), the crossover set per C2 pole so that
  |H| is -3 dB at 1.2 MHz. This reading was chosen after run 1 failed, so run 2 is reported beside run 1,
  not in place of it, and its checks are counted apart. The calibration is valid only if the 10 k and
  100 kHz markers fit within 0.5 dB and the 1 MHz marker within 0.5 dB; otherwise P1-P4 are not scored.

    python3 validation/v11j_wu2021.py [--plot] [--bw3db]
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

FREF, DB2 = 153.6e6, 20 * math.log10(2)
MK_F = [1e4, 1e5, 1e6, 1e7]
MK = [m + DB2 for m in (-112.07, -119.54, -122.52, -149.00)]      # referred to the VCO
FV = [5200, 5400, 5600, 5800, 6000, 6200, 6400, 6600, 6800, 7000]
RR = [84, 80, 81, 83, 86, 81, 86, 85, 88, 93]
NORR = [259, 226, 167, 121, 96, 85, 87, 107, 119, 117]
KSLOPE, BITS, KVCO, GM, FC, FZR = 5e9, 10, 100e6, 1e-5, 1.2e6, 0.25
L_XO, F_XO = -160.0, 76.8e6
SIG_XO = math.sqrt(2 * 10 ** (L_XO / 10) / (2 * math.pi * F_XO) ** 2 * FREF / 2)        # 257 fs per sample
SIG_DTC = math.sqrt(10 ** (-162 / 10) * FREF / (2 * math.pi * FREF) ** 2)                # 102 fs per edge
JIT_VCO = math.sqrt(10 ** ((-149.6 + DB2) / 10) * 1e14 / 6.2e9 ** 3)                     # 1.35 fs
A2 = -16 / 1024                                                                          # 4 LSB pp bow
CORNERS = {"A": dict(fsr=320e-12, rng=100e-12), "B": dict(fsr=338e-12, rng=30e-12)}
SETTLE = 100_000


def ratio_3db(kp, fzr=FZR):
    """f(-3 dB of the closed loop) / f(open-loop crossover) for L(s) = wc Z(s) / (R s), Z = (R + 1/sC1) || 1/sC2."""
    wc = 1.0
    r, c1, c2 = 1.0, 1 / (wc * fzr), 1 / (kp * wc)
    w = np.logspace(-2, 2, 40001)
    s = 1j * w
    z = (r + 1 / (s * c1)) / (1 + s * c2 * (r + 1 / (s * c1)))
    L = wc * z / (r * s)
    H = np.abs(L / (1 + L))
    return w[np.nonzero(H >= 1 / math.sqrt(2))[0][-1]]


def build(fv, p, rr, corner, one_core=False, pnc=300_000, seed=1):
    FC = p.get("fc", globals()["FC"])
    c = CORNERS[corner]
    nbar0 = fv * 1e6 / FREF
    nint = int(nbar0)
    frac = (round((nbar0 - nint) * 2 ** 25) | 1) / 2 ** 25 if rr else (round((nbar0 - nint) * 2 ** 24) | 1) / 2 ** 24
    f0 = (nint + frac) * FREF
    g = (1 / f0) / c["fsr"]
    kvco_p = 2 * math.pi * f0 * FC / KSLOPE
    r = kvco_p / (KVCO * GM)
    c1 = 1 / (2 * math.pi * FC * FZR * r)
    c2 = 1 / (2 * math.pi * p["kp"] * FC * r)
    vcm = KSLOPE * c["rng"]                     # linear span vcm +- KSLOPE * rng, i.e. +- rng in time
    dsm = ("dsm", "dsm_half", {"n_int": nint, "frac": frac, "order": 2, "bits": 24}) if rr else \
          ("dsm", "dsm", {"n_int": nint, "frac": frac, "order": 2, "bits": 24})
    jit = JIT_VCO * (math.sqrt(2) if one_core else 1.0)       # same period jitter on every channel
    blocks = [("ref", "reference", {"pn_dbc": -400}),
              ("en", "edge_noise", {"sigma": p["sig"], "h": p["h"], "gamma": 1.0}),
              dsm,
              ("lms", "lms", {"mu1": 2 ** -18, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 0}),
              ("dtc", "dtc", {"fsr": c["fsr"], "bits": BITS, "gain": g, "offset": 0.5, "a2": A2, "a3": 0.0,
                              "sat": 1, "jitter": SIG_DTC}),
              ("spd", "ramp_spd", {"kslope": KSLOPE, "vcm": vcm, "vmax": 2 * vcm, "cs1": 200e-15, "cs2": 200e-15}),
              ("gm", "gm", {"gm": GM, "vref": vcm, "imax": 1e-3}),
              ("core", "lf_vco", {"tp": 0.0, "r": r, "c1": c1, "c2": c2, "r3": 0.0, "c3": 0.0, "f0": f0,
                                  "kvco": KVCO, "v0": 0.5, "jitter": jit, "phi0": 0.5}),
              ("bbpd", "bbpd", {"sigma": 0.0})]
    wires = [("ref.t", "en.t"), ("en.t_n", "dtc.t"), ("dsm.qnext", "lms.qacc"), ("bbpd.e", "lms.e"),
             ("lms.d", "dtc.code"), ("dtc.t_d", "spd.ref"), ("core.t", "spd.div"), ("spd.v", "gm.v"),
             ("gm.i", "core.i"), ("dsm.N", "core.N"), ("dtc.t_d", "bbpd.ref"), ("core.t", "bbpd.div")]
    return diagram(blocks, wires, fref=FREF, cycles=pnc + SETTLE, pn_cycles=pnc, seed=seed)


def job(args):
    fv, p, rr, corner, one_core = args
    r = run(build(fv, p, rr, corner, one_core), library())
    f, L, _, f0 = phase_noise(r.edges["core"], 1e3, 100e6)

    def jit(lo, hi):
        m = (f >= lo) & (f <= hi)
        return math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * f0)
    return dict(fv=fv, rr=rr, corner=corner, one=one_core, j40=jit(1e4, 40e6), j100=jit(1e4, 100e6),
                mk=markers(f, L, MK_F), f=f, L=L)


BW3DB = False


def _fit(kp):
    p = dict(kp=kp, sig=SIG_XO * 1.4, h=4e-28)
    if BW3DB:
        p["fc"] = FC / ratio_3db(kp)
    for _ in range(4):
        o = job((6200, p, True, "A", False))
        e = [t - m for t, m in zip(MK, o["mk"])]
        sig_ex2 = max(p["sig"] ** 2 * 10 ** (e[1] / 10) - 0.0, SIG_XO ** 2)       # never below the XO alone
        p = dict(p, h=p["h"] * 10 ** (e[0] / 10), sig=math.sqrt(sig_ex2))
    o = job((6200, p, True, "A", False))
    return p, o


def _set_mode(v):
    global BW3DB
    BW3DB = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--bw3db", action="store_true")
    a = ap.parse_args()
    global BW3DB
    BW3DB = a.bw3db
    tag = "_bw3db" if a.bw3db else ""
    t0 = time.time()
    if a.bw3db:
        print("  run 2: 1.2 MHz read as the closed-loop -3 dB bandwidth; crossover per C2 pole: "
              + ", ".join(f"{k:.1f} fc -> {FC / ratio_3db(k) / 1e6:.3f} MHz" for k in (1.5, 2.0, 3.0, 4.0, 6.0)))
    print(f"=== V11j  Wu et al., JSSC 2021 (journal values): BW {FC / 1e6:.1f} MHz, XO {SIG_XO * 1e15:.0f} fs/edge, "
          f"DTC {SIG_DTC * 1e15:.0f} fs/edge, VCO {JIT_VCO * 1e15:.2f} fs/period")
    grid = [1.5, 2.0, 3.0, 4.0, 6.0]
    with Pool(5, initializer=_set_mode, initargs=(BW3DB,)) as pool:
        fits = pool.map(_fit, grid)
    best = None
    for kp, (p, o) in zip(grid, fits):
        e = [t - m for t, m in zip(MK, o["mk"])]
        print(f"  C2 pole {kp:.1f} fc: white {p['sig'] * 1e15:.0f} fs (XO {SIG_XO * 1e15:.0f}), 1/f h {p['h']:.3g} -> marker err "
              + " ".join(f"{x:+.2f}" for x in e) + f", IPN(100M) {o['j100'] * 1e15:.1f} fs")
        if max(abs(e[0]), abs(e[1])) <= 0.5 and (best is None or abs(e[2]) < abs(best[2][2])):
            best = (p, o, e)
    p, ocal, ecal = best
    cal_ok = max(abs(x) for x in ecal[:3]) <= 0.5
    print(f"  calibration {'valid' if cal_ok else 'INVALID (1 MHz marker missed): P1-P4 reported, not scored'}")
    print(f"  frozen: C2 pole {p['kp']:.1f} fc, reference-path white {p['sig'] * 1e15:.0f} fs, 1/f h {p['h']:.3g}")
    jobs = [(6200, p, True, "A", True)]
    jobs += [(fv, p, True, "A", False) for fv in FV]
    jobs += [(fv, p, False, c, False) for c in CORNERS for fv in FV]
    with Pool(6) as pool:
        outs = pool.map(job, jobs)
    one, rr = outs[0], outs[1:11]
    nrr = {c: outs[11 + 10 * i:21 + 10 * i] for i, c in enumerate(CORNERS)}
    rows, fail = [], False

    def ck(name, good, detail, verdict=None):
        nonlocal fail
        v = verdict or ("PASS" if good else "FAIL")
        fail |= v == "FAIL"
        rows.append((name, v, detail))
        print(f"{v}  {name:58s} {detail}")

    jd, jo = ocal["j100"] * 1e15, one["j100"] * 1e15
    ck("P1 IPN dual core vs 83.4 fs (+-15 %)", abs(jd / 83.4 - 1) <= 0.15, f"{jd:.1f} fs")
    ck("P2 IPN one core vs 96.3 fs (+-10 %)", abs(jo / 96.3 - 1) <= 0.10,
       f"{jo:.1f} fs; step {20 * math.log10(jo / jd):+.2f} dB vs +1.25 dB")
    m10 = ocal["mk"][3] - DB2
    ck("P3 PN at 10 MHz vs -149.0 dBc/Hz (+-2 dB)", abs(m10 + 149.0) <= 2, f"{m10:.2f} dBc/Hz")
    jr = [o["j40"] * 1e15 for o in rr]
    jn = {c: [o["j40"] * 1e15 for o in v] for c, v in nrr.items()}
    print("  fvco (MHz)          " + " ".join(f"{x:6d}" for x in FV))
    print("  RR on   PLLSim      " + " ".join(f"{x:6.1f}" for x in jr))
    print("  RR on   measured    " + " ".join(f"{x:6.1f}" for x in RR))
    for c in jn:
        print(f"  RR off  corner {c}    " + " ".join(f"{x:6.1f}" for x in jn[c]))
    print("  RR off  measured    " + " ".join(f"{x:6.1f}" for x in NORR))
    w = max(abs(x / y - 1) for x, y in zip(jr, RR))
    ck("P4 range reduction on, 10 channels within 15 %", w <= 0.15, f"worst {w * 100:.1f} %")
    lo_i = range(FV.index(6000) + 1)
    inside = [min(jn['A'][i], jn['B'][i]) / 1.15 <= NORR[i] <= max(jn['A'][i], jn['B'][i]) * 1.15 for i in lo_i]
    ck("P5 RR off 5.2-6.0 GHz inside the A..B bracket (+-15 %)", all(inside),
       " ".join(f"{FV[i]}:{'in' if ok else 'out'}" for i, ok in zip(lo_i, inside)))
    hi_i = [FV.index(x) for x in (6600, 6800, 7000)]
    ok = {c: max(abs(jn[c][i] / NORR[i] - 1) for i in hi_i) for c in jn}
    v6 = "PASS" if all(x <= 0.15 for x in ok.values()) else ("FAIL" if all(x > 0.15 for x in ok.values()) else "OPEN")
    ck("P6 RR off 6.6-7.0 GHz within 15 % (with the full-range INL)", None,
       f"worst: A {ok['A'] * 100:.1f} %, B {ok['B'] * 100:.1f} %", verdict=v6)
    json.dump({"params": p, "cal_err_db": ecal, "ipn_dual": jd, "ipn_one": jo, "pn10M": m10, "rr_on": jr, "rr_off": jn,
               "meas_rr_on": RR, "meas_rr_off": NORR, "fvco": FV, "corners": CORNERS, "checks": rows,
               "sig_xo": SIG_XO, "sig_dtc": SIG_DTC, "jit_vco": JIT_VCO, "cal_valid": cal_ok},
              open(HERE / "results" / f"v11j_wu2021{tag}.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax[0].semilogx(ocal["f"], ocal["L"] - DB2, color="#1f6feb", lw=0.5, label=f"PLLSim dual core: {jd:.1f} fs")
        ax[0].semilogx(one["f"], one["L"] - DB2, color="#9ecbff", lw=0.5, label=f"PLLSim one core: {jo:.1f} fs")
        ax[0].plot(MK_F, [m - DB2 for m in MK], "o", color="k", mfc="white", ms=4, label="markers (10k, 100k, 1M calibrate)")
        ax[0].set(xlabel="offset (Hz)", ylabel="L(f) at 3.1 GHz (dBc/Hz)", ylim=(-160, -100),
                  title="6.2 GHz, journal loop (measured 83.4 / 96.3 fs)")
        ax[0].legend(fontsize=7, loc="lower left")
        ax[1].plot(FV, RR, "^", color="k", mfc="white", label="measured, RR on")
        ax[1].plot(FV, NORR, "v", color="#cf222e", mfc="white", label="measured, RR off")
        ax[1].plot(FV, jr, "-", color="k", lw=1.2, label="PLLSim, RR on")
        ax[1].fill_between(FV, jn["A"], jn["B"], color="#cf222e", alpha=0.25, lw=0)
        ax[1].plot(FV, jn["A"], "-", color="#cf222e", lw=1.0, label="PLLSim, RR off, A (320 ps, +-100 ps)")
        ax[1].plot(FV, jn["B"], "--", color="#cf222e", lw=1.0, label="PLLSim, RR off, B (338 ps, +-30 ps)")
        ax[1].set(xlabel="fvco (MHz)", ylabel="rms jitter 10 kHz-40 MHz (fs)", title="Fig. 18(b), journal inputs", ylim=(60, 300))
        ax[1].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(FIG / f"v11j_wu2021{tag}.png")
        print(f"plot: {FIG / f'v11j_wu2021{tag}.png'}")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, v, _ in rows if v == k) for k in ("PASS", "OPEN", "FAIL")}
    print(f"{n['PASS']} pass, {n['OPEN']} open, {n['FAIL']} fail")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
