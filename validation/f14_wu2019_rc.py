"""F14. Functional check of Wu et al., JSSC 54(5), 2019 (28 nm, 75 fs analog fractional-N sampling PLL), rebuilt with
PLLSim's RC slope sampling PD (blocks/slope_spd.py), the detector this paper describes (Sec. IV-B: "an RC charging
for ramp generation"). Loop, hand-budget noise, spur positions, the two background calibrations (KDTC, DCC)
locking through the SPD's comparator, DCC on/off, and the RC ramp's bend against an ideal linear ramp. No marker
fitting; spur levels not checked.

Model (published values unless marked "assumed"):
  ref_dbl (validation/blocks): the 104 MHz doubled reference, white per-edge noise; the measured 48.5 ps duty-cycle
     error (Sec. VI, "according to the calibration results") as a delay of every other edge (assumed: the paper
     gives the error, not which edges carry it; if its 48.5 ps is the high-minus-low time difference, the edge
     offset is half that and the DCC-off penalty below smaller); h = 1 on the early edges, for the DCC
  dsm: MASH 1-1 (order 2), 24-bit word (the paper's width is not given)
  lms: g1 = KDTC from the SPD comparator's sign (spd.e); gdc * h = the DCC (dcc_comp), same comparator
  dtc: 10 b, LSB 642 fs (measured), gain = offset = T_vco / fsr, sat on
  slope_spd: RC ramp from 0 toward 1 V (assumed supply) with K_slope = 5 GV/s at the 0.5 V lock level: r = 500 ohm,
     tau = 100 ps, t_res = 69 ps; CS1 = CS2 = 200 fF (Sec. V-B)
  gm + lf_vco: V6's P+I loop: the proportional path sets the open-loop crossover K_slope K_VCO_P / (2 pi f0) = 600 kHz
     (Sec. II), zero at BW/4 (assumed), gm 10 uA/V and K_VCO 100 MHz/V (assumed; only their ratios matter here);
     the paper's extra RC pole and eq. (7)'s R2C2 term are not modelled
  channels: 6.33 GHz (N = 60.865, Fig. 13) and the near-integer 6240.1 MHz (60 fref + 100 kHz, Fig. 15)
Hand noise sources (paper numbers or formulas only; the crystal's noise is not published):
  reference path: the DTC's -160 dBc/Hz floor target (Sec. V-A) at 104 MHz -> 156 fs per edge, put on the reference
     edge (the same at the PD)
  DTC quantization: 642 fs / sqrt(12) = 185 fs (truncation of the code; white)
  SPD kT/C: the RC ramp's kT/CS1 plus the sharing switch's kT (1/CS1 + 1/CS2) = 3 kT / 200 fF over 5 GV/s -> 50 fs
  VCO: -125 dBc/Hz at 1 MHz (Sec. V-B), white FM -> 1.12 fs period jitter at 6.33 GHz
  total white at the PD 247 fs -> -120.3 dBc/Hz in band at 6.33 GHz (measured: -115 at 400 kHz)
Expected before the first run: the RC ramp's noise is kT/CS1 whatever t_res, the value V6's linear ramp_spd used, so
  the calibrated runs should land near V6's (57.7 / 76.9 fs against the measured 74.2 / 96.2 fs) and the SPD
  share near V6's 6.3 %. Swapping the SPD cannot close V6's gap (non-white reference noise close in, unpublished
  loop shape). New here: KDTC and DCC calibrated through the SPD comparator, and the RC bend.
Checks, tolerances fixed before the first run:
  B1 loop: measured |H| (cross-spectrum of the reference noise and the output) within 0.3 dB of the hand loop in band
     (10-200 kHz); -3 dB and crossover within 10 % of the hand loop's (616 kHz crossover, 786 kHz -3 dB)
  B2 loop vs paper: crossover within 15 % of 600 kHz (the paper's K_SPD K_VCO_P / N is the proportional path's
     open-loop crossover); -3 dB reported
  N1 PLLSim vs hand budget, same sources: PN at 100 kHz, 1 MHz, 10 MHz within 1 dB; rms jitter 10 kHz-10 MHz within
     10 %
  N2 chip comparison (reported): reference-path floor set by hand so the hand budget gives -115 dBc/Hz at 400 kHz
     (319 fs per edge, -153.8 dBc/Hz at 104 MHz; V6's one-point calibration, done analytically here), the same per-
     edge jitter at 52 MHz; rms jitter 10 kHz-10 MHz against 74.2 / 96.2 fs; Fig. 13 markers. Also reported: the
     paper's "QN 10 dB below the thermal noise" against this split (4.8 dB with plain truncation)
  N2b doubler: IPN improvement 52 -> 104 MHz against the measured 2.26 dB within 1 dB (as V6)
  N3 SPD share: the SPD's three sources (ramp reset, resistor, sharing; net of the deterministic run, cycle by
     cycle) under 10 % of the calibrated IPN (paper: SPD + GM + MMDIV < 10 % over 10 kHz-200 MHz; here 10 kHz-52 MHz,
     the per-cycle record's band, where the VCO beyond 52 MHz would only lower the share)
  S1 spur positions, near-integer channel, DTC bow of 1 LSB over the 2 T_vco code span (a2 = 0.0169; paper Fig. 11:
     ~1 LSB): lines at 100 and 200 kHz
  L1 KDTC: g1 started at 0.5 (the paper simulates up to +-80 %) settles to 1 within 1 % (paper: "within 1%");
     settling time reported (paper: < 50 us)
  L2 DCC: with the 48.5 ps duty error, gdc settles to delta / T_vco = 0.307 within 2 %; settling time reported
     (paper: within 20 us)
  T1 DCC on/off, 48.5 ps duty error, g1 from 0.5. On: g1 within 1 %, gdc within 2 %, alternating part of the PD time
     error under 1 ps, jitter 10 kHz-10 MHz within 10 % of the run without a duty error. Off: the alternating part
     within 10 % of delta / 2 = 24.25 ps, |g1 - 1| larger than with the DCC on, and jitter higher (ratio reported)
  R1 RC bend: noise off, the DTC code straight from the DSM at the ideal gain, 1 LSB bow: the RC slope_spd's
     deterministic jitter within 1 % of an ideal linear ramp's (validation/blocks/ramp_spd, same 5 GV/s, same
     two-stage sampler), at 6.33 GHz and at the near-integer channel. Reported: the same with the DTC off (no QE
     cancellation), where the SPD spans the whole MASH error and the bend matters.

Record. Run 1 (2026-11-22) kept as it came out: 7 checks pass, 3 fail (B1, N1, R1), 3 rows reported. The reads after
  it (python3 validation/f14_wu2019_rc.py --diag, results/f14_wu2019_rc_diag.log) are labelled post-hoc and change
  no verdict:
  - B1 FAIL: -3 dB 876 vs 786 kHz (+11 %), in band +0.30 dB, crossover 569 vs 617 kHz. Post-hoc: scatter of the
    2^18-cycle record, not the loop: seed 2 gives 739 kHz and -0.41 dB (the other side); a 2^20-cycle record
    787 vs 786 kHz, +0.02 dB, crossover 598 kHz; the linear ramp_spd gives the same as the RC ramp (874 kHz). The
    tolerance was tighter than this record supports.
  - N1 FAIL: PLLSim 3.4 / 1.5 / 0.8 dB under the hand budget at 100k / 1M / 10M, jitter 42.6 vs 49.6 fs. Post-hoc:
    the hand budget's white DTC quantization (LSB / sqrt(12), 27.9 fs) is an upper bound here. With the code
    straight from the MASH and no dither, the truncation follows the accumulator's ramp: 118 lines and a floor
    ~14 dB under white in band, 11.0 fs in all; with that term the hand budget is 42.5 fs (+0.2 %). With the LMS
    running (g1, gdc moving the code every cycle) it is partly whitened: 18.8 fs, ~4 dB under white in band,
    25 lines. N2's analytic calibration assumed white, so PLLSim's 400 kHz floor sits 0.6 dB under -115 dBc/Hz.
  - R1 FAIL: +0.97 % (6.33 GHz) and +1.13 % (near-integer): a real RC effect, measured against a tight limit.
    Post-hoc: the bend turns the ps-level DTC residual (truncation and bow) into a term ~r^2 / (2 tau), 2.7 fs and
    8.5 fs added in power; on the calibrated 6.33 GHz total (59.3 fs; the near-integer channel has no calibrated
    run) that is 0.1 % and 1 %, so Wu et al.'s "negligible" holds at the chip level, while the 1 % limit on the
    deterministic jitter alone was just too tight at the near-integer channel. With the DTC off the bend matters:
    723 fs (linear) -> 1030 fs (RC).
  - N3 (pass, 1.6 %): counted as V6 did, with the deterministic part left in the SPD-only run, it is 5.8 %, against
    V6's 6.3 %; V6's share included the DTC truncation.
  - L1 / L2 settle in 59 / 65 us: set by the chosen step sizes (2^-12), not by the paper's (50 / 20 us).

    python3 validation/f14_wu2019_rc.py [--plot] [--diag]
"""
import argparse
import json
import math
import time

import numpy as np

import functional as fn
from bbpll import discrete_jitter, lib_bb, markers, pn, resolution
from common import FIG, HERE, diagram, plot_setup
from pllsim import run

KT = fn.KB * 300.0
FREF = 104e6
F_MAIN, F_NEAR = 6.33e9, 60 * 104e6 + 100e3
KSLOPE, CS = 5e9, 200e-15
FC, FZR, KVCO, GM = 600e3, 0.25, 100e6, 1e-5
LSB, BITS = 642e-15, 10
DELTA = 48.5e-12
A2 = 0.0169                                    # 1 LSB bow over x in 0 .. 2 T_vco / fsr
SIG_REF = math.sqrt(1e-16 * FREF) / (2 * math.pi * FREF)
SIG_Q = LSB / math.sqrt(12)
SIG_KTC = math.sqrt(3 * KT / CS) / KSLOPE
SETTLE_FROZEN, SETTLE_LMS, NA = 20_000, 100_000, 2 ** 18
MEAS = {104e6: 74.2, 52e6: 96.2}
MARKERS = {104e6: [(1e4, -106.67), (1e5, -112.56), (2e5, -114.01), (4e5, -115.06), (1e6, -118.01), (1e7, -141.68)],
           52e6: [(1e4, -103.77), (1e5, -109.89), (2e5, -111.48), (4e5, -111.72), (1e6, -117.99), (1e7, -141.78)]}


def channel(fv, fref):
    nbar = fv / fref
    nint = int(nbar)
    frac = (round((nbar - nint) * 2 ** 24) | 1) / 2 ** 24
    return nint, frac, (nint + frac) * fref


def jit_vco(f0):
    return math.sqrt(10 ** (-125 / 10) * 1e12 / f0 ** 3)          # white FM: L = f0^3 s^2 / f^2


def loop_values(f0):
    kvco_p = 2 * math.pi * f0 * FC / KSLOPE
    r = kvco_p / (KVCO * GM)
    return r, 1 / (2 * math.pi * FC * FZR * r)


def pn_dbc(sig, fref):
    return 10 * math.log10((sig * 2 * math.pi * fref) ** 2 / fref)


def build(fv=F_MAIN, fref=FREF, sig_ref=SIG_REF, delta=0.0, vco=True, spd_noise=True, a2=0.0, pd="rc",
          lms=None, dtc_on=True, settle=SETTLE_FROZEN, seed=1):
    """One Wu 2019 diagram. lms: None = DTC code straight from the DSM at the ideal gain (no LMS), else a dict of
    lms parameters (g1_0, mu1, mudc). pd: 'rc' (slope_spd) or 'lin' (the ideal linear ramp_spd, no comparator)."""
    nint, frac, f0 = channel(fv, fref)
    r, c1 = loop_values(f0)
    fsr = LSB * 2 ** BITS
    g = (1 / f0) / fsr
    if pd == "rc":
        spd = ("spd", "slope_spd", {"r": 0.5 / (KSLOPE * CS), "cs": CS, "ch": CS, "v0": 0.0, "vdd": 1.0, "vth": 0.5,
                                    "temp": 300.0 if spd_noise else 0.0})
    else:
        spd = ("spd", "ramp_spd", {"kslope": KSLOPE, "vcm": 0.5, "vmax": 1.0, "cs1": CS, "cs2": CS,
                                   "ktc": 1.0 if spd_noise else 0.0})
    blocks = [("ref", "ref_dbl", {"pn_dbc": pn_dbc(sig_ref, fref) if sig_ref > 0 else -400, "delta": delta}),
              ("dsm", "dsm", {"n_int": nint, "frac": frac, "order": 2, "bits": 24}),
              ("dtc", "dtc", {"fsr": fsr, "bits": BITS, "gain": g if dtc_on else 0.0, "offset": g, "a2": a2,
                              "a3": 0.0, "sat": 1}),
              spd,
              ("gm", "gm", {"gm": GM, "vref": 0.5, "imax": 1e-3}),
              ("core", "lf_vco", {"tp": 0.0, "r": r, "c1": c1, "c2": 0.0, "r3": 0.0, "c3": 0.0, "f0": f0, "kvco": KVCO,
                                  "v0": 0.5, "jitter": jit_vco(f0) if vco else 0.0, "phi0": 0.5}),
              ("pref", "probe", {}), ("pdtc", "probe", {}), ("pdiv", "probe", {})]
    wires = [("ref.t", "dtc.t"), ("dtc.t_d", "spd.ref"), ("core.t", "spd.div"), ("spd.v", "gm.v"), ("gm.i", "core.i"),
             ("dsm.N", "core.N"), ("ref.t", "pref.t"), ("dtc.t_d", "pdtc.t"), ("core.t", "pdiv.t")]
    if lms is None:
        wires.append(("dsm.qnext", "dtc.code"))
    else:
        blocks.append(("lms", "lms", {"mu1": lms.get("mu1", 0.0), "mudc": lms.get("mudc", 0.0), "g1_0": lms.get("g1_0", 1.0),
                                      "gdc_0": 0.0, "start": 1000}))
        wires += [("dsm.qnext", "lms.qacc"), ("spd.e", "lms.e"), ("ref.h", "lms.h"), ("lms.d", "dtc.code")]
    return diagram(blocks, wires, fref=fref, cycles=settle + NA, pn_cycles=1000, seed=seed), f0


def job(tag, settle=SETTLE_FROZEN, **kw):
    d, f0 = build(settle=settle, **kw)
    fref = d["sim"]["fref"]
    r = run(d, lib_bb())
    sg = r.signals
    x = np.asarray(sg["pref.x"][-NA:])
    yraw = np.asarray(sg["pdiv.x"][-NA:]) - np.asarray(sg["dsm.qnext"][-NA:]) / f0    # VCO phase error per cycle (s)
    epd = np.asarray(sg["pdiv.x"][-NA:]) - np.asarray(sg["pdtc.x"][-NA:])             # PD time error per cycle (s)
    k = np.arange(len(sg["pdiv.x"]))[-NA:]
    alt = float(abs(np.mean(np.where(k % 2, -1.0, 1.0) * (epd - epd.mean()))))
    o = dict(tag=tag, f0=f0, fref=fref, alt=alt, y=yraw)
    if "lms.g1" in sg:
        o.update(g1=np.asarray(sg["lms.g1"]), gdc=np.asarray(sg["lms.gdc"]))
    del r, sg
    f, L, _ = pn(yraw, fref, f0, 1e3, fref / 2)
    res = resolution(len(yraw), fref)

    def jit(lo, hi):
        m = (f >= lo) & (f <= hi)
        return math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * f0)
    jd, lines = discrete_jitter(f, L, res, f0)
    o.update(f=f, L=L, j10=jit(1e4, 1e7), jall=jit(1e4, fref / 2), res=res,
             lines=[(float(a), float(b)) for a, b in lines], x=x)
    return o


def hand_H(f, f0, fref):
    """Hand loop: L(s) = KSLOPE gm KVCO Z(s) / (f0 s) x charge-share IIR x hold (hold and VCO integrator together are
    the one-cycle loop delay; F11's form, without the C2 pole)."""
    r, c1 = loop_values(f0)
    s = 2j * math.pi * f
    T = 1 / fref
    zm1 = np.exp(-s * T)
    lam = 0.5
    Lg = KSLOPE * GM * KVCO * (r + 1 / (s * c1)) / (f0 * s) * lam / (1 - (1 - lam) * zm1) * (1 - zm1) / (s * T)
    return Lg / (1 + Lg)


def sig_ref_cal(f0):
    """Reference-path jitter per edge that makes the hand budget -115 dBc/Hz at 400 kHz (104 MHz)."""
    h = hand_H(np.array([4e5]), f0, FREF)[0]
    s_osc = f0 * jit_vco(f0) ** 2 / (2 * math.pi ** 2 * 4e5 ** 2) * abs(1 - h) ** 2
    s_need = 10 ** (-115 / 10) * 2 / (2 * math.pi * f0) ** 2
    sig_in2 = (s_need - s_osc) * FREF / (2 * abs(h) ** 2)
    return math.sqrt(sig_in2 - SIG_Q ** 2 - SIG_KTC ** 2)


def jit_of(y, fref, f0, lo=1e4, hi=None):
    f, L, _ = pn(y, fref, f0, 1e3, fref / 2)
    m = (f >= lo) & (f <= (hi or fref / 2))
    return math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * f0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--diag", action="store_true", help="the post-hoc reads of the docstring's record")
    a = ap.parse_args()
    if a.diag:
        diagnostics()
        return 0
    t0 = time.time()
    _, _, f0m = channel(F_MAIN, FREF)
    sig_in = math.sqrt(SIG_REF ** 2 + SIG_Q ** 2 + SIG_KTC ** 2)
    scal = sig_ref_cal(f0m)
    print(f"=== F14 Wu JSSC 2019 with the RC slope_spd: white at the PD {sig_in * 1e15:.0f} fs (reference path "
          f"{SIG_REF * 1e15:.0f}, quantization {SIG_Q * 1e15:.0f}, kT/C {SIG_KTC * 1e15:.1f}), VCO {jit_vco(f0m) * 1e15:.2f} fs/"
          f"period; calibrated reference path {scal * 1e15:.0f} fs ({pn_dbc(scal, FREF):.2f} dBc/Hz at 104 MHz)")
    lms_on = dict(g1_0=0.5, mu1=2 ** -12, mudc=2 ** -12)
    jobs = [("main", {}),
            ("cal104", dict(sig_ref=scal)),
            ("cal52", dict(fref=52e6, sig_ref=scal)),
            ("spd104", dict(sig_ref=0.0, vco=False)),
            ("det104", dict(sig_ref=0.0, vco=False, spd_noise=False)),
            ("near", dict(fv=F_NEAR, a2=A2, lms=dict(g1_0=1.0, mu1=2 ** -14), settle=SETTLE_LMS)),
            ("lms nodc", dict(lms=lms_on, settle=SETTLE_LMS)),
            ("dcc on", dict(delta=DELTA, lms=lms_on, settle=SETTLE_LMS)),
            ("dcc off", dict(delta=DELTA, lms=dict(lms_on, mudc=0.0), settle=SETTLE_LMS))]
    for pd in ("rc", "lin"):
        for ch, fv in (("main", F_MAIN), ("near", F_NEAR)):
            jobs.append((f"r1 {pd} {ch}", dict(fv=fv, pd=pd, a2=A2, sig_ref=0.0, vco=False, spd_noise=False)))
        jobs.append((f"r1 {pd} nodtc", dict(pd=pd, sig_ref=0.0, vco=False, spd_noise=False, dtc_on=False)))
    outs = {}
    for tag, kw in jobs:                                   # one run at a time (low RAM)
        o = job(tag, **kw)
        if tag not in ("main", "cal104", "cal52", "near", "lms nodc", "dcc on", "dcc off"):
            o.pop("f"), o.pop("L"), o.pop("x")
        outs[tag] = o
        print(f"  ran {tag} ({time.time() - t0:.0f} s)", flush=True)
    rows = []

    def ck(name, ok, shown, verdict=None):
        vv = verdict or ("PASS" if ok else "FAIL")
        rows.append((name, vv, shown))
        print(f"{vv}  {name:70s} {shown}")

    # ---- loop
    m = outs["main"]
    fh, H = fn.xfer(m["x"], m["y"], FREF)
    Hh = hand_H(fh, f0m, FREF)
    b3, bc, inb = fn.bw(fh, H, Hh, inband=(10e3, 200e3))
    h3, hc = fn.bw_hand(fh, Hh)
    ck("B1 |H| vs hand in band (10-200 kHz) within 0.3 dB; -3 dB, crossover within 10 %",
       abs(inb) <= 0.3 and abs(b3 / h3 - 1) <= 0.1 and abs(bc / hc - 1) <= 0.1,
       f"in band {inb:+.2f} dB; -3 dB {b3 / 1e3:.0f} vs {h3 / 1e3:.0f} kHz; crossover {bc / 1e3:.0f} vs {hc / 1e3:.0f} kHz")
    ck("B2 PLLSim crossover vs paper ~600 kHz (15 %); -3 dB reported", abs(bc / 600e3 - 1) <= 0.15,
       f"crossover {bc / 1e3:.0f} kHz, -3 dB {b3 / 1e3:.0f} kHz")
    # ---- noise vs hand
    f, L = m["f"], m["L"]
    Lh, jh = fn.hand_budget(f, hand_H(f, f0m, FREF), sig_in, f0m, FREF, jit_vco(f0m), 1e4, 1e7)
    mk, mh = markers(f, L, [1e5, 1e6, 1e7]), markers(f, Lh, [1e5, 1e6, 1e7])
    dm = [p - q for p, q in zip(mk, mh)]
    ck("N1 PLLSim vs hand: PN at 100k / 1M / 10M within 1 dB, jitter 10k-10M within 10 %",
       max(abs(v) for v in dm) <= 1 and abs(m["j10"] / jh - 1) <= 0.1,
       "PN diff " + " ".join(f"{v:+.2f}" for v in dm) + f" dB; jitter {m['j10'] * 1e15:.1f} vs hand {jh * 1e15:.1f} fs")
    # ---- chip
    cal = {104e6: outs["cal104"], 52e6: outs["cal52"]}
    gaps = {}
    for fr, o in cal.items():
        fm = [p for p, _ in MARKERS[fr]]
        sim = markers(o["f"], o["L"], fm)
        gaps[fr] = [q - s for (_, q), s in zip(MARKERS[fr], sim)]
        ck(f"N2 chip, {'doubler 104' if fr == 104e6 else 'no doubler 52'} MHz (reported)", None,
           f"jitter 10k-10M {o['j10'] * 1e15:.1f} fs vs chip {MEAS[fr]:.1f} fs (V6, linear ramp: "
           f"{57.7 if fr == 104e6 else 76.9} fs); chip minus PLLSim at " +
           ", ".join(f"{p / 1e3:g}k {g:+.1f}" for p, g in zip(fm, gaps[fr])) + " dB", verdict="INFO")
    qn_db = 10 * math.log10((scal ** 2 + SIG_KTC ** 2) / SIG_Q ** 2)
    print(f"  paper: DTC QN ~10 dB below the thermal noise; with plain truncation and the calibrated reference path "
          f"it is {qn_db:.1f} dB below")
    g_sim = 20 * math.log10(cal[52e6]["j10"] / cal[104e6]["j10"])
    g_meas = 20 * math.log10(96.2 / 74.2)
    ck("N2b doubler IPN improvement vs measured 2.26 dB (1 dB)", abs(g_sim - g_meas) <= 1.0, f"{g_sim:.2f} dB")
    det, spd = outs["det104"]["y"], outs["spd104"]["y"]
    j_spd = jit_of(spd - det, FREF, f0m)
    j_tot = cal[104e6]["jall"]
    share = (j_spd / j_tot) ** 2
    ck("N3 SPD share of the calibrated IPN (10 kHz-52 MHz) under 10 %", share < 0.10,
       f"{share * 100:.1f} % ({j_spd * 1e15:.1f} of {j_tot * 1e15:.1f} fs; V6 6.3 %)")
    # ---- spurs
    dfo = F_NEAR - 60 * FREF
    nr = outs["near"]
    hit = fn.lines_near(nr["lines"], [dfo, 2 * dfo, 3 * dfo], 3 * nr["res"])
    ck("S1 near-integer 6240.1 MHz, 1 LSB bow: lines at 100 and 200 kHz", all(h_ is not None for h_ in hit[:2]),
       "found " + ", ".join("-" if h_ is None else f"{h_[0] / 1e3:.1f} kHz" for h_ in hit) + "; strongest lines " +
       ", ".join(f"{fl / 1e3:.1f}" for fl, _ in sorted(nr["lines"], key=lambda t: -t[1])[:4]) + " kHz")
    # ---- calibrations
    T = 1 / FREF
    g_hand_dc = DELTA * f0m

    def lms_end(o):
        k0 = 1000
        kset, gf = fn.settle(o["g1"], k0)
        out = dict(g1=float(np.mean(o["g1"][-NA:])), t_g1=(kset - k0) * T)
        if np.any(o["gdc"] != 0):
            ks2, _ = fn.settle(o["gdc"], k0)
            out.update(gdc=float(np.mean(o["gdc"][-NA:])), t_gdc=(ks2 - k0) * T)
        else:
            out.update(gdc=0.0, t_gdc=float("nan"))
        return out
    e_no, e_on, e_off = (lms_end(outs[t]) for t in ("lms nodc", "dcc on", "dcc off"))
    ck("L1 KDTC: g1 from 0.5 settles to 1 within 1 % (no duty error)", abs(e_no["g1"] - 1) <= 0.01,
       f"final {e_no['g1']:.4f}, settled (1 % band) in {e_no['t_g1'] * 1e6:.0f} us (paper: < 50 us)")
    ck("L2 DCC: gdc settles to delta / T_vco = 0.307 within 2 %", abs(e_on["gdc"] / g_hand_dc - 1) <= 0.02,
       f"final {e_on['gdc']:.4f} vs {g_hand_dc:.4f}, settled in {e_on['t_gdc'] * 1e6:.0f} us (paper: 20 us)")
    jn, jon, joff = (outs[t]["j10"] for t in ("lms nodc", "dcc on", "dcc off"))
    on_ok = (abs(e_on["g1"] - 1) <= 0.01 and abs(e_on["gdc"] / g_hand_dc - 1) <= 0.02 and outs["dcc on"]["alt"] < 1e-12
             and abs(jon / jn - 1) <= 0.10)
    off_ok = (abs(outs["dcc off"]["alt"] / (DELTA / 2) - 1) <= 0.10 and abs(e_off["g1"] - 1) > abs(e_on["g1"] - 1)
              and joff > jon)
    ck("T1 DCC on: g1, gdc settle; alternating PD error < 1 ps; jitter within 10 % of no duty error", on_ok,
       f"g1 {e_on['g1']:.4f}, gdc {e_on['gdc']:.4f}, alternating {outs['dcc on']['alt'] * 1e15:.0f} fs, jitter "
       f"{jon * 1e15:.1f} vs {jn * 1e15:.1f} fs")
    ck("T1 DCC off: alternating PD error ~ delta/2 (10 %); g1 worse and jitter higher than DCC on", off_ok,
       f"alternating {outs['dcc off']['alt'] * 1e12:.2f} ps (delta/2 = {DELTA / 2 * 1e12:.2f}); g1 {e_off['g1']:.4f}; "
       f"jitter {joff * 1e15:.1f} fs = {joff / jon:.2f} x DCC on")
    # ---- RC bend
    r1 = {t: outs[t]["j10"] for t in outs if t.startswith("r1")}
    dev = {ch: r1[f"r1 rc {ch}"] / r1[f"r1 lin {ch}"] - 1 for ch in ("main", "near")}
    ck("R1 RC bend: deterministic jitter within 1 % of an ideal linear ramp (6.33 GHz, near-integer)",
       all(abs(v) <= 0.01 for v in dev.values()),
       f"6.33 GHz {r1['r1 rc main'] * 1e15:.2f} vs {r1['r1 lin main'] * 1e15:.2f} fs ({dev['main'] * 100:+.2f} %); "
       f"near-integer {r1['r1 rc near'] * 1e15:.2f} vs {r1['r1 lin near'] * 1e15:.2f} fs ({dev['near'] * 100:+.2f} %)")
    ck("R1 with the DTC off (reported): RC vs linear ramp, the SPD spanning the MASH error", None,
       f"{r1['r1 rc nodtc'] * 1e15:.0f} fs (RC) vs {r1['r1 lin nodtc'] * 1e15:.0f} fs (linear)", verdict="INFO")

    out = dict(rows=rows, bw=dict(pllsim_3db=b3, pllsim_cross=bc, hand_3db=h3, hand_cross=hc, inband_db=inb),
               noise=dict(sig_in=sig_in, j=m["j10"], j_hand=jh, pn=mk, pn_hand=mh,
                          cal=dict(sig_ref=scal, j104=cal[104e6]["j10"], j52=cal[52e6]["j10"], gaps={str(int(k)): v for k, v in gaps.items()},
                                   doubler_db=g_sim, qn_below_db=qn_db),
                          spd_share=share, j_spd=j_spd, j_tot=j_tot),
               spurs=nr["lines"][:8], lms=dict(nodc=e_no, dcc_on=e_on, dcc_off=e_off, gdc_hand=g_hand_dc),
               dcc=dict(alt_on=outs["dcc on"]["alt"], alt_off=outs["dcc off"]["alt"], j_nodc=jn, j_on=jon, j_off=joff),
               r1=r1, seconds=time.time() - t0)
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "results" / "f14_wu2019_rc.json", "w"), indent=1, default=float)
    print("all passed" if all(v != "FAIL" for _, v, _ in rows) else "FAILURES")
    if a.plot:
        figure(outs, fh, H, Hh, f0m, Lh, jh)
    return 0 if all(v != "FAIL" for _, v, _ in rows) else 1


def diagnostics():
    """Post-hoc reads after run 1 (labelled, reported apart; no verdict changes): B1's record length, N1's
    quantization term, N3 against V6's way of counting, R1's bend in power."""
    global NA
    _, _, f0m = channel(F_MAIN, FREF)
    rows = {}
    for tag, kw, na in (("B1 run 1, seed 2", dict(seed=2), 2 ** 18), ("B1 4x record", {}, 2 ** 20)):
        NA = na
        o = job(tag, **kw)
        fh, H = fn.xfer(o["x"], o["y"], FREF)
        Hh = hand_H(fh, f0m, FREF)
        b3, bc, inb = fn.bw(fh, H, Hh, inband=(10e3, 200e3))
        h3, hc = fn.bw_hand(fh, Hh)
        rows[tag] = dict(inband_db=inb, f3db=b3, cross=bc, hand_3db=h3, hand_cross=hc)
        print(f"  {tag}: in band {inb:+.2f} dB, -3 dB {b3 / 1e3:.0f} (hand {h3 / 1e3:.0f}), crossover {bc / 1e3:.0f} "
              f"(hand {hc / 1e3:.0f}) kHz")
    NA = 2 ** 18
    det = job("quantization only", sig_ref=0.0, vco=False, spd_noise=False)
    f, L = det["f"], det["L"]
    Lw = 10 * np.log10((2 * math.pi * f0m) ** 2 * SIG_Q ** 2 / FREF * np.abs(hand_H(f, f0m, FREF)) ** 2)
    m = (f >= 1e4) & (f <= 1e7)
    jw = math.sqrt(2 * np.trapezoid(10 ** (Lw[m] / 10), f[m])) / (2 * math.pi * f0m)
    at = [2e4, 1e5, 1e6]
    sim_q = markers(f, L, at)
    print(f"  N1: DTC truncation alone: {det['j10'] * 1e15:.1f} fs (white LSB/sqrt(12) by hand: {jw * 1e15:.1f} fs); "
          f"floor at 20k / 100k / 1M " + " / ".join(f"{s:.1f}" for s in sim_q) + " vs white " +
          " / ".join(f"{np.interp(x, f, Lw):.1f}" for x in at) + f" dBc/Hz; {len(det['lines'])} lines")
    dith = job("truncation, LMS running", sig_ref=0.0, vco=False, spd_noise=False,
               lms=dict(g1_0=1.0, mu1=2 ** -12, mudc=2 ** -12), settle=SETTLE_LMS)
    print(f"  N1: DTC truncation with the LMS running (g1, gdc dithering the code every cycle; noise off): "
          f"{dith['j10'] * 1e15:.1f} fs, floor at 20k / 100k / 1M " +
          " / ".join(f"{s:.1f}" for s in markers(dith["f"], dith["L"], at)) + f" dBc/Hz; {len(dith['lines'])} lines")
    main = job("main")
    Lh, jh = fn.hand_budget(main["f"], hand_H(main["f"], f0m, FREF), math.sqrt(SIG_REF ** 2 + SIG_KTC ** 2), f0m, FREF,
                            jit_vco(f0m), 1e4, 1e7)
    jh_q = math.hypot(jh, det["j10"])
    print(f"  N1 with the measured quantization term: hand {jh_q * 1e15:.1f} fs (white sources {jh * 1e15:.1f} + "
          f"truncation {det['j10'] * 1e15:.1f} in power) vs PLLSim {main['j10'] * 1e15:.1f} fs "
          f"({(main['j10'] / jh_q - 1) * 100:+.1f} %)")
    cal = job("cal104", sig_ref=sig_ref_cal(f0m))
    spd = job("spd104", sig_ref=0.0, vco=False)
    raw = (spd["jall"] / cal["jall"]) ** 2
    print(f"  N3 counted as V6 did (SPD-only run, deterministic part left in): {raw * 100:.1f} % "
          f"({spd['jall'] * 1e15:.1f} of {cal['jall'] * 1e15:.1f} fs); net of it (the check): see the main run")
    r = {}
    for pd in ("rc", "lin"):
        for ch, fv in (("main", F_MAIN), ("near", F_NEAR)):
            r[(pd, ch)] = job(f"r1 {pd} {ch}", fv=fv, pd=pd, a2=A2, sig_ref=0.0, vco=False, spd_noise=False)["j10"]
    for ch in ("main", "near"):
        add = math.sqrt(max(r[("rc", ch)] ** 2 - r[("lin", ch)] ** 2, 0.0))
        print(f"  R1 {ch}: the bend adds {add * 1e15:.1f} fs in power to {r[('lin', ch)] * 1e15:.1f} fs; against the "
              f"calibrated chip-level total ({cal['j10'] * 1e15:.1f} fs) that is "
              f"{(math.hypot(cal['j10'], add) / cal['j10'] - 1) * 100:.2f} %")
    return rows


def figure(outs, fh, H, Hh, f0m, Lh, jh):
    plt = plot_setup()
    fig, ax = plt.subplots(1, 4, figsize=(19, 3.9))
    fb, hb = fn.logbin(fh, H, fmin=10e3)
    ax[0].semilogx(fh, 20 * np.log10(np.abs(H)), color="#9ecbff", lw=0.4)
    ax[0].semilogx(fb, 20 * np.log10(np.abs(hb)), "o-", color="#1f6feb", ms=2.5, lw=0.8, label="PLLSim (measured)")
    ax[0].semilogx(fh, 20 * np.log10(np.abs(Hh)), "--", color="k", lw=1, label="hand model")
    ax[0].axvline(600e3, color="#cf222e", lw=0.8, ls=":", label="paper ~600 kHz (crossover)")
    ax[0].set(xlim=(2e4, 2e7), ylim=(-25, 6), xlabel="offset (Hz)", ylabel="|H| (dB)", title="loop: reference -> output")
    ax[0].legend(fontsize=7)
    m, c4, c5 = outs["main"], outs["cal104"], outs["cal52"]
    ax[1].semilogx(m["f"], m["L"], color="#9ecbff", lw=0.5, label=f"PLLSim, hand sources: {m['j10'] * 1e15:.1f} fs")
    ax[1].semilogx(m["f"], Lh, "--", color="k", lw=1, label=f"hand budget: {jh * 1e15:.1f} fs")
    ax[1].semilogx(c4["f"], c4["L"], color="#1f6feb", lw=0.5, label=f"PLLSim, calibrated 104 MHz: {c4['j10'] * 1e15:.1f} fs")
    ax[1].semilogx(c5["f"], c5["L"], color="#6e40c9", lw=0.5, label=f"PLLSim, calibrated 52 MHz: {c5['j10'] * 1e15:.1f} fs")
    for fr, col, lab in ((104e6, "#cf222e", "chip, doubler: 74.2 fs"), (52e6, "#e8a0a0", "chip, 52 MHz: 96.2 fs")):
        fm, Lm = zip(*MARKERS[fr])
        ax[1].plot(fm, Lm, "o", color=col, mfc="white", ms=4, label=lab)
    ax[1].set(xlim=(1e3, 5e7), ylim=(-160, -100), xlabel="offset (Hz)", ylabel="L(f) at 6.33 GHz (dBc/Hz)",
              title="noise: hand sources, and calibrated at 400 kHz")
    ax[1].legend(fontsize=6.5, loc="lower left")
    T = 1 / FREF
    for tag, col in (("lms nodc", "#1f6feb"), ("dcc on", "#2da44e"), ("dcc off", "#cf222e")):
        g = outs[tag]["g1"]
        ax[2].plot(np.arange(len(g)) * T * 1e6, g, color=col, lw=0.8, label=f"g1 (KDTC), {tag}")
    g = outs["dcc on"]["gdc"]
    ax[2].plot(np.arange(len(g)) * T * 1e6, g / (DELTA * f0m), color="#2da44e", ls="--", lw=0.8,
               label="gdc / (delta / T_vco), dcc on")
    ax[2].axhline(1.0, color="k", lw=0.8, ls=":")
    ax[2].set(xlim=(0, 1000), ylim=(0, 1.3), xlabel="time (us)", ylabel="coefficient / ideal",
              title="KDTC and DCC through the SPD comparator")
    ax[2].legend(fontsize=7)
    nr = outs["near"]
    ax[3].semilogx(nr["f"], nr["L"], color="#1f6feb", lw=0.5, label="PLLSim, 1 LSB bow")
    for k in (1, 2, 3):
        ax[3].axvline(k * 100e3, color="#cf222e", lw=0.6, ls=":")
    ax[3].set(xlim=(1e4, 5e7), ylim=(-160, -60), xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)",
              title="near-integer 6240.1 MHz: lines at k x 100 kHz")
    ax[3].legend(fontsize=7)
    fig.tight_layout()
    p = FIG / "f14_wu2019_rc.png"
    fig.savefig(p)
    print(f"figure: {p}")


if __name__ == "__main__":
    raise SystemExit(main())
