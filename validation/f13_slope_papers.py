"""F13. The slope sampling PD (blocks/slope_spd.py: an RC ramp on one sampling capacitor cs, and one hold
capacitor ch) in three published sampling PLLs. Functional checks only, no fitting; tolerances fixed
before the first run.

Record: 2026-11-21 the block's ramp became an RC charging (a resistor r charging cs toward vdd) in place of an
ideal current source. 2026-11-22: Mercandelli et al.'s loop now charges toward their Vdd = 0.9 V (was 1 V), and its
description was corrected: their slope-control circuit is switched pMOS transistors from Vdd, not a separate
current source. Each loop gets the RC ramp with the paper's slope at the lock point (r = (vdd - vlock) /
(K cs)). The ramp's noise is then kT/cs at any on-time, the value the ideal source's reset had, so the M and W hand
budgets are unchanged. Yang et al.'s ramp is linear and has a top rail; the RC ramp has none, so Y2 is re-posed on
the start-level rail only (below). No tolerance was changed.
Outcome of the RC rerun (kept as it came out): M1-M3, W1, Y1, Y3 pass; Y2 FAILS on 1 of 32 steps. At f_e = +3 f_BW
(design a) the linear model's peak is -53.4 ps, past the 49.9 ps start-level margin, and the timestamp model's is
-47.5 ps, short of it. The RC ramp's slope is (vdd - v)/tau: it rises to 1.43 K at v0 below the lock level and falls
above it, so the loop gain is larger for early edges and smaller for late ones, and the linear model, exact for a
straight ramp to 0.1 ps, is off by ~10 % for steps of tens of ps (late side: -4 f_BW, 71 ps linear, 86 ps timestamp).
A check posed on a linear prediction near a rail is therefore not exact for an RC ramp; it is reported, not re-posed.

M  Mercandelli et al., JSSC 57(2), 2022: type-I, ramp on C1 = 250 fF, charge-shared into the loop-filter
   capacitor C2 = 750 fF (cs is the smaller one); K_PD = 15.1 V/ns, K_F = 30 MHz/V, N = 25, fref = 500 MHz; RC
   pole after C2 at 50 MHz (assumed, as in F12). Their slope-control circuit is a digitally set number of pMOS
   transistors switching C1 to Vdd = 0.9 V (Sec. IV-A); near lock the pMOS is saturated (an almost constant current,
   linear over 0-51 ps, analysed as a current generator), and for a large error C1 charges asymptotically to Vdd.
   Here the switch is a resistance to vdd = 0.9 V with 15.1 V/ns at the lock level 0.385 V (half their
   51 ps x 15.1 V/ns range): tau = 34.1 ps, r = 136 ohm. The small-signal gain and the noise are theirs; the
   saturated region, which makes their characteristic straighter near lock, is not. Noise: the ramp's kT/C1
   (reset decayed + resistor) and the sharing switch, so the hand budget is closed:
       sigma_v^2 = kT/C1 + kT (1/C1 + 1/C2)        (the sharing term is kT over C1 and C2 in series)
   M1 crossover of PLLSim's linear model vs the paper's f_BW = K_PD K_F / (2 pi N fref) = 5.77 MHz, within
      15 % (the paper's formula leaves out the charge-sharing pole).
   M2 jitter 10 kHz-100 MHz, timestamp model vs the hand budget through F12's hand loop, within 10 %.
   M3 input-referred jitter per sample, sigma_v / K_PD, read from the timestamp model's in-band floor
      (10 kHz-1 MHz, divided by the hand |H|^2), vs the hand value, within 5 %. The paper's Fig. 14 puts its
      whole SPD input-referred jitter (sigma_Vsample / K_pd, current source included) under 20 fs rms (reported).
W  Wu et al., JSSC 54(5), 2019: type-II, RC ramp (their circuit, Sec. IV-B) from ground toward vdd = 1 V with
   K_slope = 5 GV/s at the 0.5 V lock level (r = 500 ohm, tau = 100 ps), CS1 = CS2 = 200 fF
   (equal capacitors: the series kT/C is 2 kT/CS1), fref 104 MHz, BW 600 kHz, the P+I loop of V6; integer
   channel N = 61 here (the DTC is not the point).
   W1 in-band floor of the SPD noise referred to the reference (10-60 kHz, every other source off), timestamp
      model vs the hand value kT/CS1 (the ramp) + kT (1/CS1 + 1/CS2) (the sharing) = 3 kT / 200 fF,
      within 1 dB. The paper: 200 fF "to keep the sampler PN floor below -170 dBc/Hz" (reported).
Y  Yang et al., TCAS-I 72(9), 2025, Sec. II: type-II, fref 100 MHz, 6.5 GHz, slope 5 GV/s over T_CR = 200 ps
   (0 to 1 V), lock at V_SAM = 0.3 V, loop bandwidth 2 MHz, PM ~60 deg (their Fig. 17; R, C, gm not given, so
   designed here: open-loop crossover 2 MHz, PM 60 deg, KVCO 85 MHz/V from their 60-110 MHz/V). Their
   simulated claims: after a frequency step from lock, no cycle slip for f_e <= f_BW and a slip at 2 f_BW
   (Best's f_LI ~ 2 f_BW); after a phase step, none at T_CR/2 and a slip at T_CR. Their "cycle slip" is the
   sample hitting 0 or VDD. On their linear ramp, lock at 0.3 V leaves 60 ps to the start (early side) and
   140 ps to the top (late side). Here the ramp is RC, from 0 toward vdd = 1 V with 5 GV/s at 0.3 V
   (tau = 140 ps): lock sits tau ln(1/0.7) = 50 ps after the start, and a late edge never reaches vdd, it only
   meets a falling slope (exp(-dt/tau) of K, dt past lock). The sign of the step matters; the paper does not
   give it.
   Their "loop bandwidth 2 MHz" is read two ways: (a) open-loop crossover (their Fig. 17(a) is an open-loop plot),
   (b) closed-loop -3 dB; the same loop shape, every frequency scaled. Both are run; Y4 reports both.
   Y1 design (a): crossover 2 MHz within 2 %, PM 60 deg within 1 deg.
   Y2 rail hit (sample at the start level 0 V; the RC ramp has no top rail) predicted by the linear model's
      peak early time error against the early margin, and seen in the timestamp model: they agree for every step
      of both designs. Until 2026-11-21 (a linear ramp) the top rail at 1 V counted too.
   Y3 no true slip (the divider edge moving a whole reference period) for any step of both designs. This holds by
      construction: the block pairs reference edge k with divider edge k and holds a rail with the right sign
      however far the edge runs, so it is a check of the wiring, not of the detector.
   Record: the first run had design (a) only; (b) was added before reporting, on review, because the boundary
   in units of f_BW depends on the bandwidth convention.
   Y4 the paper's boundaries against Y2: reported, not pass/fail (a rule of thumb; their loop is unknown).

    python3 validation/f13_slope_papers.py
"""
import json
import math
import sys
import time

import numpy as np

from common import FIG, HERE, ROOT, diagram, library, plot_setup
import functional as fn
from pllsim import run
from pllsim.analysis import phase_noise
from pllsim.linear import from_diagram, slope_lock
from pllsim.engine import block_params

sys.path.insert(0, str(ROOT / "tests"))
from test_step import linear_step  # noqa: E402

KT = fn.KB * 300.0
NOISE_OFF = {"temp": 0.0}                     # a noiseless slope PD


# ---------------------------------------------------------------------------------------------- M: Mercandelli
M = dict(fref=500e6, n=25, kpd=15.1e9, kf=30e6, c1=250e-15, c2=750e-15, rng=51e-12, gm=1e-4, r=1e4, r3=1e3, fp=50e6,
         vdd=0.9)                                                  # their supply (Sec. IV-A, Fig. 12(a))


def merc_diagram(cycles, pn):
    vmax = M["kpd"] * M["rng"]
    c3 = 1 / (2 * math.pi * (M["r"] + M["r3"]) * M["fp"])        # c2 = 0: the current sees R + r3 (as V12j)
    spd = dict(r=(M["vdd"] - vmax / 2) / (M["kpd"] * M["c1"]), cs=M["c1"], ch=M["c2"], v0=0.0, vdd=M["vdd"],
               vth=vmax / 2)
    core = dict(tp=0.0, r=M["r"], c1=1.0, c2=0.0, r3=M["r3"], c3=c3, f0=M["n"] * M["fref"], kvco=M["kf"], v0=0.5,
                jitter=0.0)
    return diagram([("ref", "ref_step", {"delta": 0.0, "k0": 10 ** 9}),
                    ("dsm", "dsm", {"n_int": M["n"], "frac": 0.0, "order": 2, "bits": 16}),
                    ("spd", "slope_spd", spd),
                    ("gm", "gm", {"gm": M["gm"], "vref": vmax / 2, "imax": 1e-3}),
                    ("core", "lf_vco", core)],
                   [("ref.t", "spd.ref"), ("core.t", "spd.div"), ("spd.v", "gm.v"), ("gm.i", "core.i"),
                    ("dsm.N", "core.N")], fref=M["fref"], cycles=cycles, pn_cycles=pn)


def merc_hand_H(f, f0):
    """F12's hand loop: K_PD, charge-sharing IIR, hold, RC pole, K_F (type I, gm R = 1)."""
    s = 2j * math.pi * f
    T = 1 / M["fref"]
    lam = M["c1"] / (M["c1"] + M["c2"])
    zm1 = np.exp(-s * T)
    Lg = M["kpd"] * M["kf"] / (f0 * s) * lam / (1 - (1 - lam) * zm1) * (1 - zm1) / (s * T) / (1 + s / (2 * math.pi * M["fp"]))
    return Lg / (1 + Lg)


def check_merc(lib, out):
    print("M. Mercandelli et al. 2022: type-I, switch resistance to 0.9 V (15.1 V/ns at lock) on C1 = 250 fF shared "
          "into C2 = 750 fF")
    d = merc_diagram(360_000, 300_000)
    fc, pm = from_diagram(d, lib).metrics()
    fbw = M["kpd"] * M["kf"] / (2 * math.pi * M["n"] * M["fref"])
    t0 = time.time()
    r = run(d, lib)
    f, L, jit, f0 = phase_noise(r.edges["core"], 1e4, 1e8)
    del r
    c1, c2 = M["c1"], M["c2"]
    var_new = KT / c1 + KT * (1 / c1 + 1 / c2)
    var_old = KT / c1 + KT / (c1 + c2) / (c1 / (c1 + c2)) ** 2          # the ramp_spd fixture before 2026-11-18
    H = merc_hand_H(f, f0)
    Lh, jit_h = fn.hand_budget(f, H, math.sqrt(var_new) / M["kpd"], f0, M["fref"], 0.0, 1e4, 1e8)
    _, jit_old = fn.hand_budget(f, H, math.sqrt(var_old) / M["kpd"], f0, M["fref"], 0.0, 1e4, 1e8)
    m1 = bool(abs(fc / fbw - 1) < 0.15)
    m2 = bool(abs(jit / jit_h - 1) < 0.10)
    sel = (f >= 1e4) & (f <= 1e6)
    sig_meas = math.sqrt(np.mean(10 ** (L[sel] / 10) / np.abs(H[sel]) ** 2) * M["fref"]) / (2 * math.pi * f0)
    sig_hand, sig_old = math.sqrt(var_new) / M["kpd"], math.sqrt(var_old) / M["kpd"]
    m3 = bool(abs(sig_meas / sig_hand - 1) < 0.05)
    print(f"  M1 crossover {fc / 1e6:.2f} MHz (PM {pm:.1f} deg) vs paper f_BW {fbw / 1e6:.2f} MHz: "
          f"{(fc / fbw - 1) * 100:+.1f} %  {'PASS' if m1 else 'FAIL'}")
    print(f"  M2 sampler jitter: timestamp {jit * 1e15:.2f} fs vs hand {jit_h * 1e15:.2f} fs "
          f"({(jit / jit_h - 1) * 100:+.1f} %)  {'PASS' if m2 else 'FAIL'}   (old kT/(C1 + C2) sharing: "
          f"{jit_old * 1e15:.1f} fs)  ({time.time() - t0:.0f} s)")
    print(f"  M3 input-referred jitter per sample: timestamp {sig_meas * 1e15:.2f} fs vs hand {sig_hand * 1e15:.2f} fs "
          f"({(sig_meas / sig_hand - 1) * 100:+.1f} %)  {'PASS' if m3 else 'FAIL'}   paper Fig. 14: whole SPD < 20 fs; "
          f"old kT/(C1 + C2) sharing: {sig_old * 1e15:.1f} fs")
    out["M"] = dict(fc_mhz=fc / 1e6, pm_deg=pm, paper_fbw_mhz=fbw / 1e6, M1=m1, jit_fs=jit * 1e15,
                    hand_fs=jit_h * 1e15, old_formula_fs=jit_old * 1e15, M2=m2, sigma_t_meas_fs=sig_meas * 1e15,
                    sigma_t_hand_fs=sig_hand * 1e15, sigma_t_old_fs=sig_old * 1e15, M3=m3,
                    sigma_v_uV=math.sqrt(var_new) * 1e6, kTC1_uV=math.sqrt(KT / c1) * 1e6,
                    sharing_uV=math.sqrt(KT * (1 / c1 + 1 / c2)) * 1e6)
    return f, L, Lh


# ---------------------------------------------------------------------------------------------- W: Wu
W = dict(fref=104e6, n=61, k=5e9, cs=200e-15, ch=200e-15, fc=600e3, fz_ratio=0.25, kvco=100e6, gm=1e-5)


def wu_diagram(cycles, pn):
    f0 = W["n"] * W["fref"]
    kvco_p = 2 * math.pi * f0 * W["fc"] / W["k"]                     # V6: proportional path sets the bandwidth
    r = kvco_p / (W["kvco"] * W["gm"])
    c1 = 1 / (2 * math.pi * W["fc"] * W["fz_ratio"] * r)
    spd = dict(r=(1.0 - 0.5) / (W["k"] * W["cs"]), cs=W["cs"], ch=W["ch"], v0=0.0, vdd=1.0, vth=0.5)
    core = dict(tp=0.0, r=r, c1=c1, c2=0.0, r3=0.0, c3=0.0, f0=f0, kvco=W["kvco"], v0=0.5, jitter=0.0)
    return diagram([("ref", "ref_step", {"delta": 0.0, "k0": 10 ** 9}),
                    ("dsm", "dsm", {"n_int": W["n"], "frac": 0.0, "order": 2, "bits": 16}),
                    ("spd", "slope_spd", spd),
                    ("gm", "gm", {"gm": W["gm"], "vref": 0.5, "imax": 1e-3}),
                    ("core", "lf_vco", core)],
                   [("ref.t", "spd.ref"), ("core.t", "spd.div"), ("spd.v", "gm.v"), ("gm.i", "core.i"),
                    ("dsm.N", "core.N")], fref=W["fref"], cycles=cycles, pn_cycles=pn)


def check_wu(lib, out):
    print("W. Wu et al. 2019: type-II, RC ramp at 5 GV/s (at lock) on CS1 = 200 fF shared into CS2 = 200 fF")
    pn = int(1.6e-3 * W["fref"])
    d = wu_diagram(pn + int(150e-6 * W["fref"]), pn)
    mm = from_diagram(d, lib)
    fc, pm = mm.metrics()
    t0 = time.time()
    r = run(d, lib)
    f, L, jit, f0 = phase_noise(r.edges["core"], 1e4, 1e7)
    del r
    ksp = W["k"] / (2 * math.pi * W["fref"])                          # V per rad of reference phase (Wu eq. 1)
    hand = 10 * math.log10(3 * KT / W["cs"] / ksp ** 2 / W["fref"])
    alone = 10 * math.log10(KT / W["cs"] / ksp ** 2 / W["fref"])
    lin = slope_lock(block_params(lib["slope_spd"], d["blocks"][2]["params"], switches=True), 0.5)
    lin_db = 10 * math.log10(sum(lin["noise"].values()) / ksp ** 2 / W["fref"])
    m = (f >= 1e4) & (f <= 6e4)
    lg = mm.loop_sd(f[m])
    h2 = np.abs(lg / (1 + lg)) ** 2                                   # |H|^2 in the band (close to 1)
    meas = 10 * math.log10(np.mean(10 ** (L[m] / 10) / h2)) - 20 * math.log10(W["n"])
    w1 = bool(abs(meas - hand) < 1.0)
    print(f"  loop: crossover {fc / 1e3:.0f} kHz, PM {pm:.1f} deg (paper ~600 kHz)")
    print(f"  W1 in-band SPD floor (reference-referred): timestamp {meas:.2f} dBc/Hz vs hand 3 kT/CS {hand:.2f} "
          f"(linear model {lin_db:.2f}): {meas - hand:+.2f} dB  {'PASS' if w1 else 'FAIL'}   paper: < -170 with "
          f"200 fF; kT/CS1 alone {alone:.1f}  ({time.time() - t0:.0f} s)")
    out["W"] = dict(fc_khz=fc / 1e3, pm_deg=pm, floor_meas_dbc=meas, floor_hand_dbc=hand, floor_linear_dbc=lin_db,
                    kTC1_alone_dbc=alone, W1=w1)
    return f, L, hand + 20 * math.log10(W["n"])


# ---------------------------------------------------------------------------------------------- Y: Yang
Y = dict(fref=100e6, n=65, k=5e9, cs=200e-15, vdd=1.0, vlock=0.3, kvco=85e6, gm=1e-3, fc=2e6, pm=60.0, k0=2000,
         after=3000)


def yang_diagram(R, C1, ref=("ref_step", {"delta": 0.0, "k0": 10 ** 9})):
    spd = dict(r=(Y["vdd"] - Y["vlock"]) / (Y["k"] * Y["cs"]), cs=Y["cs"], ch=0.0, v0=0.0, vdd=Y["vdd"],
               vth=Y["vlock"], **NOISE_OFF)
    core = dict(tp=0.0, r=R, c1=C1, c2=0.0, r3=0.0, c3=0.0, f0=Y["n"] * Y["fref"], kvco=Y["kvco"], v0=0.5, jitter=0.0)
    n = Y["k0"] + Y["after"]
    return diagram([("ref", ref[0], ref[1]),
                    ("dsm", "dsm", {"n_int": Y["n"], "frac": 0.0, "order": 2, "bits": 16}),
                    ("spd", "slope_spd", spd),
                    ("gm", "gm", {"gm": Y["gm"], "vref": Y["vlock"], "imax": 1.0}),
                    ("core", "lf_vco", core)],
                   [("ref.t", "spd.ref"), ("core.t", "spd.div"), ("spd.v", "gm.v"), ("gm.i", "core.i"),
                    ("dsm.N", "core.N")], fref=Y["fref"], cycles=n, pn_cycles=n)


def yang_design(lib, fc_target):
    """R, C1 for an open-loop crossover fc_target and 60 deg of phase margin (the hold included)."""
    f0 = Y["n"] * Y["fref"]
    R = 2 * math.pi * fc_target * f0 / (Y["k"] * Y["gm"] * Y["kvco"])
    fz = fc_target / math.tan(math.radians(Y["pm"]))
    for _ in range(60):
        fc, pm = from_diagram(yang_diagram(R, 1 / (2 * math.pi * fz * R)), lib).metrics()
        if abs(fc / fc_target - 1) < 2e-3 and abs(pm - Y["pm"]) < 0.1:
            break
        R *= fc_target / fc
        fz *= 1 + 0.02 * (pm - Y["pm"])
    return R, 1 / (2 * math.pi * fz * R), fc, pm


def f3db(mm):
    f = np.geomspace(1e4, 4e7, 4000)
    lg = mm.loop_sd(f)
    return f[np.nonzero(np.abs(lg / (1 + lg)) < 1 / math.sqrt(2))[0][0]]


def yang_step(lib, R, C1, mm, kind, x):
    """kind 'f': frequency step fe = x (Hz at the VCO, > 0: divider early); 'p': phase step te = x (s, > 0: late)."""
    T, f0, k0 = 1 / Y["fref"], Y["n"] * Y["fref"], Y["k0"]
    if kind == "f":
        eps = x / f0
        ref = ("ref_fstep", {"eps": eps, "k0": k0})
    else:
        ref = ("ref_step", {"delta": -x, "k0": k0})                   # reference earlier by x: divider late by x
    r = run(yang_diagram(R, C1, ref), lib)
    e = np.asarray(r.times["core.t"]) - np.asarray(r.times["ref.t"])
    v = np.asarray(r.signals["spd.v"])
    div = np.asarray(r.times["core.t"])
    del r
    dlt = e[k0:] - e[k0 - 1]
    y = linear_step(mm, len(dlt))
    if kind == "f":
        pred = np.concatenate(([0.0], -T * eps * np.cumsum(y)[:-1]))
        tgt = Y["n"] / (T * (1 + eps))
    else:
        pred = x * y
        tgt = Y["n"] / T
    t_lock = e[k0 - 1]
    early = t_lock                                                    # margin to the ramp's start (the only rail)
    late = (Y["vdd"] - Y["vlock"]) / Y["k"]                           # where a linear ramp of slope K would top out
    tau = (Y["vdd"] - Y["vlock"]) / Y["k"]
    rail_pred = bool(pred.min() <= -early)
    vv = v[k0:]
    rail_sim = bool(np.any(vv <= 1e-9))
    slope_late = math.exp(-max(dlt.max(), 0.0) / tau)                # the RC slope at the latest edge, over K
    end = dlt[-300:].mean()
    slip = abs(round(end / T)) >= 1
    fk = Y["n"] / np.diff(div[k0 - 1:])
    bad = np.nonzero(np.abs(fk / tgt - 1) > 100e-6)[0]
    lock_ppm = int(bad[-1] + 1) if len(bad) else 0
    badp = np.nonzero(np.abs(dlt - end) > 1e-12)[0]
    lock_1ps = int(badp[-1] + 1) if len(badp) else 0
    return dict(kind=kind, x=x, pred_min_ps=float(pred.min() * 1e12), pred_max_ps=float(pred.max() * 1e12),
                sim_min_ps=float(dlt.min() * 1e12), sim_max_ps=float(dlt.max() * 1e12), rail_pred=rail_pred,
                rail_sim=rail_sim, slope_at_late_peak=float(slope_late),
                slip=bool(slip), lock_100ppm_cycles=lock_ppm, lock_1ps_cycles=lock_1ps,
                early_margin_ps=float(early * 1e12), late_margin_ps=float(late * 1e12)), (dlt, pred)


def yang_run(lib, R, C1, fbw, show):
    """The 16 steps on one loop design; f_BW (the unit of the frequency steps) is the paper's 2 MHz."""
    mm = from_diagram(yang_diagram(R, C1), lib)
    rows, traces = [], {}
    if show:
        print(f"   {'step':26s} {'linear peak (ps)':>18s} {'sim peak (ps)':>16s}  rail lin/sim  slip  "
              f"lock 100 ppm / 1 ps (cycles)")
    steps = [("f", s * m * fbw) for m in (0.5, 1, 2, 3, 4) for s in (1, -1)] + \
            [("p", s * t) for t in (50e-12, 100e-12, 200e-12) for s in (1, -1)]
    for kind, x in steps:
        row, tr = yang_step(lib, R, C1, mm, kind, x)
        rows.append(row)
        traces[(kind, x)] = tr
        lab = (f"f_e = {x / fbw:+.1f} f_BW ({x / 1e6:+.1f} MHz)" if kind == "f" else
               f"t_e = {x * 1e12:+.0f} ps ({x / 200e-12:+.2f} T_CR)")
        print(f"   {lab:26s} {row['pred_min_ps']:8.1f} {row['pred_max_ps']:8.1f}  {row['sim_min_ps']:7.1f} "
              f"{row['sim_max_ps']:7.1f}   {'yes' if row['rail_pred'] else 'no ':>3s} / {'yes' if row['rail_sim'] else 'no ':3s}"
              f"   {'YES' if row['slip'] else 'no ':3s}   {row['lock_100ppm_cycles']:5d} / {row['lock_1ps_cycles']:5d}")
    one = next(r_ for r_ in rows if r_["kind"] == "f" and r_["x"] == fbw)        # the linear peak is linear in f_e
    per = -one["pred_min_ps"]
    return rows, traces, per, one["early_margin_ps"] / per, one["late_margin_ps"] / per


def check_yang(lib, out):
    print("Y. Yang et al. 2025: lock-in of a plain slope-SPD type-II loop (5 GV/s, 0-1 V, lock at 0.3 V)")
    fbw = Y["fc"]
    # their "loop bandwidth 2 MHz" read two ways: (a) open-loop crossover, (b) closed-loop -3 dB
    R, C1, fc, pm = yang_design(lib, fbw)
    f3 = f3db(from_diagram(yang_diagram(R, C1), lib))
    y1 = bool(abs(fc / fbw - 1) < 0.02 and abs(pm - Y["pm"]) < 1.0)
    print(f"  Y1 (a) crossover 2 MHz: R = {R:.1f} ohm, C1 = {C1 * 1e12:.1f} pF, gm = {Y['gm'] * 1e3:.0f} mA/V: crossover "
          f"{fc / 1e6:.3f} MHz, PM {pm:.1f} deg, closed-loop -3 dB {f3 / 1e6:.2f} MHz  {'PASS' if y1 else 'FAIL'}")
    fct = fbw
    for _ in range(20):                                                  # (b): scale the crossover until -3 dB = 2 MHz
        Rb, C1b, fcb, pmb = yang_design(lib, fct)
        f3b = f3db(from_diagram(yang_diagram(Rb, C1b), lib))
        if abs(f3b / fbw - 1) < 3e-3:
            break
        fct *= fbw / f3b
    print(f"     (b) -3 dB 2 MHz: R = {Rb:.1f} ohm, C1 = {C1b * 1e12:.1f} pF: crossover {fcb / 1e6:.3f} MHz, PM "
          f"{pmb:.1f} deg, -3 dB {f3b / 1e6:.2f} MHz")
    print("  (a) crossover 2 MHz")
    rows, traces, per, b_e, b_l = yang_run(lib, R, C1, fbw, True)
    print("  (b) closed-loop -3 dB 2 MHz")
    rows_b, _, per_b, b_eb, b_lb = yang_run(lib, Rb, C1b, fbw, True)
    both = rows + rows_b
    y2 = bool(all(r_["rail_pred"] == r_["rail_sim"] for r_ in both))
    y3 = bool(not any(r_["slip"] for r_ in both))
    print(f"  Y2 start-level rail hit: linear prediction = timestamp model for every step, both designs  "
          f"{'PASS' if y2 else 'FAIL'}")
    worst = min(both, key=lambda r_: r_["slope_at_late_peak"])
    print(f"     late side (no rail): the slope at the latest edge falls to {worst['slope_at_late_peak']:.2f} K at worst "
          f"({worst['sim_max_ps']:.0f} ps late, {'phase' if worst['kind'] == 'p' else 'frequency'} step)")
    print(f"  Y3 no true cycle slip for any step, both designs  {'PASS' if y3 else 'FAIL'}")
    print(f"  Y4 early margin {rows[0]['early_margin_ps']:.1f} ps (no rail late). Rail reached at (a) {b_e:.2f} f_BW "
          f"({per:.1f} ps per f_BW), (b) {b_eb:.2f} f_BW ({per_b:.1f} ps per f_BW), divider early; a linear ramp of "
          f"the same slope would top out {rows[0]['late_margin_ps']:.0f} ps late ({b_l:.2f} / {b_lb:.2f} f_BW). "
          f"Paper: slip at 2 f_BW")
    out["Y"] = dict(R_ohm=R, C1_pF=C1 * 1e12, fc_mhz=fc / 1e6, pm_deg=pm, f3db_mhz=f3 / 1e6, Y1=y1, Y2=y2, Y3=y3,
                    peak_ps_per_fbw=per, rail_fbw_early=b_e, rail_fbw_late=b_l, steps=rows,
                    b=dict(R_ohm=Rb, C1_pF=C1b * 1e12, fc_mhz=fcb / 1e6, pm_deg=pmb, f3db_mhz=f3b / 1e6,
                           peak_ps_per_fbw=per_b, rail_fbw_early=b_eb, rail_fbw_late=b_lb, steps=rows_b))
    return traces


def figure(merc, wu, traces):
    plt = plot_setup()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    f, L, Lh = merc
    ax[0].semilogx(f, L, color="#1f77b4", lw=0.8, label="timestamp model")
    ax[0].semilogx(f, Lh, "--", color="k", lw=1.2, label="hand: kT/C1 + kT(1/C1 + 1/C2), F12 loop")
    ax[0].set(title="Mercandelli 2022: RC ramp to 0.9 V, cs = 250 fF into ch = 750 fF\n(kT/C noise only)", xlabel="offset (Hz)",
              ylabel="L(f) at 12.5 GHz (dBc/Hz)", ylim=(-160, -120))
    f, L, lvl = wu
    ax[1].semilogx(f, L, color="#d62728", lw=0.8, label="timestamp model")
    ax[1].axhline(lvl, ls="--", color="k", lw=1.2, label="hand in band: 3 kT/CS1 + 20 log N")
    ax[1].set(title="Wu 2019: RC ramp, cs = ch = 200 fF\n(SPD noise only)", xlabel="offset (Hz)",
              ylabel="L(f) at 6.344 GHz (dBc/Hz)", ylim=(lvl - 25, lvl + 10))
    T = 1 / Y["fref"]
    cols = {0.5: "#2ca02c", 1: "#1f77b4", 2: "#ff7f0e", 3: "#d62728", 4: "#9467bd"}
    for (kind, x), (dlt, pred) in traces.items():
        if kind != "f" or x < 0:
            continue
        m = x / Y["fc"]
        k = np.arange(len(dlt))
        ax[2].plot(k[:160] * T * 1e9, dlt[:160] * 1e12, color=cols[m], lw=1.4, label=f"f_e = {m:g} f_BW")
        ax[2].plot(k[:160] * T * 1e9, pred[:160] * 1e12, ":", color=cols[m], lw=1.2)
    t_lock = (Y["vdd"] - Y["vlock"]) / Y["k"] * math.log(Y["vdd"] / (Y["vdd"] - Y["vlock"]))
    ax[2].axhline(-t_lock * 1e12, color="k", lw=0.8)
    ax[2].text(700, -t_lock * 1e12 + 3, f"ramp start (0 V): {t_lock * 1e12:.0f} ps before lock", fontsize=8)
    ax[2].set(title="Yang 2025: frequency step from lock, divider early\n(solid: timestamp model, dotted: linear model)",
              xlabel="time after the step (ns)", ylabel="divider - reference, from lock (ps)", xlim=(0, 1500))
    for a in ax:
        a.legend(fontsize=7.5)
    fig.tight_layout()
    p = FIG / "f13_slope_papers.png"
    fig.savefig(p)
    print(f"figure: {p}")


def main():
    lib = library()
    out = {}
    t0 = time.time()
    merc = check_merc(lib, out)
    wu = check_wu(lib, out)
    traces = check_yang(lib, out)
    ok = all(out["M"][k] for k in ("M1", "M2", "M3")) and out["W"]["W1"] and all(out["Y"][k] for k in ("Y1", "Y2", "Y3"))
    out["all_pass"] = bool(ok)
    out["seconds"] = time.time() - t0
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "f13_slope_papers.json").write_text(json.dumps(out, indent=1))
    figure(merc, wu, traces)
    print("all passed" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
