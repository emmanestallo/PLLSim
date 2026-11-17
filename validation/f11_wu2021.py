"""F11. Functional check of the Wu et al. sampling PLL (JSSC 56(12), 2021): loop dynamics, hand-budget noise,
spur positions, LMS locking, range reduction on/off. No marker fitting; spur levels not checked.

Model: V11j's diagram (dsm or dsm_half, lms, dtc with sat, ramp_spd two-stage sampler, gm, lf_vco).
Loop (paper: 1.2 MHz, convention not stated): closed-loop -3 dB at 1.2 MHz, zero at a quarter of the
crossover, C2 pole at 4x the crossover (assumed, not fitted; the paper gives neither).
Noise sources, all by hand from the paper or a formula:
  XO -160 dBc/Hz at 76.8 MHz, doubled -> 257 fs per reference edge (white)
  DTC -162 dBc/Hz at 153.6 MHz -> 102 fs per edge;  DTC quantization 320 ps / 1024 / sqrt(12) = 90 fs
  sampler kT/C: sqrt(kT/cs1) and sqrt(lambda kT/cs2) / lambda over the 5 V/ns ramp -> 50 fs
  VCO -149.6 dBc/Hz at 10 MHz at 3 GHz (dual core, white FM) -> 1.36 fs period jitter at 6.2 GHz
  total white at the PD input: 295 fs. Not hand-calculable, so absent: reference-path 1/f, buffer noise.
Checks, tolerances fixed before the first run:
  B1 loop: PLLSim's measured |H| (cross-spectrum of the XO noise and the output) is within 0.3 dB of the
     hand loop in band (10-200 kHz, |mean(H / H_hand)|), and its -3 dB and crossover frequencies are within 10 % of
     the hand loop model's (the same R, C1, C2, gm, KVCO, ramp, charge-share IIR and hold)
  B2 loop vs paper: PLLSim -3 dB within 15 % of 1.2 MHz (set by construction of the hand design; this
     checks that the simulated loop is the designed one)
  N1 PLLSim vs hand budget, same sources: PN at 100 kHz, 1 MHz, 10 MHz within 1 dB; rms jitter
     10 kHz-76.8 MHz within 10 % (the output is read once per reference cycle, so the band stops at
     fref/2; the VCO noise from 76.8 to 100 MHz adds < 0.1 % of the chip's 83.4 fs in power)
  N2 PLLSim vs chip, reported (declared "within 30 %" before run 1; made report-only, as for the other
     chips, when the deck was assembled): the gap is what the hand sources do not explain
  S1 spur positions, near-integer channel 41 fref + 300 kHz: lines at k x 300 kHz with range reduction off
     and at k x 600 kHz with it on (the half-period divider doubles the fractional word)
  L1 LMS: started at g1 = 0.9, settles to the hand value 1 / (1 + a2) = 1.0159 within 0.5 %
  T1 range reduction: at 5.2 GHz (DTC saturates without it) jitter falls by more than 2x with it on;
     at 6.2 GHz (no saturation either way) the two agree within 25 %. Chip: 259 -> 84 fs and 85 -> 81 fs

Record. Run 1's bandwidth read-out took its 0 dB reference as the median |H| over 20-200 kHz, which
  includes the loop's peaking (the hand loop is +0.5 dB at 100 kHz, +1.2 dB at 200 kHz), and crossed
  -3 dB on a noisy single-bin dip: it read 0.88 MHz while the point-by-point |H| matched the hand loop
  within 0.3 dB from 100 kHz to 3 MHz (-2.76 vs -2.94 dB at 1.3 MHz). The read-out now averages H in
  log bins (20 per decade, from 10 kHz up), references -3 dB to H(0) = 1, finds crossings searching down
  from the top of the band, and takes the in-band self-check as |mean(H / H_hand)| over 10-200 kHz (F10's
  first run showed single-bin scatter of tens of % where the reference noise is weakly coherent). The model did not change. T1's 6.2 GHz point was declared "no saturation either way", but
  without range reduction the code spans 2 Tvco = 322.6 ps against a 320 ps DTC, so it clips slightly;
  the check is reported as declared. A diagnostic run (6.2 GHz, no range reduction, ideal DTC) separates
  clipping from INL. Run 3: the hand loop had one cycle of delay too many (an explicit z^-1 on top of the
  hold, which with the VCO integrator already is the loop's one-cycle delay); the hand phase lagged
  PLLSim's by ~360 deg f/fref. Removed; the PLLSim runs are unchanged.
  18 Nov 2026: the sampler's charge-share kT/C, in ramp_spd and in this budget, was kT/(cs1+cs2); it is
  lambda kT/cs2 (two floating capacitors: total charge is conserved). With cs1 = cs2 the two are the same
  number, so nothing here moved; rerun to confirm.

    python3 validation/f11_wu2021.py [--plot]
"""
import argparse
import json
import math
import time
import numpy as np

import functional as fn
import v11j_wu2021 as v
from bbpll import discrete_jitter, lib_bb, markers, pn, resolution
from common import FIG, HERE, plot_setup
from pllsim import run

FREF, KP = v.FREF, 4.0
FC_X = v.FC / v.ratio_3db(KP)                 # open-loop crossover giving -3 dB at 1.2 MHz
SIG_Q = 320e-12 / 1024 / math.sqrt(12)
LAM = 0.5
SIG_KTC = math.hypot(math.sqrt(fn.KB * 300 / 200e-15), math.sqrt(LAM * fn.KB * 300 / 200e-15) / LAM) / v.KSLOPE
SIG_IN = math.sqrt(v.SIG_XO ** 2 + v.SIG_DTC ** 2 + SIG_Q ** 2 + SIG_KTC ** 2)
G1_HAND = 1 / (1 + v.A2)
SETTLE, NA = 300_000, 300_000                 # settling cycles, analysis cycles (one run at a time: low RAM)
NEAR = 41 * FREF / 1e6 + 0.3                  # MHz: near-integer channel, 300 kHz fractional offset
MEAS = dict(j=83.4, mk=[-119.54 + v.DB2, -122.52 + v.DB2, -149.00 + v.DB2])     # 100k, 1M, 10M at 6.2 GHz


def build(fv, rr, a2=v.A2, g1_0=0.9):
    """V11j's diagram with per-cycle probes on the noisy reference and the divider edge, so no VCO edges
    or time wires need keeping (pn_cycles is tiny)."""
    p = dict(kp=KP, sig=v.SIG_XO, h=0.0, fc=FC_X)
    d = v.build(fv, p, rr, "A", pnc=1000)
    d["sim"]["cycles"] = SETTLE + NA
    d["blocks"] += [{"id": "pref", "type": "probe", "x": 0, "y": 0, "params": {}},
                    {"id": "pdiv", "type": "probe", "x": 0, "y": 0, "params": {}}]
    d["wires"] += [{"src": ["en", "t_n"], "dst": ["pref", "t"]}, {"src": ["core", "t"], "dst": ["pdiv", "t"]}]
    for b in d["blocks"]:
        if b["id"] == "lms":
            b["params"]["g1_0"] = g1_0
        if b["id"] == "dtc":
            b["params"]["a2"] = a2
    return d


def job(args):
    tag, fv, rr = args[:3]
    d = build(fv, rr, a2=args[3] if len(args) > 3 else v.A2)
    r = run(d, lib_bb())
    f0 = next(b for b in d["blocks"] if b["id"] == "core")["params"]["f0"]
    sg = r.signals
    x = np.asarray(sg["pref.x"][-NA:])
    y = np.asarray(sg["pdiv.x"][-NA:]) - np.asarray(sg["dsm.qnext"][-NA:]) / f0     # output time error per cycle
    g1 = np.asarray(sg["lms.g1"])[::200]
    del r, sg
    f, L, _ = pn(y, FREF, f0, 1e3, FREF / 2)
    res = resolution(len(y), FREF)

    def jit(lo, hi):
        m = (f >= lo) & (f <= hi)
        return math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * f0)
    jd, lines = discrete_jitter(f, L, res, f0)
    o = dict(tag=tag, fv=fv, rr=rr, f0=f0, j100=jit(1e4, FREF / 2), j40=jit(1e4, 40e6), jd=jd,
             lines=[(float(a), float(b)) for a, b in lines], mk=markers(f, L, [1e5, 1e6, 1e7]), res=res)
    if tag.startswith("near"):
        o.update(f=f, L=L)
    if tag == "main":
        fh, H = fn.xfer(x, y, FREF)
        yd = y - np.polyval(np.polyfit(np.arange(len(y)), y, 1), np.arange(len(y)))
        o.update(fh=fh, H=H, f=f, L=L, g1=g1, yrms=float(np.std(yd)))
    return o


def hand_H(f, f0):
    """Hand loop: L(s) = KSLOPE gm KVCO Z(s) / (f0 s) x charge-share IIR x hold (the sample at divider edge k
    drives the current over [t_k, t_k+1]; hold and VCO integrator together are the one-cycle loop delay)."""
    p = dict(kp=KP, sig=0, h=0, fc=FC_X)
    d = v.build(6200, p, True, "A")
    core = next(b for b in d["blocks"] if b["id"] == "core")["params"]
    r, c1, c2 = core["r"], core["c1"], core["c2"]
    s = 2j * math.pi * f
    T = 1 / FREF
    z = (r + 1 / (s * c1)) / (1 + s * c2 * (r + 1 / (s * c1)))
    zm1 = np.exp(-s * T)
    Lg = v.KSLOPE * v.GM * v.KVCO * z / (core["f0"] * s) * LAM / (1 - (1 - LAM) * zm1) * (1 - zm1) / (s * T)
    return Lg / (1 + Lg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    print(f"=== F11 Wu JSSC 2021: crossover {FC_X / 1e6:.3f} MHz (-3 dB 1.2 MHz), white at the PD {SIG_IN * 1e15:.0f} fs "
          f"(XO {v.SIG_XO * 1e15:.0f}, DTC {v.SIG_DTC * 1e15:.0f}, quantization {SIG_Q * 1e15:.0f}, kT/C {SIG_KTC * 1e15:.0f}), "
          f"VCO {v.JIT_VCO * 1e15:.2f} fs/period, LMS target {G1_HAND:.4f}")
    jobs = [("main", 6200, True), ("near off", NEAR, False), ("near on", NEAR, True),
            ("5.2 on", 5200, True), ("5.2 off", 5200, False), ("6.2 off", 6200, False),
            ("6.2 off ideal", 6200, False, 0.0)]
    outs = {}
    for jb in jobs:                                   # one run at a time
        outs[jb[0]] = job(jb)
        print(f"  ran {jb[0]} ({time.time() - t0:.0f} s)", flush=True)
    m = outs["main"]
    f0 = m["f0"]
    rows = []

    def ck(name, ok, shown, verdict=None):
        vv = verdict or ("PASS" if ok else "FAIL")
        rows.append((name, vv, shown))
        print(f"{vv}  {name:60s} {shown}")

    # loop
    fh, H = m["fh"], m["H"]
    Hh = hand_H(fh, f0)
    b3, bc, inb = fn.bw(fh, H, Hh, inband=(10e3, 200e3))
    h3, hc = fn.bw_hand(fh, Hh)
    print(f"  output time error rms {m['yrms'] * 1e15:.0f} fs (sanity: sub-ps)")
    ck("B1 |H| vs hand in band (10-200 kHz) within 0.3 dB; -3 dB, crossover within 10 %",
       abs(inb) <= 0.3 and abs(b3 / h3 - 1) <= 0.1 and abs(bc / hc - 1) <= 0.1,
       f"in band {inb:+.2f} dB; -3 dB {b3 / 1e6:.2f} vs {h3 / 1e6:.2f} MHz; crossover {bc / 1e6:.2f} vs {hc / 1e6:.2f} MHz")
    ck("B2 PLLSim -3 dB vs paper 1.2 MHz (15 %)", abs(b3 / 1.2e6 - 1) <= 0.15, f"{b3 / 1e6:.2f} MHz")
    # noise: hand budget on the PN grid
    f, L = m["f"], m["L"]
    Hf = hand_H(f, f0)
    Lh, jh = fn.hand_budget(f, Hf, SIG_IN, f0, FREF, v.JIT_VCO, 1e4, FREF / 2)
    mh = markers(f, Lh, [1e5, 1e6, 1e7])
    dm = [a - b for a, b in zip(m["mk"], mh)]
    ck("N1 PLLSim vs hand: PN at 100k / 1M / 10M within 1 dB, jitter within 10 %",
       max(abs(x) for x in dm) <= 1 and abs(m["j100"] / jh - 1) <= 0.1,
       "PN diff " + " ".join(f"{x:+.2f}" for x in dm) + f" dB; jitter {m['j100'] * 1e15:.1f} vs hand {jh * 1e15:.1f} fs")
    gap = [a - b for a, b in zip(MEAS["mk"], m["mk"])]
    ck("N2 PLLSim vs chip (reported)", None,
       f"{m['j100'] * 1e15:.1f} fs vs chip 83.4 fs; chip minus PLLSim at 100k / 1M / 10M: " + " ".join(f"{x:+.1f}" for x in gap)
       + " dB", verdict="INFO")
    # spurs
    dfo = (NEAR * 1e6 / FREF - int(NEAR * 1e6 / FREF)) * FREF
    res = []
    for tag, mult in (("near off", 1), ("near on", 2)):
        exp = [k * mult * dfo for k in (1, 2, 3)]
        hit = fn.lines_near(outs[tag]["lines"], exp, 3 * outs[tag]["res"])
        res.append(all(h is not None for h in hit[:2]))
        print(f"  {tag}: expected " + ", ".join(f"{e / 1e3:.0f}" for e in exp) + " kHz; found "
              + ", ".join("-" if h is None else f"{h[0] / 1e3:.1f}" for h in hit)
              + "; strongest lines " + ", ".join(f"{fl / 1e3:.1f}" for fl, _ in sorted(outs[tag]["lines"], key=lambda t: -t[1])[:4]) + " kHz")
    ck("S1 spurs at k x 300 kHz (RR off) and k x 600 kHz (RR on), first two harmonics", all(res),
       f"RR off {'yes' if res[0] else 'no'}, RR on {'yes' if res[1] else 'no'}")
    # LMS
    g = m["g1"]
    kset, gf = fn.settle(g)
    ck("L1 LMS from 0.9 settles to 1/(1+a2) = 1.0159 within 0.5 %", abs(gf / G1_HAND - 1) <= 0.005,
       f"final {gf:.4f}, settled (1 %) by cycle {kset * 200:,}")
    # technique
    j = {t: outs[t]["j40"] * 1e15 for t in ("5.2 on", "5.2 off", "6.2 off")}
    j["6.2 on"] = m["j40"] * 1e15
    j["6.2 off ideal DTC"] = outs["6.2 off ideal"]["j40"] * 1e15
    print(f"  diagnostic: 6.2 GHz without RR, ideal DTC: {j['6.2 off ideal DTC']:.0f} fs (with the INL {j['6.2 off']:.0f}, "
          f"with RR {j['6.2 on']:.0f}): " + ("clipping is not the cause; the INL over the doubled code range is"
          if j["6.2 off ideal DTC"] / j["6.2 on"] < 1.1 else "clipping alone raises it"))
    ck("T1 range reduction: 5.2 GHz jitter falls > 2x; 6.2 GHz within 25 %",
       j["5.2 off"] / j["5.2 on"] > 2 and abs(j["6.2 off"] / j["6.2 on"] - 1) <= 0.25,
       f"5.2 GHz {j['5.2 off']:.0f} -> {j['5.2 on']:.0f} fs (chip 259 -> 84); 6.2 GHz {j['6.2 off']:.0f} -> {j['6.2 on']:.0f} (85 -> 81)")
    out = dict(rows=rows, bw=dict(pllsim_3db=b3, pllsim_cross=bc, hand_3db=h3, hand_cross=hc, inband_db=inb),
               noise=dict(pn=m["mk"], hand=mh, chip=MEAS["mk"], j=m["j100"], j_hand=jh, j_chip=MEAS["j"] * 1e-15,
                          sig_in=SIG_IN), lms=dict(final=gf, hand=G1_HAND, settle=kset * 200), rr=j,
               spurs={t: outs[t]["lines"][:8] for t in ("near off", "near on")})
    json.dump(out, open(HERE / "results" / "f11_wu2021.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.7))
        fb, hb = fn.logbin(fh, H, fmin=10e3)
        ax[0].semilogx(fh, 20 * np.log10(np.abs(H)), color="#9ecbff", lw=0.4)
        ax[0].semilogx(fb, 20 * np.log10(np.abs(hb)), "o-", color="#1f6feb", ms=2.5, lw=0.8, label="PLLSim (measured)")
        ax[0].semilogx(fh, 20 * np.log10(np.abs(Hh)), "--", color="k", lw=1, label="hand model")
        ax[0].axvline(1.2e6, color="#cf222e", lw=0.8, ls=":", label="paper 1.2 MHz")
        ax[0].set(xlim=(2e4, 2e7), ylim=(-25, 6), xlabel="offset (Hz)", ylabel="|H| (dB)", title="loop: reference -> output")
        ax[0].legend(fontsize=7)
        ax[1].semilogx(f, L - v.DB2, color="#1f6feb", lw=0.5, label=f"PLLSim: {m['j100'] * 1e15:.1f} fs")
        ax[1].semilogx(f, Lh - v.DB2, "--", color="k", lw=1, label=f"hand budget: {jh * 1e15:.1f} fs")
        ax[1].plot([1e4, 1e5, 1e6, 1e7], [-112.07, -119.54, -122.52, -149.0], "o", color="#cf222e", mfc="white",
                   label="chip: 83.4 fs")
        ax[1].set(xlim=(1e3, 1e8), ylim=(-165, -100), xlabel="offset (Hz)", ylabel="L(f) at 3.1 GHz (dBc/Hz)",
                  title="noise from hand sources only")
        ax[1].legend(fontsize=7)
        ax[2].plot(np.arange(len(g)) * 200 / 1e3, g, color="#1f6feb", lw=0.8, label="PLLSim g1")
        ax[2].axhline(G1_HAND, color="k", ls="--", lw=1, label="hand 1/(1+a2)")
        ax[2].set(xlabel="reference cycles (thousands)", ylabel="LMS DTC gain", title="LMS locking")
        ax[2].legend(fontsize=7)
        for tg, col, lab in (("near off", "#cf222e", "RR off: k x 300 kHz"), ("near on", "#1f6feb", "RR on: k x 600 kHz")):
            ax[3].semilogx(outs[tg]["f"], outs[tg]["L"] - v.DB2, color=col, lw=0.5, label=lab)
        for k in range(1, 7):
            ax[3].axvline(k * dfo, color="k", lw=0.4, ls=":")
        ax[3].set(xlim=(1e5, 3e6), ylim=(-150, -60), xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)",
                  title="spurs, channel 41 fref + 300 kHz")
        ax[3].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "f11_wu2021.png")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, x, _ in rows if x == k) for k in ("PASS", "OPEN", "FAIL")}
    print(f"{n['PASS']} pass, {n['OPEN']} open, {n['FAIL']} fail")


if __name__ == "__main__":
    main()
