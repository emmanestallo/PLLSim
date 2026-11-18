"""F12. Functional check of the Mercandelli et al. type-I sampling PLL (JSSC 57(2), 2022): loop dynamics,
hand-budget noise, spur positions, LMS locking. No marker fitting; spur levels not checked.

Model: V12j's diagram (dsm, sign-LMS, dtc, ramp_spd with charge sharing C1 = 250 fF / C2 = 750 fF, gm R = 1,
lf_vco type I, RC section), with per-cycle probes so no VCO edges are kept.
Loop, from the paper: K_PD = 15.1 V/ns, K_F = 30 MHz/V, N = 25, fref = 500 MHz; the paper defines the
bandwidth as unity loop gain, f_BW = K_PD K_F / (2 pi N fref) = 5.77 MHz. The RC section after C2 is drawn
without values: its pole is put at 50 MHz (assumed, the middle of the 25-100 MHz bracket of V12j).
Noise sources by hand:
  sampler kT/C: sqrt(kT/C1) on the sample and sqrt(lambda kT/C2) / lambda after sharing, over the ramp
  -> 13.0 fs (the paper's Fig. 14: "< 20 fs")
  VCO: white FM from the 100 MHz marker (-147.75 dBc/Hz) -> 2.93 fs period jitter (by construction there)
  Not published, so absent: the SAW reference's noise (its datasheet was not obtained), the main DTC's
  jitter, the gm and buffer noise. The in-band floor is therefore expected to fall well under the chip's.
Checks, tolerances fixed before the first run:
  B1 loop (reference noise injected, 300 fs, only to measure H): |H| within 0.3 dB of the hand loop in band
     (100 kHz-1 MHz, |mean(H / H_hand)|);
     PLLSim crossover and -3 dB within 10 % of the hand loop (K_PD, charge-share IIR, hold, RC pole, K_F)
  B2 PLLSim crossover vs the paper's 5.77 MHz within 15 % (the hand loop includes the charge-share pole
     the paper's formula leaves out)
  N1 PLLSim vs hand budget, same sources: PN at 1 MHz and 10 MHz within 1 dB, jitter 10 kHz-100 MHz within 10 %
  N2 PLLSim vs chip: reported (the in-band sources are unpublished); the gap at 1 MHz is listed
  S1 spur positions, channel N + 2^-12 (122 kHz): lines at k x 122 kHz, first two harmonics
  L1 sign-LMS from g1 = 0.9 settles to the hand value 1 / (1 + 2 a2 G) within 0.5 % (a2 = -0.05, G = T0/FSR)
  Not modelled: the DPEC (digital phase-error correction that keeps the SPD in range; here the SPD never
  leaves its 51 ps range), so its function is not checked.

Record. The in-band check was "|H| 0 +- 0.3 dB over 100-500 kHz" before the first run; it became the
  ratio to the hand loop over 100 kHz-1 MHz, with crossings searched down from the top of the band, when
  the shared read-out was made robust after F10's first run (see functional.bw). The model did not change.
  Run 3: the hand loop had one cycle of delay too many (an explicit z^-1 on top of the hold; see F11);
  removed. Run 2's -3 dB read 11 % under that hand loop.
  Run 4 (18 Nov 2026): the charge-share kT/C, in ramp_spd and in this budget, was kT/(C1+C2); it is
  lambda kT/C2 (two floating capacitors: total charge is conserved, the switch noise drives only
  their difference), 3x lower at 250/750 fF. The hand kT/C fell from 19.1 to 13.0 fs. Run 3 is kept
  as results/f12_mercandelli2022_run3.*.

    python3 validation/f12_mercandelli2022.py [--plot]
"""
import argparse
import json
import math
import time

import numpy as np

import functional as fn
import v12j_mercandelli2022 as v
from bbpll import discrete_jitter, lib_bb, markers, pn, resolution
from common import FIG, HERE, plot_setup
from pllsim import run

FREF, N = v.FREF, v.NINT
FP = 50e6
LAM = v.C1 / (v.C1 + v.C2)
SIG_KTC = math.sqrt(fn.KB * 300 / v.C1 + LAM * fn.KB * 300 / v.C2 / LAM ** 2) / v.KPD
JIT_VCO = math.sqrt(10 ** (-147.75 / 10) * 1e8 ** 2 / (N * FREF) ** 3)
SETTLE, NA = 300_000, 300_000
A2 = -0.05
MEAS = dict(mk=[-120.54, -124.42], j=58.2)


def build(sig_ref, frac, a2, g1_0=0.9):
    p = dict(sig=sig_ref, h=0.0, gamma=1.0, jit=JIT_VCO)
    d = v.build(p, frac, a2, FP)
    d["sim"]["cycles"] = SETTLE + NA
    d["sim"]["pn_cycles"] = 1000
    d["blocks"] += [{"id": "pref", "type": "probe", "x": 0, "y": 0, "params": {}},
                    {"id": "pdiv", "type": "probe", "x": 0, "y": 0, "params": {}}]
    d["wires"] += [{"src": ["en", "t_n"], "dst": ["pref", "t"]}, {"src": ["core", "t"], "dst": ["pdiv", "t"]}]
    for b in d["blocks"]:
        if b["id"] == "lms":
            b["params"]["g1_0"] = g1_0
    return d


def one(sig_ref, frac, a2):
    d = build(sig_ref, frac, a2)
    f0 = next(b for b in d["blocks"] if b["id"] == "core")["params"]["f0"]
    r = run(d, lib_bb())
    sg = r.signals
    x = np.asarray(sg["pref.x"][-NA:])
    y = np.asarray(sg["pdiv.x"][-NA:]) - np.asarray(sg["dsm.qnext"][-NA:]) / f0
    g1 = np.asarray(sg["lms.g1"])[::200]
    del r, sg
    return f0, x, y, g1


def hand_H(f, f0):
    s = 2j * math.pi * f
    T = 1 / FREF
    zm1 = np.exp(-s * T)
    Lg = v.KPD * v.KF / (f0 * s) * LAM / (1 - (1 - LAM) * zm1) * (1 - zm1) / (s * T) / (1 + s / (2 * math.pi * FP))
    return Lg / (1 + Lg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    frac_sp = 2 ** -12 + 2 ** -24
    g = (1 / ((N + frac_sp) * FREF)) / v.FSR
    g1_hand = 1 / (1 + 2 * A2 * g)
    print(f"=== F12 Mercandelli JSSC 2022: f_BW (paper) {v.f_bw() / 1e6:.2f} MHz, lambda {LAM:.2f}, RC pole {FP / 1e6:.0f} MHz, "
          f"kT/C {SIG_KTC * 1e15:.1f} fs, VCO {JIT_VCO * 1e15:.2f} fs/period, LMS target {g1_hand:.4f}")
    rows = []

    def ck(name, ok, shown, verdict=None):
        vv = verdict or ("PASS" if ok else "FAIL")
        rows.append((name, vv, shown))
        print(f"{vv}  {name:60s} {shown}")

    # B: loop, reference noise injected only here
    f0, x, y, _ = one(300e-15, 2 ** -14 + 2 ** -24, 0.0)
    fh, H = fn.xfer(x, y, FREF)
    Hh = hand_H(fh, f0)
    b3, bc, inb = fn.bw(fh, H, Hh, inband=(100e3, 1e6))
    h3, hc = fn.bw_hand(fh, Hh)
    print(f"  ran loop ({time.time() - t0:.0f} s)", flush=True)
    ck("B1 |H| vs hand in band within 0.3 dB; crossover and -3 dB within 10 %",
       abs(inb) <= 0.3 and abs(bc / hc - 1) <= 0.1 and abs(b3 / h3 - 1) <= 0.1,
       f"in band {inb:+.2f} dB; crossover {bc / 1e6:.2f} vs {hc / 1e6:.2f} MHz; -3 dB {b3 / 1e6:.2f} vs {h3 / 1e6:.2f} MHz")
    ck("B2 PLLSim crossover vs paper 5.77 MHz (15 %)", abs(bc / v.f_bw() - 1) <= 0.15, f"{bc / 1e6:.2f} MHz")
    # N: hand sources only
    f0n, _, yn, g1n = one(0.0, 2 ** -14 + 2 ** -24, 0.0)
    f, L, _ = pn(yn, FREF, f0n, 1e3, FREF / 2)
    Lh, jh = fn.hand_budget(f, hand_H(f, f0n), SIG_KTC, f0n, FREF, JIT_VCO, 1e4, 100e6)
    m = (f >= 1e4) & (f <= 100e6)
    jn = math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * f0n)
    mk, mh = markers(f, L, [1e6, 1e7]), markers(f, Lh, [1e6, 1e7])
    print(f"  ran noise ({time.time() - t0:.0f} s)", flush=True)
    ck("N1 PLLSim vs hand: PN at 1 MHz / 10 MHz within 1 dB; jitter within 10 %",
       max(abs(p - q) for p, q in zip(mk, mh)) <= 1 and abs(jn / jh - 1) <= 0.1,
       f"PN {mk[0]:.1f} / {mk[1]:.1f} vs hand {mh[0]:.1f} / {mh[1]:.1f} dBc/Hz; jitter {jn * 1e15:.1f} vs {jh * 1e15:.1f} fs")
    ck("N2 PLLSim vs chip (reported)", None,
       f"chip {MEAS['mk'][0]:.1f} / {MEAS['mk'][1]:.1f} dBc/Hz, {MEAS['j']} fs; PLLSim {mk[0]:.1f} / {mk[1]:.1f}, {jn * 1e15:.1f} fs: "
       f"hand sources sit {MEAS['mk'][0] - mk[0]:+.1f} dB under the chip at 1 MHz", verdict="INFO")
    # S, L: near-integer channel with INL
    f0s, _, ys, g1s = one(0.0, frac_sp, A2)
    fs_, Ls, _ = pn(ys, FREF, f0s, 1e3, FREF / 2)
    _, lines = discrete_jitter(fs_, Ls, resolution(len(ys), FREF), f0s)
    dfo = frac_sp * FREF
    hit = fn.lines_near(lines, [dfo, 2 * dfo, 3 * dfo], 3 * resolution(len(ys), FREF))
    print(f"  ran spur/LMS ({time.time() - t0:.0f} s); expected {dfo / 1e3:.1f} kHz x k; found "
          + ", ".join("-" if h is None else f"{h[0] / 1e3:.1f}" for h in hit) + "; strongest "
          + ", ".join(f"{fl / 1e3:.1f}" for fl, _ in sorted(lines, key=lambda t: -t[1])[:4]) + " kHz")
    ck("S1 spurs at k x 122 kHz, first two harmonics", all(h is not None for h in hit[:2]),
       ", ".join("-" if h is None else f"{h[0] / 1e3:.1f} kHz" for h in hit))
    kset, gf = fn.settle(g1s)
    ck("L1 sign-LMS from 0.9 settles to 1/(1+2 a2 G) within 0.5 %", abs(gf / g1_hand - 1) <= 0.005,
       f"final {gf:.4f} vs {g1_hand:.4f}, settled (1 %) by cycle {kset * 200:,}")
    json.dump(dict(rows=rows, bw=dict(pllsim_3db=b3, pllsim_cross=bc, hand_3db=h3, hand_cross=hc, inband_db=inb,
                                      paper=v.f_bw()),
                   noise=dict(pn=mk, hand=mh, chip=MEAS["mk"], j=jn, j_hand=jh, sig_ktc=SIG_KTC),
                   lms=dict(final=gf, hand=g1_hand, settle=kset * 200), spurs=lines[:8]),
              open(HERE / "results" / "f12_mercandelli2022.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.7))
        fb, hb = fn.logbin(fh, H, fmin=100e3)
        ax[0].semilogx(fh, 20 * np.log10(np.abs(H)), color="#9ecbff", lw=0.4)
        ax[0].semilogx(fb, 20 * np.log10(np.abs(hb)), "o-", color="#1f6feb", ms=2.5, lw=0.8, label="PLLSim (measured)")
        ax[0].semilogx(fh, 20 * np.log10(np.abs(Hh)), "--", color="k", lw=1, label="hand model")
        ax[0].axvline(v.f_bw(), color="#cf222e", lw=0.8, ls=":", label="paper f_BW 5.77 MHz (unity gain)")
        ax[0].set(xlim=(1e5, 1e8), ylim=(-25, 6), xlabel="offset (Hz)", ylabel="|H| (dB)", title="loop: reference -> output")
        ax[0].legend(fontsize=7)
        ax[1].semilogx(f, L, color="#1f6feb", lw=0.5, label=f"PLLSim, hand sources: {jn * 1e15:.1f} fs")
        ax[1].semilogx(f, Lh, "--", color="k", lw=1, label=f"hand budget: {jh * 1e15:.1f} fs")
        ax[1].plot(v.MK_F, v.MK, "o", color="#cf222e", mfc="white", label="chip: 58.2 fs")
        ax[1].set(xlim=(1e3, 2.5e8), ylim=(-170, -95), xlabel="offset (Hz)", ylabel="L(f) at 12.5 GHz (dBc/Hz)",
                  title="noise from hand sources only")
        ax[1].legend(fontsize=7)
        ax[2].plot(np.arange(len(g1s)) * 200 / 1e3, g1s, color="#1f6feb", lw=0.8, label="PLLSim g1")
        ax[2].axhline(g1_hand, color="k", ls="--", lw=1, label="hand 1/(1+2 a2 G)")
        ax[2].set(xlabel="reference cycles (thousands)", ylabel="LMS DTC gain", title="sign-LMS locking")
        ax[2].legend(fontsize=7)
        ax[3].semilogx(fs_, Ls, color="#1f6feb", lw=0.5, label="INL a2 = -0.05, channel N + 2^-12")
        for k in range(1, 7):
            ax[3].axvline(k * dfo, color="k", lw=0.4, ls=":")
        ax[3].set(xlim=(5e4, 2e6), ylim=(-150, -60), xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)",
                  title="spurs at k x 122 kHz")
        ax[3].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "f12_mercandelli2022.png")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, x_, _ in rows if x_ == k) for k in ("PASS", "FAIL")}
    print(f"{n['PASS']} pass, {n['FAIL']} fail (N2 reported)")


if __name__ == "__main__":
    main()
