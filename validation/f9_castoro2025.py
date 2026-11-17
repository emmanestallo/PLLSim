"""F9. Functional check of the Castoro et al. multi-DTC bang-bang PLL (JSSC 2025): loop dynamics, hand-budget
noise, spur positions, LMS locking, and both halves of the technique (noise averaging over three DTC/PD
paths, cancellation of the first and second spur harmonics at 120 degrees). No fitting; no spur levels.

Model: V9j's diagram (one or three dsm/lms/dtc/bbpd paths, avg3, tshift as the ideal multi-phase divider and
auxiliary DTCs, dlf, dco), in the configuration of the authors' Fig. 4 model: fref 250 MHz, 10 GHz + 60 kHz,
240 ps DTC, MASH 1-1 per path with phase preset h/3; per-cycle probes.
Noise sources:
  loop and noise checks: exactly the Fig. 4 model's (published): white reference 250 fs rms, DCO
  -118 dBc/Hz at 1 MHz (white FM); BBPD linearised as in F10
  averaging check: the DTC noise is not published, so 250 fs per DTC is assumed, with 50 fs of reference
  noise (assumed), so the DTCs dominate in band as the paper says they do on the chip
Loop: no bandwidth or gains published; 1.27 MHz (eq. (8)'s optimum for the Fig. 4 noise, assumed) sets beta
  through the hand loop (alpha/beta = 1/128, kdco 10 kHz/LSB, assumed).
Checks, tolerances fixed before the first run:
  B1 one path: PLLSim |H| within 0.5 dB of the hand loop at 10-200 kHz; -3 dB and crossover within 15 %
  B2 PLLSim sigma_PD within 15 % of the hand value
  N1 one path, Fig. 4 noise: PLLSim vs hand, PN at 100 kHz and 1 MHz within 1.5 dB, jitter within 15 %
  T1 averaging: three aligned paths lower the in-band PN (100-300 kHz) against one path by the hand value
     (independent DTC and PD-quantization noise divided by 3, common reference noise not) within 1 dB;
     chip "about 4.8 dB" printed
  S1 one path with INL: lines at k x 60 kHz (k = 1, 2, 3)
  T2 three paths at 120 degrees with INL: the lines at 60 and 120 kHz are gone, the one at 180 kHz stays
  L1 LMS gains (one path; and each of the three at 120 degrees) from 0.9 settle to 1 / (1 + 2 a2 G) within 0.5 %
  Not modelled: the auxiliary-DTC offset calibration and the digital phase generator of Fig. 9 (tshift is
  their converged ideal), so their locking is not shown.

Record. Run 1's hand value for T1 counted only the white input-referred noise (4.59 dB) and left out the
  DCO noise that the loop lets through at 100-300 kHz, which is comparable to the averaged floor; PLLSim
  gave 3.15 dB. The hand value now uses the full hand budget (as N1 does) over the same band. S1 (all
  three harmonics in one path) failed as declared: the 180 kHz line is about 5 dB over the floor there,
  under the 10 dB detection threshold; it is the line that remains at 120 degrees (T2).

    python3 validation/f9_castoro2025.py [--plot]
"""
import argparse
import json
import math
import time

import numpy as np

import functional as fn
import v9_castoro2023 as v9
import v9j_castoro2025 as vj
from bbpll import discrete_jitter, markers, out_phase, pn, resolution
from common import FIG, HERE, plot_setup
from pllsim import run

FREF, F0, FS = vj.FREF, vj.F0, vj.FS
KDCO, AB, MU = vj.KDCO, 1 / 128, 2 ** -19
JIT_DCO = vj.JIT_DCO
SKIP, NA = 400_000, 600_000
FBW = 1.27e6


def hand_H(f, beta, sig_pd):
    z = np.exp(2j * math.pi * f / FREF)
    L = math.sqrt(2 / math.pi) / sig_pd * KDCO / (F0 * FREF) * (beta + beta * AB / (1 - 1 / z)) * (1 / z) / (1 - 1 / z)
    return L / (1 + L)


def dco_at_pd(f, H):
    s = F0 * JIT_DCO ** 2 / (2 * math.pi ** 2 * f ** 2) * np.abs(1 - H) ** 2
    return math.sqrt(np.trapezoid(s, f))


def design(sig_src):
    f = np.logspace(2, math.log10(FREF / 2), 4000)
    sig_pd, beta = 1.2 * sig_src, 1.0
    for _ in range(30):
        lo, hi = 1e-3, 1e3
        for _ in range(60):
            beta = math.sqrt(lo * hi)
            b3, _ = fn.bw_hand(f, hand_H(f, beta, sig_pd))
            lo, hi = (beta, hi) if b3 < FBW else (lo, beta)
        sig_pd = math.sqrt(sig_src ** 2 + dco_at_pd(f, hand_H(f, beta, sig_pd)) ** 2)
    return beta, sig_pd


def one(nbr, theta, a2, sig_ref, sig_dtc, beta):
    d = vj.build(nbr, theta, (1.0,) * nbr, SKIP + NA, sig=sig_ref, beta=beta)
    d["sim"]["pn_cycles"] = 1000
    for b in d["blocks"]:
        if b["id"].startswith("dtc"):
            b["params"].update(a2=a2, jitter=sig_dtc)
        if b["id"].startswith("lms"):
            b["params"].update(g1_0=0.9, mu1=MU)
    d["blocks"] += [{"id": i, "type": "probe", "x": 0, "y": 0, "params": {}} for i in ("pref", "ppr", "ppd")]
    d["wires"] += [{"src": ["en", "t_n"], "dst": ["pref", "t"]}, {"src": ["dtc0", "t_d"], "dst": ["ppr", "t"]},
                   {"src": ["div", "div"], "dst": ["ppd", "t"]}]
    r = run(d, v9.lib9())
    r.signals["dsm.qacc"] = r.signals["dsm0.qacc"]
    y = np.asarray(out_phase(r, d, SKIP))
    sg = r.signals
    x = np.asarray(sg["pref.x"][SKIP:])
    e = np.asarray(sg["ppd.x"][SKIP:]) - np.asarray(sg["ppr.x"][SKIP:])
    g1 = [np.asarray(sg[f"lms{i}.g1"])[::500] for i in range(nbr)]
    del r, sg
    f, L, _ = pn(y, FREF, F0, 1e3, FREF / 2)
    return dict(x=x, y=y, spd=float(np.std(e - np.mean(e))), g1=g1, f=f, L=L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    beta, sig_pd = design(vj.SIG_REF)
    g1_hand = 1 / (1 + 2 * vj.A2 * vj.G)
    print(f"=== F9 Castoro JSSC 2025 (Fig. 4 model): ref {vj.SIG_REF * 1e15:.0f} fs, DCO {JIT_DCO * 1e15:.2f} fs/period; hand sigma_PD "
          f"{sig_pd * 1e15:.0f} fs, beta {beta:.3f} for {FBW / 1e6:.2f} MHz; LMS target {g1_hand:.4f}", flush=True)
    rows = []

    def ck(name, ok, shown, verdict=None):
        vv = verdict or ("PASS" if ok else "FAIL")
        rows.append((name, vv, shown))
        print(f"{vv}  {name:60s} {shown}", flush=True)

    o = one(1, 0.0, 0.0, vj.SIG_REF, 0.0, beta)
    print(f"  ran loop/noise ({time.time() - t0:.0f} s)", flush=True)
    fh, H = fn.xfer(o["x"], o["y"], FREF)
    Hh = hand_H(fh, beta, sig_pd)
    b3, bc, inb = fn.bw(fh, H, Hh, inband=(10e3, 200e3))
    h3, hc = fn.bw_hand(fh, Hh)
    ck("B1 one path: |H| vs hand within 0.5 dB in band; -3 dB, crossover within 15 %",
       abs(inb) <= 0.5 and abs(b3 / h3 - 1) <= 0.15 and abs(bc / hc - 1) <= 0.15,
       f"in band {inb:+.2f} dB; -3 dB {b3 / 1e6:.2f} vs {h3 / 1e6:.2f} MHz; crossover {bc / 1e6:.2f} vs {hc / 1e6:.2f} MHz")
    ck("B2 sigma_PD in PLLSim vs hand (15 %)", abs(o["spd"] / sig_pd - 1) <= 0.15, f"{o['spd'] * 1e15:.0f} vs {sig_pd * 1e15:.0f} fs")
    f, L = o["f"], o["L"]
    s_in = math.sqrt(vj.SIG_REF ** 2 + (math.pi / 2 - 1) * sig_pd ** 2)
    Lh, jh = fn.hand_budget(f, hand_H(f, beta, sig_pd), s_in, F0, FREF, JIT_DCO, 1e4, FREF / 2)
    m = f >= 1e4
    jn = math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * F0)
    mk, mh = markers(f, L, [1e5, 1e6]), markers(f, Lh, [1e5, 1e6])
    ck("N1 one path: PLLSim vs hand, PN at 100 kHz / 1 MHz within 1.5 dB; jitter within 15 %",
       max(abs(p - q) for p, q in zip(mk, mh)) <= 1.5 and abs(jn / jh - 1) <= 0.15,
       f"PN {mk[0]:.1f} / {mk[1]:.1f} vs hand {mh[0]:.1f} / {mh[1]:.1f} dBc/Hz; jitter {jn * 1e15:.1f} vs {jh * 1e15:.1f} fs")
    f_n, L_n, Lh_n = f, L, Lh
    del o
    # T1: noise averaging, DTC noise dominant (assumed levels)
    sr, sd = 50e-15, 250e-15
    av = {}
    for nbr in (1, 3):
        oo = one(nbr, 0.0, 0.0, sr, sd, beta)
        av[nbr] = (oo["f"], oo["L"], oo["spd"])
        del oo
        print(f"  ran averaging, {nbr} path(s) ({time.time() - t0:.0f} s)", flush=True)
    spd1 = av[1][2]
    fb_ = np.linspace(100e3, 300e3, 400)

    def hand_band(s_in2, spd):
        """Full hand budget over 100-300 kHz: white input-referred noise through |H|^2 plus the DCO through
        |1 - H|^2 (run 1 of this check left the DCO term out)."""
        Hb = hand_H(fb_, beta, spd)
        Lb, _ = fn.hand_budget(fb_, Hb, math.sqrt(s_in2), F0, FREF, JIT_DCO, fb_[0], fb_[-1])
        return 10 * math.log10(np.mean(10 ** (Lb / 10)))
    tot1 = sr ** 2 + sd ** 2 + (math.pi / 2 - 1) * spd1 ** 2
    tot3 = sr ** 2 + (sd ** 2 + (math.pi / 2 - 1) * av[3][2] ** 2) / 3
    drop_hand = hand_band(tot1, spd1) - hand_band(tot3, av[3][2])
    drop_white = 10 * math.log10(tot1 / tot3)

    def band(fq, Lq):
        mm = (fq >= 100e3) & (fq <= 300e3)
        return 10 * math.log10(np.mean(10 ** (Lq[mm] / 10)))
    drop = band(*av[1][:2]) - band(*av[3][:2])
    ck("T1 averaging: in-band drop, 3 aligned paths vs 1, within 1 dB of hand", abs(drop - drop_hand) <= 1,
       f"{drop:.2f} dB vs hand {drop_hand:.2f} dB (white sources alone {drop_white:.2f}; PD jitter {spd1 * 1e15:.0f} / "
       f"{av[3][2] * 1e15:.0f} fs); chip: about 4.8 dB")
    # S1, T2, L1 with INL
    res = resolution(NA, FREF)
    exp = [FS, 2 * FS, 3 * FS]
    o1 = one(1, 0.0, vj.A2, vj.SIG_REF, 0.0, beta)
    _, l1 = discrete_jitter(o1["f"], o1["L"], res, F0)
    h1 = fn.lines_near(l1, exp, 3 * res)
    g_single = o1["g1"]
    f_s, L_s = o1["f"], o1["L"]
    del o1
    print(f"  ran one path with INL ({time.time() - t0:.0f} s)", flush=True)
    ck("S1 one path: lines at 60, 120, 180 kHz", all(h is not None for h in h1),
       ", ".join("-" if h is None else f"{h[0] / 1e3:.1f}" for h in h1) + " kHz")
    o3 = one(3, 120.0, vj.A2, vj.SIG_REF, 0.0, beta)
    _, l3 = discrete_jitter(o3["f"], o3["L"], res, F0)
    h3l = fn.lines_near(l3, exp, 3 * res)
    g_three = o3["g1"]
    f_3, L_3 = o3["f"], o3["L"]
    del o3
    print(f"  ran three paths at 120 deg ({time.time() - t0:.0f} s)", flush=True)
    ck("T2 120 deg: 60 and 120 kHz lines gone, 180 kHz line stays", h3l[0] is None and h3l[1] is None and h3l[2] is not None,
       "60: " + ("gone" if h3l[0] is None else "present") + ", 120: " + ("gone" if h3l[1] is None else "present")
       + ", 180: " + ("present" if h3l[2] is not None else "gone"))
    fin = [fn.settle(g)[1] for g in g_single + g_three]
    ck("L1 LMS gains (1 path; 3 paths) from 0.9 settle to 1/(1+2 a2 G) within 0.5 %",
       all(abs(x / g1_hand - 1) <= 0.005 for x in fin),
       " ".join(f"{x:.4f}" for x in fin) + f" vs {g1_hand:.4f}; settled (1 %) by cycle "
       + f"{max(fn.settle(g)[0] for g in g_single + g_three) * 500:,}")
    json.dump(dict(rows=rows, design=dict(beta=beta, sig_pd=sig_pd),
                   bw=dict(pllsim_3db=b3, pllsim_cross=bc, hand_3db=h3, hand_cross=hc, inband_db=inb),
                   noise=dict(pn=mk, hand=mh, j=jn, j_hand=jh), averaging=dict(drop=drop, hand=drop_hand, white_only=drop_white, chip=4.8),
                   lms=dict(final=fin, hand=g1_hand), lines_single=l1[:8], lines_120=l3[:8]),
              open(HERE / "results" / "f9_castoro2025.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.7))
        fb, hb = fn.logbin(fh, H, fmin=10e3)
        ax[0].semilogx(fb, 20 * np.log10(np.abs(hb)), "o-", color="#1f6feb", ms=2.5, lw=0.8, label="PLLSim (measured)")
        ax[0].semilogx(fh, 20 * np.log10(np.abs(Hh)), "--", color="k", lw=1, label="hand (linearised BBPD)")
        ax[0].set(xlim=(1e4, 3e7), ylim=(-25, 6), xlabel="offset (Hz)", ylabel="|H| (dB)", title="loop: reference -> output")
        ax[0].legend(fontsize=7)
        ax[1].semilogx(av[1][0], av[1][1], color="#cf222e", lw=0.5, label="1 DTC path")
        ax[1].semilogx(av[3][0], av[3][1], color="#1f6feb", lw=0.5, label=f"3 aligned paths: {drop:.1f} dB lower in band")
        ax[1].set(xlim=(1e4, 1e8), ylim=(-160, -95), xlabel="offset (Hz)", ylabel="L(f) at 10 GHz (dBc/Hz)",
                  title="noise averaging (DTC noise assumed 250 fs)")
        ax[1].legend(fontsize=7)
        ax[2].semilogx(f_s, L_s, color="#cf222e", lw=0.5, label="1 path: lines at 60, 120, 180 kHz")
        ax[2].semilogx(f_3, L_3, color="#1f6feb", lw=0.5, label="3 paths at 120 deg: only 180 kHz")
        for k in (1, 2, 3):
            ax[2].axvline(k * FS, color="k", lw=0.5, ls=":")
        ax[2].set(xlim=(2e4, 1e6), ylim=(-140, -60), xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", title="spur cancellation")
        ax[2].legend(fontsize=7)
        for i, g in enumerate(g_three):
            ax[3].plot(np.arange(len(g)) * 500 / 1e3, g, lw=0.8, color=("#1f6feb", "#8250df", "#0a7d6e")[i],
                       label=f"3 paths at 120 deg: g1 of path {i}")
        ax[3].plot(np.arange(len(g_single[0])) * 500 / 1e3, g_single[0], lw=0.8, color="#cf222e", ls="--", label="1 path")
        ax[3].axhline(g1_hand, color="k", ls="--", lw=1, label="hand 1/(1+2 a2 G)")
        ax[3].set(xlabel="reference cycles (thousands)", ylabel="LMS DTC gain", title="LMS locking (each path)")
        ax[3].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "f9_castoro2025.png")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, x_, _ in rows if x_ == k) for k in ("PASS", "FAIL")}
    print(f"{n['PASS']} pass, {n['FAIL']} fail")


if __name__ == "__main__":
    main()
