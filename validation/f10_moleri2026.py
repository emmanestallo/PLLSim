"""F10. Functional check of the Moleri et al. DTC-chopping bang-bang PLL (JSSC 2026): loop dynamics,
hand-budget noise, spur positions, LMS locking, chopping on/off. No marker fitting; spur levels not checked.

Model: V10's diagram (dsm, lms, two core dtc blocks with the measured static INL parabola, chop fixture,
bbpd, dlf, dco, divider), the half-period divider as a virtual DCO at 2 f0 (18.55 GHz); per-cycle probes;
the near-integer channel of the paper (21.3 kHz from 9.275 GHz: fractional word 2^-12 of the virtual DCO).
Noise sources by hand (paper Sec. V-A and Fig. 22; carrier of the DTC numbers: its 175 MHz edge):
  DTC white floor -163 dBc/Hz -> 85 fs per edge (on the reference path; white, so chopping leaves it)
  DTC flicker, 200 kHz corner -> -140 dBc/Hz at 1 kHz; it rides on the DTC, so chopping whitens it
  static INL 359.5 fs pp (measured): chopped, it is white with the variance of the even INL residue
  DCO: white FM from the chip's 10 MHz marker (-134.28 dBc/Hz, 10x the bandwidth: by construction there)
  BBPD: linearised, K_bb = sqrt(2/pi) / sigma_PD, plus its quantization (pi/2 - 1) sigma_PD^2 input-referred
  Not published, so absent: the 175 MHz reference's own noise, divider and buffer noise.
Loop: the paper gives about 1 MHz (set for minimum jitter) and no loop gains. alpha/beta = 1/128 and
  kdco = 10 kHz/LSB (assumed); beta is set by hand so that the hand loop's -3 dB is 1 MHz at the hand
  sigma_PD (solved together with the DCO jitter it lets through).
Checks, tolerances fixed before the first run:
  B1 PLLSim |H| (cross-spectrum of the 85 fs DTC noise and the output) within 0.5 dB of the hand loop at
     10-200 kHz (|mean(H / H_hand)|); -3 dB and crossover within 15 % of the hand loop (bang-bang: the gain
     depends on sigma_PD, checked separately)
  B2 PLLSim's own sigma_PD (probed at the BBPD) within 15 % of the hand value
  N1 chopping ON, PLLSim vs hand budget: PN at 100 kHz and 1 MHz within 1.5 dB, jitter 10 kHz-87.5 MHz
     within 15 % (bang-bang loops follow the linearised model less closely than linear ones)
  N2 PLLSim vs chip, reported: the chip's ON markers and 79.3 fs
  S1 chopping OFF: lines at k x 42.7 kHz (twice the 21.3 kHz channel offset: range reduction)
  T1 chopping ON: no line within 2 bins of 42.7 kHz (the INL spur is scrambled), and the 1 kHz PN falls
     when chopping is on (DTC flicker); chip -3.8 dB, hand value printed
  L1 LMS from g1 = 0.9 settles to the hand value 1 / (1 + a2) within 0.5 % (both chopping states)

Record. Run 1 read the in-band |H| as |mean H| over 10-50 kHz against 0 dB (+1.06 dB) and the crossover
  searching up from low offsets (0.11 MHz, a noise dip: the 85 fs reference noise is only ~30 % coherent
  with the output, so single bins scatter by tens of %). The shared read-out now takes |mean(H / H_hand)|
  over 10-200 kHz and searches crossings down from the top of the band. The model did not change.

    python3 validation/f10_moleri2026.py [--plot]
"""
import argparse
import json
import math
import time

import numpy as np

import functional as fn
import v10_moleri2024 as v10
import v10j_moleri2026 as vj
from bbpll import discrete_jitter, markers, out_phase, pn, resolution
from common import FIG, HERE, diagram, library, plot_setup
from pllsim import run

FREF, F0 = v10.FREF, v10.F0                       # virtual DCO 18.55 GHz; 9.275 GHz = F0 / 2
F0R = F0 / 2
DB2 = v10.DB2
SIG_DTC = math.sqrt(10 ** (-163 / 10) * FREF) / (2 * math.pi * FREF)
H_FL = vj.H_DTC_V                                  # -140 dBc/Hz at 1 kHz
JIT_DCO = math.sqrt(10 ** ((-134.28 + DB2) / 10) * 1e7 ** 2 / F0 ** 3)     # virtual DCO period jitter
KDCO, AB, MU = 10e3, 1 / 128, 2 ** -19
SKIP, NA = 400_000, 1_200_000              # one run at a time; 1.2M cycles resolve the 1 kHz marker
FS = v10.FRAC * FREF
CHIP = dict(mk_on=[-108.83, -111.25, -115.75, -134.28], j_on=79.3, d1k=-3.8)


def sig_inl():
    """rms of the chopped static INL: the even residue of a2 x^2 over the code the dsm produces."""
    d = diagram([("dsm", "dsm", {"n_int": v10.NINT, "frac": v10.FRAC, "order": 2, "bits": 16})], [],
                fref=FREF, cycles=400_000, pn_cycles=10)
    q = np.asarray(run(d, library()).signals["dsm.qacc"], float)
    tau = vj.A2_MEAS * v10.FSR * (0.5 + v10.G * q) ** 2
    A = np.vstack([np.ones_like(q), q]).T
    r = tau - A @ np.linalg.lstsq(A, tau, rcond=None)[0]
    return float(np.std(r))


def hand_L(z, beta, sig_pd):
    kbb = math.sqrt(2 / math.pi) / sig_pd
    return kbb * KDCO / (F0 * FREF) * (beta + beta * AB / (1 - 1 / z)) * (1 / z) / (1 - 1 / z)


def hand_H(f, beta, sig_pd):
    L = hand_L(np.exp(2j * math.pi * f / FREF), beta, sig_pd)
    return L / (1 + L)


def dco_at_pd(f, H):
    """rms DCO time error left at the PD: white FM through |1 - H|^2."""
    s = F0 * JIT_DCO ** 2 / (2 * math.pi ** 2 * f ** 2) * np.abs(1 - H) ** 2
    return math.sqrt(np.trapezoid(s, f))


def design(sig_src):
    """Solve sigma_PD and beta together so the hand loop's -3 dB is 1 MHz."""
    f = np.logspace(2, math.log10(FREF / 2), 4000)
    sig_pd, beta = 1.2 * sig_src, 1.0
    for _ in range(30):
        lo, hi = 1e-3, 1e3
        for _ in range(60):                                          # beta for -3 dB = 1 MHz at this sigma_PD
            beta = math.sqrt(lo * hi)
            b3, _ = fn.bw_hand(f, hand_H(f, beta, sig_pd))
            lo, hi = (beta, hi) if b3 < 1e6 else (lo, beta)
        sig_pd = math.sqrt(sig_src ** 2 + dco_at_pd(f, hand_H(f, beta, sig_pd)) ** 2)
    return beta, sig_pd


def build(beta, chop):
    p = dict(sig=SIG_DTC, h=0.0, gamma=1.0, beta=beta, jit=JIT_DCO)
    d = vj.build(p, chop, SKIP + NA)
    d["sim"]["pn_cycles"] = 1000
    for b in d["blocks"]:
        if b["id"] == "chop":
            b["params"]["h"] = H_FL
        if b["id"] == "lms":
            b["params"].update(g1_0=0.9, mu1=MU)
        if b["id"] == "dco":
            b["params"]["kdco"] = KDCO
        if b["id"] == "dlf":
            b["params"].update(alpha=beta * AB, beta=beta)
    d["blocks"] += [{"id": i, "type": "probe", "x": 0, "y": 0, "params": {}} for i in ("pref", "ppr", "ppd")]
    d["wires"] += [{"src": ["en", "t_n"], "dst": ["pref", "t"]}, {"src": ["chop", "r"], "dst": ["ppr", "t"]},
                   {"src": ["chop", "d"], "dst": ["ppd", "t"]}]
    return d


def one(beta, chop):
    d = build(beta, chop)
    r = run(d, v10.lib10())
    y = out_phase(r, d, SKIP)
    sg = r.signals
    x = np.asarray(sg["pref.x"][SKIP:])
    epd = np.asarray(sg["ppd.x"][SKIP:]) - np.asarray(sg["ppr.x"][SKIP:])
    g1 = np.asarray(sg["lms.g1"])[::500]
    del r, sg
    return x, np.asarray(y), float(np.std(epd - np.mean(epd))), g1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    s_inl = sig_inl()
    s_fl = math.sqrt(H_FL * math.log((SKIP + NA) / 2))              # chopped flicker: its whole power, white
    sig_src = math.sqrt(SIG_DTC ** 2 + s_inl ** 2 + s_fl ** 2)
    beta, sig_pd = design(sig_src)
    g1_hand = 1 / (1 + vj.A2_MEAS)
    print(f"=== F10 Moleri JSSC 2026: DTC white {SIG_DTC * 1e15:.0f} fs, chopped INL {s_inl * 1e15:.0f} fs, chopped flicker "
          f"{s_fl * 1e15:.0f} fs -> sources {sig_src * 1e15:.0f} fs; DCO {JIT_DCO * 1e15:.2f} fs/period (virtual); hand sigma_PD "
          f"{sig_pd * 1e15:.0f} fs, beta {beta:.3f}; LMS target {g1_hand:.4f}", flush=True)
    rows = []

    def ck(name, ok, shown, verdict=None):
        vv = verdict or ("PASS" if ok else "FAIL")
        rows.append((name, vv, shown))
        print(f"{vv}  {name:60s} {shown}", flush=True)

    x, y_on, spd_on, g_on = one(beta, True)
    print(f"  ran chopping ON ({time.time() - t0:.0f} s)", flush=True)
    fh, H = fn.xfer(x, y_on, FREF)
    Hh = hand_H(fh, beta, sig_pd)
    b3, bc, inb = fn.bw(fh, H, Hh, inband=(10e3, 200e3))
    h3, hc = fn.bw_hand(fh, Hh)
    ck("B1 |H| vs hand in band within 0.5 dB; -3 dB and crossover within 15 %",
       abs(inb) <= 0.5 and abs(b3 / h3 - 1) <= 0.15 and abs(bc / hc - 1) <= 0.15,
       f"in band {inb:+.2f} dB; -3 dB {b3 / 1e6:.2f} vs {h3 / 1e6:.2f} MHz; crossover {bc / 1e6:.2f} vs {hc / 1e6:.2f} MHz")
    ck("B2 sigma_PD in PLLSim vs hand (15 %)", abs(spd_on / sig_pd - 1) <= 0.15,
       f"{spd_on * 1e15:.0f} vs {sig_pd * 1e15:.0f} fs")
    f, L, _ = pn(y_on, FREF, F0, 300, FREF / 2)
    Hf = hand_H(f, beta, sig_pd)
    s_in = math.sqrt(sig_src ** 2 + (math.pi / 2 - 1) * sig_pd ** 2)
    Lh, jh = fn.hand_budget(f, Hf, s_in, F0, FREF, JIT_DCO, 1e4, FREF / 2)
    m = (f >= 1e4)
    jn = math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * F0)
    mk = markers(f, L, [1e3, 1e4, 1e5, 1e6, 1e7])
    mh = markers(f, Lh, [1e5, 1e6])
    ck("N1 ON: PLLSim vs hand, PN at 100 kHz / 1 MHz within 1.5 dB; jitter within 15 %",
       abs(mk[2] - mh[0]) <= 1.5 and abs(mk[3] - mh[1]) <= 1.5 and abs(jn / jh - 1) <= 0.15,
       f"PN {mk[2] - DB2:.1f} / {mk[3] - DB2:.1f} vs hand {mh[0] - DB2:.1f} / {mh[1] - DB2:.1f} dBc/Hz (9.275 GHz); "
       f"jitter {jn * 1e15:.1f} vs {jh * 1e15:.1f} fs")
    ck("N2 ON: PLLSim vs chip (reported)", None,
       "chip minus PLLSim at 10k / 100k / 1M / 10M: " + " ".join(f"{c - (p_ - DB2):+.1f}" for c, p_ in zip(CHIP['mk_on'], mk[1:]))
       + f" dB; jitter {jn * 1e15:.1f} vs {CHIP['j_on']} fs", verdict="INFO")
    res = resolution(len(y_on), FREF)
    _, lines_on = discrete_jitter(f, L, res, F0)
    del x, y_on
    _, y_off, spd_off, g_off = one(beta, False)
    print(f"  ran chopping OFF ({time.time() - t0:.0f} s)", flush=True)
    fo, Lo, _ = pn(y_off, FREF, F0, 300, FREF / 2)
    _, lines_off = discrete_jitter(fo, Lo, res, F0)
    hit = fn.lines_near(lines_off, [FS, 2 * FS, 3 * FS], 3 * res)
    ck("S1 OFF: lines at k x 42.7 kHz, first two harmonics", all(h is not None for h in hit[:2]),
       ", ".join("-" if h is None else f"{h[0] / 1e3:.1f} kHz" for h in hit))
    gone = fn.lines_near(lines_on, [FS], 2 * res)[0] is None
    mko = markers(fo, Lo, [1e3])
    d1k = mk[0] - mko[0]
    d1k_hand = -10 * math.log10(1 + 2 * H_FL / 1e3 / (2 * s_in ** 2 / FREF))      # flicker vs in-band white at 1 kHz
    ck("T1 ON: no 42.7 kHz line; 1 kHz PN lower with chopping", gone and d1k < 0,
       f"line {'gone' if gone else 'present'}; 1 kHz ON - OFF {d1k:+.1f} dB (hand {d1k_hand:+.1f}, chip {CHIP['d1k']})")
    k1, gf1 = fn.settle(g_on)
    k2, gf2 = fn.settle(g_off)
    ck("L1 LMS from 0.9 settles to 1/(1+a2) within 0.5 % (ON and OFF)",
       abs(gf1 / g1_hand - 1) <= 0.005 and abs(gf2 / g1_hand - 1) <= 0.005,
       f"ON {gf1:.4f}, OFF {gf2:.4f} vs {g1_hand:.4f}; settled (1 %) by cycle {k1 * 500:,} / {k2 * 500:,}")
    json.dump(dict(rows=rows, design=dict(beta=beta, sig_pd=sig_pd, sig_src=sig_src, s_inl=s_inl, s_fl=s_fl),
                   bw=dict(pllsim_3db=b3, pllsim_cross=bc, hand_3db=h3, hand_cross=hc, inband_db=inb, paper=1e6),
                   sig_pd=dict(on=spd_on, off=spd_off), noise=dict(pn=mk, hand=mh, j=jn, j_hand=jh),
                   d1k=dict(pllsim=d1k, hand=d1k_hand, chip=CHIP["d1k"]), lms=dict(on=gf1, off=gf2, hand=g1_hand),
                   lines_off=lines_off[:8]),
              open(HERE / "results" / "f10_moleri2026.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.7))
        fb, hb = fn.logbin(fh, H, fmin=10e3)
        ax[0].semilogx(fb, 20 * np.log10(np.abs(hb)), "o-", color="#1f6feb", ms=2.5, lw=0.8, label="PLLSim (measured)")
        ax[0].semilogx(fh, 20 * np.log10(np.abs(Hh)), "--", color="k", lw=1, label="hand (linearised BBPD)")
        ax[0].axvline(1e6, color="#cf222e", lw=0.8, ls=":", label="paper ~1 MHz")
        ax[0].set(xlim=(1e4, 2e7), ylim=(-25, 6), xlabel="offset (Hz)", ylabel="|H| (dB)", title="loop: reference -> output")
        ax[0].legend(fontsize=7)
        ax[1].semilogx(fo, Lo - DB2, color="#cf222e", lw=0.4, label="PLLSim chopping OFF")
        ax[1].semilogx(f, L - DB2, color="#1f6feb", lw=0.5, label=f"PLLSim chopping ON: {jn * 1e15:.1f} fs")
        ax[1].semilogx(f, Lh - DB2, "--", color="k", lw=1, label=f"hand budget, ON: {jh * 1e15:.1f} fs")
        ax[1].plot(v10.MK_F, CHIP["mk_on"], "o", color="k", mfc="white", label="chip, ON: 79.3 fs")
        ax[1].set(xlim=(1e3, 1e8), ylim=(-160, -80), xlabel="offset (Hz)", ylabel="L(f) at 9.275 GHz (dBc/Hz)",
                  title="hand sources; chopping on and off")
        ax[1].legend(fontsize=7)
        ax[2].plot(np.arange(len(g_on)) * 500 / 1e3, g_on, color="#1f6feb", lw=0.8, label="g1, chopping ON")
        ax[2].plot(np.arange(len(g_off)) * 500 / 1e3, g_off, color="#cf222e", lw=0.8, label="g1, chopping OFF")
        ax[2].axhline(g1_hand, color="k", ls="--", lw=1, label="hand 1/(1+a2)")
        ax[2].set(xlabel="reference cycles (thousands)", ylabel="LMS DTC gain", title="LMS locking")
        ax[2].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "f10_moleri2026.png")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, x_, _ in rows if x_ == k) for k in ("PASS", "FAIL")}
    print(f"{n['PASS']} pass, {n['FAIL']} fail (N2 reported)")


if __name__ == "__main__":
    main()
