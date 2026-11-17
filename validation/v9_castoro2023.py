"""V9. G. Castoro et al., "A 9.25GHz Digital PLL with Fractional-Spur Cancellation Based on a Multi-DTC
Topology," ISSCC 2023, paper 4.5.

A DTC-based fractional-N bang-bang PLL with three DTC/BBPD branches in parallel whose outputs are averaged
(x 1/3). Aligned, the three independent DTC noises average down (the paper: in-band PN about 4.8 dB lower,
random jitter 86.0 -> 69.2 fs). Shifted by 120 degrees, the fractional-spur harmonics not divisible by 3
cancel.

Built from the normal library on the signal path (three dsm, three lms, three dtc with the a2 INL bow,
three bbpd, dlf, dco, divider) plus fixtures: avg3 (the 1/3 sum), tshift (the multi-phase divider and
auxiliary DTCs of Fig. 4.5.2, ideal: each branch's divider edge moves by (QE_i - QE_0) Tdco) and one
edge_noise per branch (that DTC's noise, independent of the others).

Published, used as inputs:
  fref 250 MHz, FCW = 37 + 2^-12 (9.25 GHz, spur at 61 kHz), MASH 1-1, DTCs on the reference paths, one
  sign-LMS per DTC, phase shift by preloading the DSM accumulator (PCW = 1/3, 2/3), DCO; "the in-band
  phase noise is dominated by the DTC contribution"; PN markers, three aligned DTCs (Fig. 4.5.4, T1):
  10 kHz -106.22, 100 kHz -110.20, 1 MHz -117.22, 10 MHz -134.00 dBc/Hz; worst spur aligned -49.6 dBc
  (60 kHz).
Assumed: all PD-input noise belongs to the DTCs (independent per branch; the paper says the DTC dominates
  in band); DCO white FM; INL a parabola (VS-DTC bow, Fig. 4.5.1), the same in all three DTCs (no
  mismatch: the paper does not publish it); alpha/beta = 1/128; LMS mu = 2^-20.
Calibration, then frozen (declared before the first run, the V8 run-2 rule): random part, three aligned
  ideal DTCs, to the four markers, 10 MHz within 0.5 dB, bandwidth by 1 MHz; the BBPD input sigma
  bracketed by corner A (sigma_w = 0) and corner B (the largest sigma_w whose 1 MHz fit is within
  0.5 dB of the best one); then
  a2 per corner so the aligned 61 kHz line is -49.6 dBc.
Predictions (nothing re-tuned). Tolerances fixed before the first run:
  P1  noise averaging: random jitter 1 kHz-100 MHz, single DTC / three aligned DTCs: 85.97 / 69.16 =
      1.243 (+-10 %). (Re-declared before the first prediction ran: run 1 stopped in calibration, and
      every grid point that fits the oscillator and in-band markers misses 1 MHz by about -3.8 dB, a
      bias the ratio cancels. The absolute single-DTC jitter is reported.)
  P2  in-band PN, single minus aligned, at 100 kHz: "almost 4.8 dB" (4.8 +- 1 dB)
  P3  120-degree shift: worst spur and discrete jitter at or below the measured -60.3 dBc and 32.64 fs
      (+1 dB / +15 %): with matched DTCs the model should cancel more than the chip, whose residue is
      DTC mismatch
  Engine self-check (not against the chip): harmonic h of the fractional spur vs phase shift theta must
  follow |1 + e^(j h theta) + e^(j 2 h theta)| / 3 of its aligned level, within 1.5 dB wherever that
  factor is above -15 dB; the measured curves of Fig. 4.5.5 are drawn beside it.
  Verdict per check: PASS (both corners inside), FAIL (both outside), OPEN (they straddle).

    python3 validation/v9_castoro2023.py [--plot] [--quick]
"""
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

import bbcal
from common import FIG, HERE, diagram, plot_setup
from bbpll import discrete_jitter, lib_bb, line_dbc, markers, out_phase, pn, resolution
from pllsim import load_block_file, run

FREF, NINT, FRAC = 250e6, 37, 2 ** -12
F0 = (NINT + FRAC) * FREF
T0 = 1 / F0
FSR = 220e-12
G = T0 / FSR
MK_F = [1e4, 1e5, 1e6, 1e7]
MK = [-106.22, -110.20, -117.22, -134.00]
SKIP = 300_000
FS = FRAC * FREF
MEAS = dict(jr_single=85.97e-15, jr_al=69.16e-15, jd_single=80.98e-15, jd_al=88.38e-15, spur_al=-49.6,
            spur_120=-60.3, jd_120=32.64e-15, jr_120=69.85e-15, dinband=4.8)


def lib9():
    lib = lib_bb()
    for n in ("avg3", "tshift"):
        lib[n] = load_block_file(HERE / "blocks" / f"{n}.py")
    return lib


def build(p, a2, nbr, theta, cycles, seed=1):
    """nbr = 1 (single DTC) or 3; theta = phase shift between the QE sequences (degrees)."""
    blocks = [("ref", "reference", {"pn_dbc": -400}),
              ("dlf", "dlf", {"alpha": p["beta"] / 128, "beta": p["beta"], "bits": 40, "frac": 24}),
              ("dco", "dco", {"f0": F0, "kdco": 10e3, "jitter": p["jit"]}),
              ("div", "divider", {}),
              ("probe", "probe", {})]
    wires = [("dlf.code", "dco.code"), ("dco.clk", "div.clk"), ("div.div", "probe.t"), ("dsm0.N", "div.N")]
    for i in range(nbr):
        ph = (i * theta / 360.0) % 1.0
        blocks += [(f"dsm{i}", "dsm", {"n_int": NINT, "frac": FRAC, "order": 2, "bits": 16, "phase": ph}),
                   (f"lms{i}", "lms", {"mu1": 2 ** -20, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 0}),
                   (f"dtc{i}", "dtc", {"fsr": FSR, "bits": 20, "gain": G, "offset": G, "a2": a2, "a3": 0.0}),
                   (f"en{i}", "edge_noise", {"sigma": p["sig"] / math.sqrt(1), "h": p["h"], "gamma": p["gamma"]}),
                   (f"bb{i}", "bbpd", {"sigma": 0.0})]
        wires += [("ref.t", f"dtc{i}.t"), (f"dsm{i}.qacc", f"lms{i}.qacc"), (f"bb{i}.e", f"lms{i}.e"),
                  (f"lms{i}.d", f"dtc{i}.code"), (f"dtc{i}.t_d", f"en{i}.t"), (f"en{i}.t_n", f"bb{i}.ref")]
        if i == 0:
            wires.append(("div.div", "bb0.div"))
        else:
            blocks.append((f"ts{i}", "tshift", {"period": T0}))
            wires += [("div.div", f"ts{i}.t"), (f"dsm{i}.qacc", f"ts{i}.a"), ("dsm0.qacc", f"ts{i}.b"),
                      (f"ts{i}.t_o", f"bb{i}.div")]
    if nbr == 3:
        blocks.append(("avg", "avg3", {}))
        wires += [("bb0.e", "avg.a"), ("bb1.e", "avg.b"), ("bb2.e", "avg.c"), ("avg.e", "dlf.e")]
    else:
        wires.append(("bb0.e", "dlf.e"))
    # the output-phase readout uses the dsm that drives the divider
    d = diagram(blocks, wires, fref=FREF, cycles=cycles, pn_cycles=20_000, seed=seed)
    d["meta"] = {"f0": F0, "nbar": NINT + FRAC}
    return d


def job(args):
    p, a2, nbr, theta, cycles, full = args
    d = build(p, a2, nbr, theta, cycles)
    r = run(d, lib9())
    r.signals["dsm.qacc"] = r.signals["dsm0.qacc"]
    x = out_phase(r, d, SKIP)
    f, L, jt = pn(x, FREF, F0, 1e3, 100e6)
    res = resolution(len(x), FREF)
    jd, _ = discrete_jitter(f, L, res, F0)
    o = dict(nbr=nbr, theta=theta, jt=jt, jd=jd, jr=math.sqrt(max(jt ** 2 - jd ** 2, 0.0)),
             h=[line_dbc(f, L, k * FS, res) for k in (1, 2, 3)], mk=markers(f, L, MK_F))
    o["worst"] = max(v for v in o["h"] if v == v) if any(v == v for v in o["h"]) else float("nan")
    if full:
        o["f"], o["L"] = f, L
    return o


def cal_markers(p):
    return job((p, 0.0, 3, 0.0, SKIP + 1_000_000, False))["mk"]


def factor_db(h, th):
    z = abs(sum(np.exp(1j * h * math.radians(th) * k) for k in range(3))) / 3
    return 20 * math.log10(max(z, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    print("=== V9  Castoro et al., ISSCC 2023 (9.25 GHz multi-DTC bang-bang PLL)")
    betas = 2.0 ** np.arange(-2, 2.01, 0.5 if not a.quick else 1.0)
    sigb = [100e-15, 150e-15, 200e-15, 250e-15, 300e-15, 400e-15]
    cal, _ = bbcal.calibrate(cal_markers, MK, 0.0, sigb if not a.quick else sigb[::2], betas, procs=10)
    cyc = SKIP + (1_500_000 if a.quick else 3_000_000)
    thetas = [0, 20, 40, 60, 80, 90, 100, 120, 140, 160, 180]
    res = {}
    for c in ("A", "B"):
        p, mk = cal[c]
        print(f"  frozen {c}: per-DTC sigma_w {p['sig'] * 1e15:.0f} fs, h {p['h']:.3g}, gamma {p['gamma']:.3f}, "
              f"beta {p['beta']:.3f}, DCO jitter {p['jit'] * 1e15:.3f} fs; markers err "
              + " ".join(f"{t - m:+.2f}" for t, m in zip(MK, mk)))
        a2 = -0.03
        for _ in range(2):
            o = job((p, a2, 3, 0.0, SKIP + 1_500_000, False))
            a2 *= 10 ** ((MEAS["spur_al"] - o["h"][0]) / 20)
        print(f"  {c}: a2 = {a2:.4f} (bow {abs(a2) * (2 * G) ** 2 * FSR / 4 * 1e15:.0f} fs pp over the "
              f"{2 * G * FSR * 1e12:.0f} ps the code uses)")
        jobs = [(p, a2, 1, 0.0, cyc, True), (p, a2, 3, 0.0, cyc, True)]
        jobs += [(p, a2, 3, float(t), cyc, t == 120) for t in thetas[1:]]
        with Pool(6) as pool:
            outs = pool.map(job, jobs)
        res[c] = dict(p=p, a2=a2, single=outs[0], al=outs[1], sweep=[outs[1]] + outs[2:])
        for nm, o in (("single", outs[0]), ("aligned", outs[1])):
            print(f"    {nm:8s}: random {o['jr'] * 1e15:5.1f} fs, discrete {o['jd'] * 1e15:5.1f} fs, h1..h3 "
                  + " ".join(f"{v:6.1f}" for v in o["h"]) + " dBc, markers " + " ".join(f"{m:.2f}" for m in o["mk"]))
        for o in res[c]["sweep"]:
            print(f"    theta {o['theta']:5.0f}: h1..h3 " + " ".join(f"{v:6.1f}" for v in o["h"])
                  + f" dBc, discrete {o['jd'] * 1e15:5.1f} fs, random {o['jr'] * 1e15:5.1f} fs")
    rows, fail = [], False

    def ck(name, va, vb, okf, fmt):
        nonlocal fail
        oa, ob = okf(va), okf(vb)
        v = "PASS" if oa and ob else ("FAIL" if not oa and not ob else "OPEN")
        fail |= v == "FAIL"
        rows.append((name, v, f"A {fmt.format(va)}, B {fmt.format(vb)}"))
        print(f"{v}  {name:58s} A {fmt.format(va)}, B {fmt.format(vb)}")

    rat = {c: res[c]["single"]["jr"] / res[c]["al"]["jr"] for c in "AB"}
    ck("P1 random jitter single / aligned vs 1.243 (+-10 %)", rat["A"], rat["B"], lambda v: abs(v / 1.243 - 1) <= 0.10, "{:.3f}")
    print("  reported: single-DTC random jitter " + ", ".join(f"{c} {res[c]['single']['jr'] * 1e15:.1f} fs" for c in "AB")
          + " (measured 85.97 fs)")
    dib = {c: res[c]["single"]["mk"][1] - res[c]["al"]["mk"][1] for c in "AB"}
    ck("P2 in-band PN single - aligned at 100 kHz vs 4.8 dB (+-1)", dib["A"], dib["B"], lambda v: abs(v - 4.8) <= 1.0, "{:+.2f} dB")
    w120 = {c: next(o for o in res[c]["sweep"] if o["theta"] == 120) for c in "AB"}
    ck("P3 120 deg: worst spur <= -60.3 + 1 dBc", w120["A"]["worst"], w120["B"]["worst"], lambda v: v <= -59.3, "{:.1f} dBc")
    ck("P3 120 deg: discrete jitter <= 32.64 fs + 15 %", w120["A"]["jd"] * 1e15, w120["B"]["jd"] * 1e15,
       lambda v: v <= 32.64 * 1.15, "{:.1f} fs")
    worst_dev = 0.0
    for c in "AB":
        ref = res[c]["sweep"][0]["h"]
        for o in res[c]["sweep"]:
            for k in range(3):
                fdb = factor_db(k + 1, o["theta"])
                if fdb > -15 and o["h"][k] == o["h"][k]:
                    worst_dev = max(worst_dev, abs(o["h"][k] - ref[k] - fdb))
    good = worst_dev <= 1.5
    rows.append(("engine: harmonics vs theta follow |1+e^jh0+e^j2h0|/3 (1.5 dB)", "PASS" if good else "FAIL",
                 f"worst {worst_dev:.2f} dB"))
    fail |= not good
    print(f"{'PASS' if good else 'FAIL'}  engine: harmonics vs theta follow the 3-phasor sum (1.5 dB) worst {worst_dev:.2f} dB")
    print("  reported: aligned random jitter " + ", ".join(f"{c} {res[c]['al']['jr'] * 1e15:.1f} fs" for c in "AB")
          + " (measured 69.16 fs; follows from the calibration)")
    (HERE / "results").mkdir(exist_ok=True)
    clean = lambda o: {k: v for k, v in o.items() if k not in ("f", "L")}
    json.dump({"corners": {c: {"params": res[c]["p"], "a2": res[c]["a2"], "single": clean(res[c]["single"]),
                               "aligned": clean(res[c]["al"]), "sweep": [clean(o) for o in res[c]["sweep"]]}
                           for c in "AB"}, "checks": rows, "meas": MEAS},
              open(HERE / "results" / "v9_castoro2023.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for c, ls in (("A", "-"), ("B", "--")):
            for o, col, lab in ((res[c]["single"], "#9ecbff", "single DTC"), (res[c]["al"], "#1f6feb", "3 aligned"),
                                (w120[c], "#0a3069", "3 at 120 deg")):
                ax[0].semilogx(o["f"], o["L"], ls, color=col, lw=0.5, label=f"{c} {lab}: random {o['jr'] * 1e15:.1f} fs")
        ax[0].plot(MK_F, MK, "o", color="k", mfc="white", ms=4, label="markers, 3 aligned (calibration)")
        ax[0].set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", ylim=(-160, -60), xlim=(1e3, 1e8),
                  title="measured random: 85.97 / 69.16 / 69.85 fs")
        ax[0].legend(fontsize=6, loc="lower left")
        th = np.linspace(0, 180, 181)
        cols = ("#1f6feb", "#cf222e", "#0f1b2d")
        for k in range(3):
            refA = res["A"]["sweep"][0]["h"][k]
            ax[1].plot(th, [refA + factor_db(k + 1, t) for t in th], ":", color=cols[k], lw=0.8)
            ax[1].plot([o["theta"] for o in res["A"]["sweep"]], [o["h"][k] for o in res["A"]["sweep"]], "o-",
                       color=cols[k], ms=3, lw=1, label=f"PLLSim A, harmonic {k + 1}")
        ax[1].set(xlabel="phase shift (deg)", ylabel="spur (dBc)", ylim=(-90, -45),
                  title="dotted: 3-phasor sum; chip: Fig. 4.5.5 (mismatch-limited)")
        ax[1].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(FIG / "v9_castoro2023.png")
        print(f"plot: {FIG / 'v9_castoro2023.png'}")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, v, _ in rows if v == k) for k in ("PASS", "OPEN", "FAIL")}
    print(f"{n['PASS']} pass, {n['OPEN']} open, {n['FAIL']} fail")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
