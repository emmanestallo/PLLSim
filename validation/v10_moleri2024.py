"""V10. R. Moleri et al., "A 79.3fsrms Jitter Fractional-N Digital PLL Based on a DTC Chopping Technique,"
VLSI Symposium 2024.

A DTC-based fractional-N bang-bang PLL whose DTC is moved at random between the reference and divider
paths (with its code sign swapped), so the even part of its INL is multiplied by a random +-1: the
fractional spur turns into wideband noise that the loop mostly filters.

Built from the normal library on the signal path (dsm, lms, two dtc blocks with the a2 INL bow, bbpd,
dlf, dco, divider) plus fixtures: validation/blocks/chop (the switch, with an ideal offset correction:
the paper's overflow-offset calibration converged) and edge_noise (PD-input noise).

Published, used as inputs:
  fref 175 MHz, carrier 9.275 GHz (N = 53), near-integer channel 21.5 kHz from integer, MASH 1-1 with
  DTC range reduction to Tdco (the MMD + MUX count half DCO periods), VS-DTC with an INL "well
  approximated by an even function" (Fig. 1); chopping OFF: worst spur -52.0 dBc at 42.5 kHz, jitter
  with spurs (1 kHz-100 MHz) 93.0 fs; PN markers, chopping OFF (Fig. 5): 10 kHz -108.83, 100 kHz -111.25,
  1 MHz -115.75, 10 MHz -134.28 dBc/Hz; these are trace 1, which the integrated-noise table shows is
  chopping ON (79.262 fs; trace 2, 93.045 fs, is OFF); text: chopping lowers 1 kHz by 3.8 dB and raises
  1 MHz by 1.6 dB.
Model notes: the half-period divider is the same as counting a virtual DCO at 2 f0 = 18.55 GHz with
  N = 106 + 2^-12 (ideal 50 % duty, which the paper's LMS corrects): the DTC sees 2 virtual periods =
  Tdco of error and the spur sits at 2^-12 fref = 42.7 kHz, as measured. Jitter in seconds is the same;
  L(f) at 9.275 GHz is the virtual-DCO L - 6.02 dB. INL: a pure parabola (core dtc a2), centred on the
  code range, the even shape of Fig. 1; its size is the one fitted quantity on the spur side.
Assumed: DCO white FM; PD-input noise (white + h / f^gamma) stays on the reference path (it does not move
  with the DTC); alpha/beta = 1/128; LMS mu = 2^-20.
Calibration, then frozen (the V8 run-2 rule): random part, chopping ON with an INL bow a2 = -0.027 (a
  first guess), to the four ON markers, 10 MHz and in-band within 0.5 dB, bandwidth by 1 MHz; the BBPD
  input sigma bracketed by corner A (sigma_w = 0; no published floor) and corner B (the largest sigma_w
  whose 1 MHz fit is within 0.5 dB of the best one); then a2 per corner so that the chopping-OFF line at
  42.7 kHz is -52.0 dBc on the 9.275 GHz carrier.
Predictions (nothing re-tuned). Tolerances fixed before run 2:
  P1  chopping OFF jitter with spurs, 1 kHz-100 MHz: 93.0 fs (+-10 %)
  P2  chopping ON, the 42.7 kHz line: at or below the measured -63.6 dBc + 1 dB (the model's INL is purely
      even, so chopping should remove it; the chip keeps an odd residue)
  P3  PN at 1 MHz, ON minus OFF: +1.6 dB measured (+-1 dB)
  Reported, not checked: the chopping-ON jitter (79.3 fs), which the ON-trace calibration sets.
Record. Run 1 (kept: results/v10_moleri2024_run1.*) read the line on the virtual 18.55 GHz carrier
  (6.02 dB high, so its INL was half size) and took the ON trace for OFF. Found by the independent review.
  Verdict per check: PASS (both corners inside), FAIL (both outside), OPEN (they straddle).


    python3 validation/v10_moleri2024.py [--plot] [--quick]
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

FREF, NINT, FRAC = 175e6, 106, 2 ** -12
F0 = (NINT + FRAC) * FREF                    # virtual DCO, 2 x 9.275 GHz
TV = 1 / F0
DB2 = 20 * math.log10(2)
MK_F = [1e4, 1e5, 1e6, 1e7]
MK = [m + DB2 for m in (-108.83, -111.25, -115.75, -134.28)]
FSR = 110e-12
G = TV / FSR
SKIP = 300_000
MEAS = dict(spur_off=-52.0, spur_on=-63.6, j_off=93.0e-15, j_on=79.3e-15, d1m=1.6)


def lib10():
    lib = lib_bb()
    lib["chop"] = load_block_file(HERE / "blocks" / "chop.py")
    return lib


def build(p, a2, chop, cycles, seed=1):
    toff2 = 2 * (0.5 + a2 * 0.25) * FSR
    dtc = {"fsr": FSR, "bits": 20, "offset": 0.5, "a2": a2, "a3": 0.0}
    blocks = [("ref", "reference", {"pn_dbc": -400}),
              ("en", "edge_noise", {"sigma": p["sig"], "h": p["h"], "gamma": p["gamma"]}),
              ("dsm", "dsm", {"n_int": NINT, "frac": FRAC, "order": 2, "bits": 16}),
              ("lms", "lms", {"mu1": 2 ** -20, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 0}),
              ("dtc_r", "dtc", dict(dtc, gain=G)),
              ("dtc_d", "dtc", dict(dtc, gain=-G)),
              ("chop", "chop", {"on": int(chop), "toff2": toff2}),
              ("bbpd", "bbpd", {"sigma": 0.0}),
              ("dlf", "dlf", {"alpha": p["beta"] / 128, "beta": p["beta"], "bits": 40, "frac": 24}),
              ("dco", "dco", {"f0": F0, "kdco": 10e3, "jitter": p["jit"]}),
              ("div", "divider", {}),
              ("probe", "probe", {})]
    wires = [("ref.t", "en.t"), ("en.t_n", "dtc_r.t"), ("dsm.qacc", "lms.qacc"), ("bbpd.e", "lms.e"),
             ("lms.d", "dtc_r.code"), ("lms.d", "dtc_d.code"), ("div.div", "dtc_d.t"),
             ("en.t_n", "chop.ref"), ("dtc_r.t_d", "chop.ref_d"), ("div.div", "chop.div"), ("dtc_d.t_d", "chop.div_d"),
             ("chop.r", "bbpd.ref"), ("chop.d", "bbpd.div"), ("bbpd.e", "dlf.e"), ("dlf.code", "dco.code"),
             ("dco.clk", "div.clk"), ("dsm.N", "div.N"), ("div.div", "probe.t")]
    d = diagram(blocks, wires, fref=FREF, cycles=cycles, pn_cycles=20_000, seed=seed)
    d["meta"] = {"f0": F0, "nbar": NINT + FRAC}
    return d


def job(args):
    p, a2, chop, cycles, full = args
    d = build(p, a2, chop, cycles)
    r = run(d, lib10())
    x = out_phase(r, d, SKIP)
    f, L, jt = pn(x, FREF, F0, 1e3, 100e6)
    res = resolution(len(x), FREF)
    jd, _ = discrete_jitter(f, L, res, F0)
    o = dict(jt=jt, jd=jd, spur=line_dbc(f, L, FRAC * FREF, res) - DB2, mk=markers(f, L, MK_F),
             g1=float(r.signals["lms.g1"][-1]))
    if full:
        o["f"], o["L"] = f, L
    return o


A2_GUESS = -0.027                       # INL bow used while calibrating the ON trace (refitted after)


def cal_markers(p):
    return job((p, A2_GUESS, True, SKIP + 1_500_000, False))["mk"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    print("=== V10  Moleri et al., VLSI 2024 (9.275 GHz DTC bang-bang PLL with DTC chopping)")
    betas = 2.0 ** np.arange(-2, 2.01, 0.5 if not a.quick else 1.0)
    sigb = [100e-15, 200e-15, 300e-15, 400e-15, 500e-15, 600e-15]
    cal, _ = bbcal.calibrate(cal_markers, MK, 0.0, sigb if not a.quick else sigb[::2], betas)
    cyc = SKIP + (1_500_000 if a.quick else 4_000_000)
    res = {}
    for c in ("A", "B"):
        p, mk = cal[c]
        print(f"  frozen {c}: sigma_w {p['sig'] * 1e15:.0f} fs, h {p['h']:.3g}, gamma {p['gamma']:.3f}, beta {p['beta']:.3f}, "
              f"DCO jitter (virtual 18.55 GHz) {p['jit'] * 1e15:.3f} fs; markers err "
              + " ".join(f"{t - m:+.2f}" for t, m in zip(MK, mk)))
        a2 = A2_GUESS                              # INL bow: two passes on the chopping-OFF line (spur ~ a2^2)
        for _ in range(2):
            o = job((p, a2, False, SKIP + 1_500_000, False))
            a2 *= 10 ** ((MEAS["spur_off"] - o["spur"]) / 20)
        print(f"  {c}: a2 = {a2:.4f} (INL bow {abs(a2) * FSR / 4 * 1e15:.0f} fs over the full range, about "
              f"{abs(a2) * (2 * G) ** 2 * FSR / 4 * 1e15:.0f} fs pp over the {2 * G * FSR * 1e12:.0f} ps the code uses)")
        with Pool(2) as pool:
            off, on = pool.map(job, [(p, a2, False, cyc, True), (p, a2, True, cyc, True)])
        res[c] = dict(p=p, a2=a2, off=off, on=on)
        for nm, o in (("OFF", off), ("ON", on)):
            print(f"    chopping {nm:3s}: line 42.7 kHz {o['spur']:6.1f} dBc, jitter {o['jt'] * 1e15:6.1f} fs "
                  f"(discrete {o['jd'] * 1e15:.1f}), markers (9.275 GHz) " + " ".join(f"{m - DB2:.2f}" for m in o["mk"])
                  + f", g1 {o['g1']:.4f}")
    rows, fail = [], False

    def ck(name, va, vb, okf, fmt):
        nonlocal fail
        oa, ob = okf(va), okf(vb)
        v = "PASS" if oa and ob else ("FAIL" if not oa and not ob else "OPEN")
        fail |= v == "FAIL"
        rows.append((name, v, f"A {fmt.format(va)}, B {fmt.format(vb)}"))
        print(f"{v}  {name:56s} A {fmt.format(va)}, B {fmt.format(vb)}")

    J = {c: res[c]["off"]["jt"] * 1e15 for c in "AB"}
    ck("P1 chopping OFF jitter vs 93.0 fs (+-10 %)", J["A"], J["B"], lambda v: abs(v / 93.0 - 1) <= 0.10, "{:.1f} fs")
    S = {c: res[c]["on"]["spur"] for c in "AB"}
    ck("P2 chopping ON 42.7 kHz line <= -63.6 + 1 dBc", S["A"], S["B"], lambda v: not (v > -62.6), "{:.1f} dBc")
    D = {c: res[c]["on"]["mk"][2] - res[c]["off"]["mk"][2] for c in "AB"}
    ck("P3 PN rise at 1 MHz vs +1.6 dB (+-1 dB)", D["A"], D["B"], lambda v: abs(v - 1.6) <= 1.0, "{:+.2f} dB")
    print("  reported: chopping ON jitter " + ", ".join(f"{c} {res[c]['on']['jt'] * 1e15:.1f} fs" for c in "AB")
          + " (measured 79.3 fs; set by the ON-trace calibration)")
    (HERE / "results").mkdir(exist_ok=True)
    clean = lambda o: {k: v for k, v in o.items() if k not in ("f", "L")}
    json.dump({"corners": {c: {"params": res[c]["p"], "a2": res[c]["a2"], "off": clean(res[c]["off"]),
                               "on": clean(res[c]["on"])} for c in "AB"}, "checks": rows, "meas": MEAS},
              open(HERE / "results" / "v10_moleri2024.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for c, ls in (("A", "-"), ("B", "--")):
            for k, col in (("off", "#cf222e"), ("on", "#1f6feb")):
                o = res[c][k]
                ax.semilogx(o["f"], o["L"] - DB2, ls, color=col, lw=0.5,
                            label=f"{c} chopping {k.upper()}: {o['jt'] * 1e15:.1f} fs")
        ax.plot(MK_F, [m - DB2 for m in MK], "o", color="k", mfc="white", ms=4, label="measured markers, ON (calibration)")
        ax.set(xlabel="offset (Hz)", ylabel="L(f) at 9.275 GHz (dBc/Hz)", ylim=(-160, -70), xlim=(1e3, 1e8),
               title="Moleri VLSI 2024: measured 93.0 fs OFF, 79.3 fs ON")
        ax.legend(fontsize=6, loc="lower left")
        fig.tight_layout()
        fig.savefig(FIG / "v10_moleri2024.png")
        print(f"plot: {FIG / 'v10_moleri2024.png'}")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, v, _ in rows if v == k) for k in ("PASS", "OPEN", "FAIL")}
    print(f"{n['PASS']} pass, {n['OPEN']} open, {n['FAIL']} fail")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
