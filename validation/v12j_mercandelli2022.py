"""V12j. The type-I sampling PLL of V12 rebuilt from its journal version: M. Mercandelli et al., "A 12.5-GHz
Fractional-N Type-I Sampling PLL Achieving 58-fs Integrated Jitter," IEEE JSSC 57(2), Feb. 2022.

The digest (ISSCC 2020, V12) gave no loop values, so V12 fitted the bandwidth to the noise markers. The
journal publishes the loop, so here nothing in the loop is fitted:
  C1 = 250 fF (sampling), C2 = 750 fF (loop filter; charge sharing ratio C1/(C1+C2) = 0.25), SPD gain
  K_pd = Ispd/C1 = 15.1 V/ns, linear for 0..51 ps, varactor gain K_F = 30 MHz/V (Section V-A), so
  f_BW = K_pd K_F / (2 pi N fref) = 5.8 MHz with N = 25, fref = 500 MHz. Sampler input-referred
  noise < 20 fs (Fig. 14): only its kT/C is modelled. Reference: an external 500 MHz SAW clock.
  Measured: PN markers, fractional mode (Fig. 17(b)): 10 kHz -105.35, 100 kHz -114.10, 1 MHz -120.54,
  10 MHz -124.42, 100 MHz -147.75 dBc/Hz; 58.2 fs (1 kHz-100 MHz); spur level vs fractional offset,
  31.5 kHz .. 15.7 MHz (Fig. 19(a), digitized: validation/data/mercandelli2022_spur_vs_offset.json).
Assumed (not published): the values of the RC section after C2 (Fig. 11(b) shows it, without values):
  bracketed by its pole at 25 MHz (corner A) and 100 MHz (corner B); nominal K_pd and K_F (the paper can
  trim Ispd; the measurement setting is not given); VCO white FM; reference-path noise h / f^gamma + white;
  DTC INL a parabola (the spur shape below does not depend on its size); type-I static offset zero.
Calibrated (markers only, near-integer channel, ideal DTC): reference-path noise to the 10 k / 100 kHz
  markers, VCO jitter to the 100 MHz marker. The loop is not touched.
Predictions, tolerances fixed before the first run:
  P1  spur vs offset, 19 channels, each relative to the mean of the four lowest offsets: within 2 dB
  P2  far / near spur, 15.6 MHz vs 31.5 kHz: -10.5 dB measured (+-3 dB)
  P3  PN markers at 1 MHz and 10 MHz: -120.54 / -124.42 dBc/Hz (+-2 dB each)
  P4  fractional-mode jitter 1 kHz-100 MHz: 58.2 fs (+-15 %)
  Verdict per check: PASS (both RC corners inside), FAIL (both outside), OPEN (they straddle).
Record. Run 2 (18 Nov 2026): ramp_spd's charge-share kT/C was kT/(C1+C2); it is lambda kT/C2 (two floating
  capacitors: total charge is conserved), 3x lower at 250/750 fF. No verdict moved: jitter A 55.9 -> 55.8 fs,
  markers within 0.02 dB, spur curves within 0.01 dB. Run 1 is kept as results/v12j_mercandelli2022_run1.*.

    python3 validation/v12j_mercandelli2022.py [--plot]
"""
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

from common import FIG, HERE, diagram, library, plot_setup
from bbpll import line_dbc, markers
from pllsim import run
from pllsim.analysis import phase_noise, welch_segment

FREF, NINT = 500e6, 25
KPD, KF, C1, C2, RANGE = 15.1e9, 30e6, 250e-15, 750e-15, 51e-12
FSR = 170e-12
GM, R = 1e-4, 1e4                     # gm * R = 1: the VCO sees the loop-filter voltage itself
VMAX = KPD * RANGE                    # 0.77 V: the linear span of the ramp
VCM = VMAX / 2
MK_F = [1e4, 1e5, 1e6, 1e7, 1e8]
MK = [-105.35, -114.10, -120.54, -124.42, -147.75]
SPUR = json.loads((HERE / "data" / "mercandelli2022_spur_vs_offset.json").read_text())
CORNERS = {"A": 25e6, "B": 100e6}
PNC, SETTLE = 300_000, 60_000


def f_bw():
    return KPD * KF / (2 * math.pi * NINT * FREF)


def build(p, frac, a2, fp, seed=1):
    frac = (round(frac * 2 ** 24) | 1) / 2 ** 24                 # 24-bit MASH, LSB set: no short cycles
    f0 = (NINT + frac) * FREF
    g = (1 / f0) / FSR
    c3 = 1 / (2 * math.pi * (R + 1e3) * fp)                       # c2 = 0: the current sees R + r3
    blocks = [("ref", "reference", {"pn_dbc": -400}),
              ("en", "edge_noise", {"sigma": p["sig"], "h": p["h"], "gamma": p["gamma"]}),
              ("dsm", "dsm", {"n_int": NINT, "frac": frac, "order": 2, "bits": 24}),
              ("lms", "lms", {"mu1": 2 ** -18, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 0}),
              ("dtc", "dtc", {"fsr": FSR, "bits": 16, "gain": g, "offset": g, "a2": a2, "a3": 0.0, "sat": 1}),
              ("spd", "ramp_spd", {"kslope": KPD, "vcm": VCM, "vmax": VMAX, "cs1": C1, "cs2": C2}),
              ("gm", "gm", {"gm": GM, "vref": VCM, "imax": 1e-3}),
              ("core", "lf_vco", {"tp": 0.0, "r": R, "c1": 1.0, "c2": 0.0, "r3": 1e3, "c3": c3, "f0": f0,
                                  "kvco": KF, "v0": 0.5, "jitter": p["jit"], "phi0": 0.5}),
              ("bbpd", "bbpd", {"sigma": 0.0})]
    wires = [("ref.t", "en.t"), ("en.t_n", "dtc.t"), ("dsm.qnext", "lms.qacc"), ("bbpd.e", "lms.e"),
             ("lms.d", "dtc.code"), ("dtc.t_d", "spd.ref"), ("core.t", "spd.div"), ("spd.v", "gm.v"),
             ("gm.i", "core.i"), ("dsm.N", "core.N"), ("dtc.t_d", "bbpd.ref"), ("core.t", "bbpd.div")]
    return diagram(blocks, wires, fref=FREF, cycles=PNC + SETTLE, pn_cycles=PNC, seed=seed)


def job(args):
    p, frac, a2, fp, full = args
    r = run(build(p, frac, a2, fp), library())
    f, L, jit, f0 = phase_noise(r.edges["core"], 1e3, 100e6)
    seg, _ = welch_segment(len(r.edges["core"]))
    res = f0 / seg
    o = dict(frac=frac, jit=jit, mk=markers(f, L, MK_F), line=line_dbc(f, L, frac * FREF, res) if a2 else float("nan"))
    if full:
        o["f"], o["L"] = f, L
    return o


def calibrate(fp):
    """Reference-path noise to the 10 k / 100 kHz markers, VCO jitter to 100 MHz (loop fixed)."""
    p = dict(sig=0.0, h=8e-30, gamma=0.73, jit=2.7e-15)
    for _ in range(4):
        o = job((p, 2 ** -14, 0.0, fp, False))
        e = [t - m for t, m in zip(MK, o["mk"])]
        dg = (e[0] - e[1]) / 10
        p = dict(p, gamma=min(max(p["gamma"] + dg, 0.0), 3.0), h=p["h"] * 10 ** (e[1] / 10) * 1e5 ** dg,
                 jit=p["jit"] * 10 ** (e[4] / 20))
    o = job((p, 2 ** -14, 0.0, fp, True))
    return p, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    print(f"=== V12j  Mercandelli et al., JSSC 2022 (journal values): f_BW = K_pd K_F / (2 pi N fref) = {f_bw() / 1e6:.2f} MHz")
    with Pool(2) as pool:
        cal = dict(zip(CORNERS, pool.map(calibrate, CORNERS.values())))
    for c, (p, o) in cal.items():
        e = [t - m for t, m in zip(MK, o["mk"])]
        print(f"  corner {c} (RC pole {CORNERS[c] / 1e6:.0f} MHz): h {p['h']:.3g} gamma {p['gamma']:.3f} VCO jitter "
              f"{p['jit'] * 1e15:.3f} fs; marker err " + " ".join(f"{x:+.2f}" for x in e) + f"; jitter {o['jit'] * 1e15:.1f} fs")
    offs = SPUR["offset_hz"]
    jobs = [(cal[c][0], f / FREF, -0.05, CORNERS[c], False) for c in CORNERS for f in offs]
    with Pool(7) as pool:
        outs = pool.map(job, jobs)
    lines = {c: [o["line"] for o in outs[i * len(offs):(i + 1) * len(offs)]] for i, c in enumerate(CORNERS)}
    meas = np.array(SPUR["spur_dbc"])
    mrel = meas - meas[:4].mean()
    rows, fail = [], False

    def ck(name, va, vb, okf, fmt):
        nonlocal fail
        oa, ob = okf(va), okf(vb)
        v = "PASS" if oa and ob else ("FAIL" if not oa and not ob else "OPEN")
        fail |= v == "FAIL"
        rows.append((name, v, f"A {fmt.format(va)}, B {fmt.format(vb)}"))
        print(f"{v}  {name:56s} A {fmt.format(va)}, B {fmt.format(vb)}")

    rel = {c: np.array(lines[c]) - np.mean(lines[c][:4]) for c in CORNERS}
    print("  offset (kHz)      " + " ".join(f"{f / 1e3:7.0f}" for f in offs))
    print("  measured (rel dB) " + " ".join(f"{x:7.2f}" for x in mrel))
    for c in CORNERS:
        print(f"  PLLSim {c} (rel)   " + " ".join(f"{x:7.2f}" for x in rel[c]))
    worst = {c: float(np.max(np.abs(rel[c] - mrel))) for c in CORNERS}
    ck("P1 spur vs offset, 19 channels, each within 2 dB (relative)", worst["A"], worst["B"], lambda v: v <= 2.0, "worst {:.2f} dB")
    ratio = {c: rel[c][-1] - rel[c][0] for c in CORNERS}
    ck("P2 far / near spur vs -10.5 dB (+-3 dB)", ratio["A"], ratio["B"], lambda v: abs(v - (mrel[-1] - mrel[0])) <= 3, "{:+.1f} dB")
    m1 = {c: cal[c][1]["mk"][2] for c in CORNERS}
    m10 = {c: cal[c][1]["mk"][3] for c in CORNERS}
    ck("P3 PN at 1 MHz vs -120.54 dBc/Hz (+-2 dB)", m1["A"], m1["B"], lambda v: abs(v - MK[2]) <= 2, "{:.2f}")
    ck("P3 PN at 10 MHz vs -124.42 dBc/Hz (+-2 dB)", m10["A"], m10["B"], lambda v: abs(v - MK[3]) <= 2, "{:.2f}")
    jj = {c: cal[c][1]["jit"] * 1e15 for c in CORNERS}
    ck("P4 jitter 1 kHz-100 MHz vs 58.2 fs (+-15 %)", jj["A"], jj["B"], lambda v: abs(v / 58.2 - 1) <= 0.15, "{:.1f} fs")
    json.dump({"f_bw": f_bw(), "corners_rc_pole": CORNERS,
               "cal": {c: {"params": cal[c][0], "markers": cal[c][1]["mk"], "jit": cal[c][1]["jit"]} for c in CORNERS},
               "spur_rel": {c: rel[c].tolist() for c in CORNERS}, "spur_abs": lines, "meas_rel": mrel.tolist(),
               "offsets": offs, "checks": rows}, open(HERE / "results" / "v12j_mercandelli2022.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for c, ls in (("A", "-"), ("B", "--")):
            o = cal[c][1]
            ax[0].semilogx(o["f"], o["L"], ls, color="#1f6feb", lw=0.5, label=f"PLLSim {c} (RC pole {CORNERS[c] / 1e6:.0f} MHz): {o['jit'] * 1e15:.1f} fs")
        ax[0].plot(MK_F, MK, "o", color="k", mfc="white", ms=4, label="measured markers (10k, 100k, 100M calibrate)")
        ax[0].set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", ylim=(-160, -80), xlim=(1e3, 1e8),
                  title=f"journal loop: f_BW = {f_bw() / 1e6:.1f} MHz (measured 58.2 fs)")
        ax[0].legend(fontsize=6, loc="lower left")
        ax[1].semilogx(offs, mrel, "s", color="k", ms=4, label="measured, Fig. 19(a)")
        ax[1].fill_between(offs, rel["A"], rel["B"], color="#1f6feb", alpha=0.25, lw=0)
        ax[1].semilogx(offs, rel["A"], "-", color="#1f6feb", lw=1.2, label="PLLSim, RC pole 25 MHz")
        ax[1].semilogx(offs, rel["B"], "--", color="#1f6feb", lw=1.2, label="PLLSim, RC pole 100 MHz")
        ax[1].set(xlabel="fractional offset (Hz)", ylabel="spur, relative to the near-integer level (dB)",
                  title="Fig. 19(a): spur vs offset", ylim=(-14, 3))
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "v12j_mercandelli2022.png")
        print(f"plot: {FIG / 'v12j_mercandelli2022.png'}")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, v, _ in rows if v == k) for k in ("PASS", "OPEN", "FAIL")}
    print(f"{n['PASS']} pass, {n['OPEN']} open, {n['FAIL']} fail")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
