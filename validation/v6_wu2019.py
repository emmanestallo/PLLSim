"""V6. System reproduction of W. Wu et al., "A 28-nm 75-fsrms analog fractional-N sampling PLL with a
highly linear DTC incorporating background DTC gain calibration and reference clock duty cycle
correction," IEEE J. Solid-State Circuits, vol. 54, no. 5, pp. 1254-1265, May 2019.

The architecture, built from PLLSim blocks:
  reference (52 MHz XO, doubled to 104 MHz) -> dtc (Tres 642 fs, 10 b, code = MASH 1-1 error)
  -> ramp_spd (validation/blocks: K_slope = 5 GV/s, two-stage sampler, 200 fF + 200 fF, lambda = 0.5)
  -> gm -> lf_vco (proportional + integral path) at 6.33 GHz, N from the MASH.
The paper's loop is P + I: Vsmp tunes the VCO directly (K_VCO_P) and through GM into CI (K_VCO_I).
That is exactly a current into a series R-C1 (c2 = 0) with the current held for the period:
kvco*gm*R = K_VCO_P and kvco*gm/C1 = K_VCO_I*GM/CI. The bandwidth is set by K_SPD*K_VCO_P/N =
K_slope*K_VCO_P/(2 pi f0), independent of fref, as the paper notes.

Published numbers used (section, figure):
  K_slope 5 GV/s (II), BW ~600 kHz (II, V-B), Cs1 = Cs2 = 200 fF (V-B), DTC 642 fs measured, 10 b (V-A, VI),
  VCO -125 dBc/Hz at 1 MHz (V-B), channel 6.33 GHz (VI), MASH 1-1 (VI).
Not published, assumed:
  - loop zero at BW/4 (150 kHz); varied BW/8 .. BW/2 for sensitivity;
  - all reference-path noise (XO, doubler, DTC thermal, buffers) is white per-edge time jitter, set
    so that the doubler-mode PN at 400 kHz equals the measured -115 dBc/Hz (one calibration point);
    the measured 3 dB in-band gain from the doubler says this per-edge noise dominates in band;
  - VCO white FM only (no flicker), DTC INL off, ideal doubler (the paper's DCC removes its error).
Predictions compared with the measurement (Fig. 13, section VI), not fitted:
  - rms jitter, 10 kHz-10 MHz: 74.2 fs with the doubler (fref = 104 MHz), 96.2 fs without (52 MHz);
  - in-band PN without the doubler: 3 dB above -115 dBc/Hz;
  - the paper's own budget: SPD, GM and divider under ~10 % of the IPN; DTC QN ~10 dB below thermal.
Tolerance fixed in advance: jitter within 15 % (the model has no flicker noise and the zero is assumed).

Outcome (first run, kept as it came out): the relative predictions pass, one of them marginally
(doubler in band: 2.24 dB vs the paper's rounded 3 dB, 3.34 dB from its 400 kHz markers; IPN 2.50 dB vs
2.26 dB); the sampler stays inside the paper's budget (6.3 %); the absolute jitter is 20-22 % low
(57.7 vs 74.2 fs, 76.9 vs 96.2 fs): the 15 % tolerance is MISSED, reported as such.
Diagnosis from the Fig. 13 analyzer markers (their log-interpolated integral gives 74.4 fs, so the
comparison is sound), as missing power (measured^2 - PLLSim^2), doubler mode:
  10-200 kHz:   40.3 vs 23.4 fs -> 1077 fs^2   the reference path rises close in (non-white; the
                                               authors' own Fig. 2(b) budget shows it); every PLLSim
                                               noise block is white
  200 k-2 MHz:  58.4 vs 48.3 fs -> 1078 fs^2   loop shape and VCO near the bandwidth: the zero and RC
                                               pole are not published (Fig. 2(b): VCO is 51 % of IPN,
                                               peaking near 500 kHz)
  2-10 MHz:     22.4 vs 21.1 fs ->   57 fs^2   agrees (VCO region)
About half close in and half near the bandwidth with the doubler; about 3/4 close in without it.

    python3 validation/v6_wu2019.py [--plot]
"""
import argparse
import math

import numpy as np

from common import Checks, diagram, library, plot_setup, FIG
from pllsim import run, only_noise
from pllsim.analysis import phase_noise

F0 = 6.33e9
KSLOPE = 5e9
FC = 600e3
TRES, BITS = 642e-15, 10
VCO_1M = -125.0
JIT = math.sqrt(10 ** (VCO_1M / 10) * 1e12 / F0 ** 3)        # white FM: L = f0^3 s^2 / f^2
MEAS = {104e6: dict(jit=74.2e-15, pn400=-115.0), 52e6: dict(jit=96.2e-15, pn400=-112.0)}
# analyzer markers of Fig. 13 (offset Hz, dBc/Hz), read from the figure's marker tables
MARKERS = {104e6: [(1e4, -106.6729), (1e5, -112.5639), (2e5, -114.0092), (4e5, -115.0574), (1e6, -118.0062),
                   (1e7, -141.6799), (2e7, -144.8948)],
           52e6: [(1e4, -103.7674), (1e5, -109.8902), (2e5, -111.4774), (4e5, -111.7173), (1e6, -117.9866),
                  (1e7, -141.7824), (2e7, -145.0527)]}
BANDS = ((1e4, 2e5), (2e5, 2e6), (2e6, 1e7))
DUR = 1.6e-3                                                    # seconds of PN record (3 kHz bins)


def build(fref, pn_dbc, fz_ratio=0.25, kvco=100e6, gm=1e-5, seed=1):
    nbar = F0 / fref
    nint = int(nbar)
    frac = nbar - nint
    kvco_p = 2 * math.pi * F0 * FC / KSLOPE                     # Hz/V, proportional path
    r = kvco_p / (kvco * gm)
    c1 = 1 / (2 * math.pi * FC * fz_ratio * r)
    fsr = TRES * 2 ** BITS
    g = (1 / F0) / fsr
    pn = int(DUR * fref)
    core = dict(tp=0.0, r=r, c1=c1, c2=0.0, r3=0.0, c3=0.0, f0=F0, kvco=kvco, v0=0.5, jitter=JIT, phi0=0.5)
    return diagram([("ref", "reference", {"pn_dbc": pn_dbc}),
                    ("dsm", "dsm", {"n_int": nint, "frac": frac, "order": 2, "bits": 16}),
                    ("dtc", "dtc", {"fsr": fsr, "bits": BITS, "gain": g, "offset": g, "a2": 0.0, "a3": 0.0}),
                    ("spd", "ramp_spd", {"kslope": KSLOPE, "vcm": 0.5, "vmax": 1.0, "cs1": 200e-15, "cs2": 200e-15}),
                    ("gm", "gm", {"gm": gm, "vref": 0.5, "imax": 1e-3}),
                    ("core", "lf_vco", core)],
                   [("ref.t", "dtc.t"), ("dsm.qnext", "dtc.code"), ("dtc.t_d", "spd.ref"), ("core.t", "spd.div"),
                    ("spd.v", "gm.v"), ("gm.i", "core.i"), ("dsm.N", "core.N")],
                   fref=fref, cycles=pn + int(150e-6 * fref), pn_cycles=pn, seed=seed)


def measure(d, lib):
    r = run(d, lib)
    f, L, jit, _ = phase_noise(r.edges["core"], 1e4, 1e7)
    m = (f >= 350e3) & (f <= 450e3)
    return f, L, jit, 10 * math.log10(np.mean(10 ** (L[m] / 10)))


def calibrate(lib, fz_ratio):
    """pn_dbc at 104 MHz that puts the doubler-mode PN at 400 kHz on -115 dBc/Hz (two runs, linear in power)."""
    pn0 = -150.0
    d = build(104e6, pn0, fz_ratio)
    _, _, _, l_ref = measure(only_noise(d, lib, keep=("ref", "pn_dbc")), lib)
    others = 0.0
    for keep in (("core", "jitter"), ("spd", "ktc")):
        others += 10 ** (measure(only_noise(d, lib, keep=keep), lib)[3] / 10)
    others += 10 ** (measure(only_noise(d, lib), lib)[3] / 10)          # deterministic: DTC quantization
    need = 10 ** (-115 / 10) - others
    return pn0 + 10 * math.log10(need / 10 ** (l_ref / 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    lib = library()
    ck = Checks("V6  system reproduction of Wu et al., JSSC 2019 (28 nm, 75 fs analog fractional-N sampling PLL)")
    pn104 = calibrate(lib, 0.25)
    print(f"calibrated reference-path floor: {pn104:.2f} dBc/Hz at 104 MHz "
          f"(per-edge jitter {math.sqrt(10 ** (pn104 / 10) * 104e6) / (2 * math.pi * 104e6) * 1e15:.0f} fs); "
          f"VCO period jitter {JIT * 1e15:.2f} fs")
    res = {}
    for fref in (104e6, 52e6):
        pn = pn104 + 10 * math.log10(fref / 104e6)                     # same per-edge jitter
        d = build(fref, pn)
        f, L, jit, p400 = measure(d, lib)
        res[fref] = (f, L, jit, p400, d)
        mj = MEAS[fref]["jit"]
        tag = "doubler, 104 MHz" if fref == 104e6 else "no doubler, 52 MHz"
        print(f"{tag:20s}: PN(400 kHz) {p400:7.2f} dBc/Hz (meas. {MEAS[fref]['pn400']}), "
              f"jitter {jit * 1e15:6.1f} fs (meas. {mj * 1e15:.1f} fs)")
        good = abs(jit / mj - 1) < 0.15
        print(f"{'PASS' if good else 'MISS'}  {tag + ': rms jitter 10 kHz-10 MHz within 15 % of measured':60s} "
              f"{jit * 1e15:.1f} fs vs {mj * 1e15:.1f} fs ({(jit / mj - 1) * 100:+.1f} %)"
              + ("" if good else "  [tolerance missed: white-only noise and an assumed loop zero; see the band split]"))
    for fref in (104e6, 52e6):
        f, L = res[fref][0], res[fref][1]
        fm, Lm = map(np.array, zip(*MARKERS[fref]))
        fg = np.geomspace(1e4, 1e7, 4000)
        Lg = np.interp(np.log10(fg), np.log10(fm), Lm)
        sim_at = [10 * math.log10(np.mean(10 ** (L[(f > x * 0.85) & (f < x * 1.15)] / 10))) for x in fm if x <= 1e7]
        print(f"  markers {fref / 1e6:.0f} MHz (offset: measured / PLLSim dBc/Hz): " +
              ", ".join(f"{x / 1e3:g}k {y:.1f}/{z:.1f}" for x, y, z in zip(fm, Lm, sim_at)))
        bands = []
        for lo, hi in BANDS:
            jm = math.sqrt(2 * np.trapezoid(10 ** (Lg[(fg >= lo) & (fg <= hi)] / 10), fg[(fg >= lo) & (fg <= hi)])) / (2 * math.pi * F0)
            m = (f >= lo) & (f <= hi)
            js = math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * F0)
            bands.append(f"{lo / 1e3:g}k-{hi / 1e3:g}k {jm * 1e15:.1f}/{js * 1e15:.1f} fs")
        print(f"  jitter by band, measured markers / PLLSim: " + "; ".join(bands))
    d_in = res[52e6][3] - res[104e6][3]
    d_mk = MARKERS[104e6][3][1] - MARKERS[52e6][3][1]
    ck("doubler lowers in-band PN by the measured 3 dB (400 kHz)", abs(d_in - 3.0) < 1.0,
       f"{d_in:.2f} dB (paper text: 3 dB; its 400 kHz markers: {-d_mk:.2f} dB, so this is marginal)")
    g_sim = 20 * math.log10(res[52e6][2] / res[104e6][2])
    g_meas = 20 * math.log10(96.2 / 74.2)
    ck("doubler IPN improvement vs measured 2.26 dB", abs(g_sim - g_meas) < 1.0, f"{g_sim:.2f} dB")

    # the paper's budget claim: SPD + GM + MMDIV < ~10 % of the IPN (10 kHz - 200 MHz); here: the sampler
    d = res[104e6][4]
    tot = run(d, lib)
    _, _, jt, _ = phase_noise(tot.edges["core"], 1e4, 2e8)
    rs = run(only_noise(d, lib, keep=("spd", "ktc")), lib)
    _, _, js, _ = phase_noise(rs.edges["core"], 1e4, 2e8)
    share = (js / jt) ** 2
    ck("sampler kT/C share of IPN (10 kHz-200 MHz) under the paper's 10 % budget", share < 0.10, f"{share * 100:.1f} %")

    for fzr in (0.125, 0.5):
        pz = calibrate(lib, fzr)
        _, _, j1, _ = measure(build(104e6, pz, fzr), lib)
        _, _, j2, _ = measure(build(52e6, pz - 3.0103, fzr), lib)
        print(f"sensitivity, zero at BW*{fzr:g}: doubler {j1 * 1e15:.1f} fs, no doubler {j2 * 1e15:.1f} fs, "
              f"improvement {20 * math.log10(j2 / j1):.2f} dB")

    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for fref, c in ((52e6, "#9ecbff"), (104e6, "#1f6feb")):
            f, L, jit, p400, _ = res[fref]
            lab = ("doubler, 104 MHz" if fref == 104e6 else "no doubler, 52 MHz")
            ax.semilogx(f, L, color=c, lw=0.6, label=f"PLLSim, {lab}: {jit * 1e15:.1f} fs "
                                                      f"(meas. {MEAS[fref]['jit'] * 1e15:.1f} fs)")
        for fref, c in ((52e6, "#e8a0a0"), (104e6, "#cf222e")):
            fm, Lm = zip(*MARKERS[fref])
            ax.plot(fm, Lm, "--", color=c, lw=0.8, marker="o", ms=4, mfc="white")
        ax.plot([], [], "--", color="#cf222e", marker="o", ms=4, mfc="white", label="measured, Fig. 13 markers (dark: doubler)")
        ax.plot(1e6, VCO_1M, "s", color="k", ms=4, label="VCO, free-running, -125 dBc/Hz at 1 MHz")
        ax.set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", ylim=(-150, -100),
               title="Wu et al. JSSC 2019 architecture rebuilt in PLLSim (6.33 GHz)")
        ax.legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(FIG / "v6_wu2019.png")
        print(f"plot: {FIG / 'v6_wu2019.png'}")
    return ck.done()


if __name__ == "__main__":
    raise SystemExit(main())
