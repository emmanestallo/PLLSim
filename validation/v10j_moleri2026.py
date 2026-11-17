"""V10j. The DTC-chopping PLL of V10 rebuilt from its journal version: R. Moleri et al., "A Low Jitter and Low
Spur Fractional-N Digital PLL Based on a DTC Chopping Technique," IEEE JSSC, early access 2026 (doi 10.1109/JSSC.2026.3663074).

What the journal adds to the VLSI digest (V10):
  - the authors' own linear simulations with every input stated (Section III);
  - the measured static DTC INL, 359.5 fs pp, concave, over the ~108 ps the code sweeps (Fig. 22);
  - the statement that the measured -52.0 dBc spur is set mainly by DYNAMIC INL (supply/ground ripple
    through 1 nH bondwires, memory effects, 457 fs pp simulated), and that with the static INL alone
    their simulation gives -60.5 dBc (342 kHz channel, Fig. 15(e)). The digest run fitted a static
    parabola to -52.0 dBc and needed ~700 fs pp: the journal explains that factor of two.
  - DTC flicker: -135 dBc/Hz at 1 kHz (footnote 14, "consistent with" their DTC simulations). The carrier is
    not stated; referred to the 175 MHz DTC edge it gives the published 18.1 fs (check A7), referred to
    9.275 GHz it would give 0.4 fs, so the edge is taken.

Part 1 reproduces the authors' linear simulations (Section III):
  fref 175 MHz, f0 = 9.275 GHz + 20 kHz, MASH 1-1 code Q in [-1, 1] (PLLSim dsm block, qacc), INL
  tau(m) = a0 + a1 m + a2 m^2 + a3 m^3, a0 = 275, a1 = -90, a2 = -785, a3 = 141 fs (T_fix = 180 ps).
  The even part is a0 + a2 m^2, the odd part a1 m + a3 m^3 (a1/3 + a3/5 ~ 0: the odd part is already
  orthogonal to a line, i.e. a best-fit-line INL, so it is kept whole). Chopping multiplies the even
  part by a random +-1 after its mean is removed (the ideal offset calibration); the odd part is
  unchanged. Delta-t goes through a low-pass PLL transfer with a 1 MHz bandwidth: assumed second order,
  type II, zeta 0.707, -3 dB at 1 MHz (not published). Spectra from pllsim.analysis; jitter 1 kHz to
  fref/2; lines by the bbpll discrete-jitter rule. Published (tolerances fixed before the first run):
  A1 even INL, worst spur -52.9 dBc (+-1 dB)          A2 even INL jitter 57.2 fs (+-15 %)
  A3 even INL chopped, jitter 20.7 fs (+-15 %)
  A4 full INL, worst spur -52.8 dBc (+-1 dB)          A5 full INL chopped, worst spur -68.0 dBc (+-1.5 dB)
  A6 full INL jitter 57.9 fs, chopped 22.8 fs (+-15 % each; one check)
  A7 DTC flicker only, jitter 18.1 fs (+-15 %)        A8 DTC flicker chopped, 3.6 fs (+-25 %: the white
     level after chopping is the flicker's total power, which depends on the record length; 2M samples)
  A9 implemented DTC, measured static INL (a concave parabola, 359.5 fs pp over the swept range: the
     shape is assumed), 342 kHz channel with range reduction (virtual 2 f0, spur at 684 kHz),
     chopping OFF: -60.5 dBc (+-2 dB), Fig. 15(e), which used the simulated static INL
Part 2 reruns the chip closed loop (V10's diagram: two core dtc blocks, chop fixture, bbpd, dlf, dco,
  divider) with the journal inputs in place of fitted ones: the measured static INL (a2 = -0.0136, no
  longer fitted) and the DTC flicker riding on the DTC (chop fixture, h = 5.2e-29 s^2), so chopping now
  removes it. Calibration as V10 run 2 (chopping ON trace, markers only, corners A/B of the BBPD input
  noise); bandwidth set by the calibration (the paper: the minimum-jitter bandwidth, about 1 MHz).
  P1 342 kHz channel, chopping OFF, measured static INL: -60.5 dBc (+-2 dB), the authors' static-INL value
  P2 21.3 kHz channel, chopping OFF jitter with spurs: 93.0 fs (+-10 %). The model has no dynamic INL, so
     its spur sits below the measured one; a miss here is expected to be low
  P3 PN at 1 MHz, ON - OFF: +1.6 dB (+-1 dB)
  P4 PN at 1 kHz, ON - OFF: -3.8 dB (+-1.5 dB), now that the DTC flicker is chopped. The 1 kHz marker
     uses three 0.2 kHz bins; its statistical spread is about +-1 dB
  Reported, not scored: the 21.3 kHz chopping-OFF spur from the static INL against the measured -52.0 dBc
  (the gap is what the paper assigns to dynamic INL), and the chopping-ON line (zero by construction for a
  purely even INL; the chip's -63.6 dBc comes from the dynamic and odd residue).

Record. Part 2 run 1: the BBPD-noise bracket collapsed (only sigma_w = 0 fits the 1 MHz marker within the
  corner-B margin, -0.73 dB), so A = B. P4 came out -7.9 dB. The paper gives two DTC flicker levels 5 dB
  apart: -135 dBc/Hz at 1 kHz in Section III (footnote 14: "consistent with" simulations of the
  implemented DTC) and, in Section V-A, a white floor about -163 dBc/Hz with a 200 kHz flicker corner,
  i.e. -140 dBc/Hz at 1 kHz. Run 1 used the first; I missed the second before run 1. Part 3 reruns the two
  21.3 kHz states with -140 and the run-1 calibration frozen (only h changes); it is a published input
  chosen after seeing a result, and is reported as such, beside run 1.

    python3 validation/v10j_moleri2026.py [--plot] [--part 1|2|3]
"""
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

import bbcal
from common import FIG, HERE, diagram, library, plot_setup
from bbpll import discrete_jitter, line_dbc, markers, out_phase, pn, resolution
from pllsim import run
from pllsim.analysis import signal_spectrum
import v10_moleri2024 as v10

FREF = 175e6
COEF = dict(a0=275e-15, a1=-90e-15, a2=-785e-15, a3=141e-15)
H_DTC = 2 * 10 ** (-135 / 10) / (2 * math.pi * FREF) ** 2 * 1e3        # S_t(1 kHz) x 1 kHz, s^2
PP_MEAS = 359.5e-15
A2_MEAS = -PP_MEAS / (v10.G ** 2 * v10.FSR)                               # parabola pp over +-G of the range
F342 = (round(2 * 342e3 / FREF * 2 ** 24) | 1) / 2 ** 24                 # virtual-2f0 fraction, 342 kHz channel
MK1 = [1e3] + v10.MK_F


# ------------------------------------------------------------------ part 1: the authors' linear simulations
def mash_q(n, nint, frac, bits=24):
    d = diagram([("dsm", "dsm", {"n_int": nint, "frac": frac, "order": 2, "bits": bits})], [],
                fref=FREF, cycles=n, pn_cycles=10, seed=1)
    return np.asarray(run(d, library()).signals["dsm.qacc"], float)


def h2(f, fbw=1e6, zeta=0.707):
    """|H|^2 of a second-order type-II loop whose -3 dB bandwidth is fbw."""
    x = 1 + 2 * zeta ** 2
    wn = 2 * math.pi * fbw / math.sqrt(x + math.sqrt(x * x + 1))
    s = 2j * math.pi * f
    return np.abs((2 * zeta * wn * s + wn ** 2) / (s ** 2 + 2 * zeta * wn * s + wn ** 2)) ** 2


def output(dt, f0):
    f, s_db, _ = signal_spectrum(dt, FREF, 1e3, FREF / 2)
    S = 10 ** (s_db / 10) * h2(f)
    L = 10 * np.log10(S * (2 * math.pi * f0) ** 2 / 2 + 1e-300)
    jd, lines = discrete_jitter(f, L, resolution(len(dt), FREF), f0)
    worst = max((p for _, p in lines), default=float("nan"))
    return f, L, math.sqrt(np.trapezoid(S, f)), worst, len(lines)


def flicker(n, rng):
    W = np.fft.rfft(rng.standard_normal(n))
    ff = np.fft.rfftfreq(n, 1 / FREF)
    g = np.zeros_like(ff)
    g[1:] = np.sqrt(H_DTC / ff[1:] * FREF / 2)
    return np.fft.irfft(W * g, n)


def part1():
    n = 2_000_000
    f0 = 9.275e9 + 20e3
    m = np.clip(mash_q(n, 53, 20e3 / FREF), -1, 1)
    print(f"  MASH 1-1 code: min {m.min():.3f}, max {m.max():.3f}")
    rng = np.random.default_rng(7)
    c = rng.choice([-1.0, 1.0], n)
    even = COEF["a0"] + COEF["a2"] * m ** 2
    even = even - even.mean()                         # the offset calibration
    odd = COEF["a1"] * m + COEF["a3"] * m ** 3
    fl = flicker(n, rng)
    cases = {"even": even, "even chopped": c * even, "full": even + odd, "full chopped": c * even + odd,
             "flicker": fl, "flicker chopped": c * fl}
    out, spec = {}, {}
    for name, dt in cases.items():
        f, L, j, worst, nl = output(dt - dt.mean(), f0)
        out[name] = dict(jit=j, worst=worst, lines=nl)
        spec[name] = (f, L)
        print(f"  {name:16s}: jitter {j * 1e15:6.1f} fs, worst line {worst:7.1f} dBc ({nl} lines)")
    # implemented DTC, measured static INL, 342 kHz channel, range reduction (virtual 2 f0 = 106 + F342)
    f0r = (106 + F342) / 2 * FREF
    mr = np.clip(mash_q(n, 106, F342), -1, 1)
    st = -PP_MEAS * mr ** 2
    f, L, j, worst, nl = output(st - st.mean(), f0r)
    line = line_dbc(f, L, F342 * FREF, resolution(n, FREF))
    out["static 342k"] = dict(jit=j, worst=worst, lines=nl, line684=line)
    spec["static 342k"] = (f, L)
    print(f"  static INL, 342 kHz channel: line at {F342 * FREF / 1e3:.1f} kHz {line:.1f} dBc, worst {worst:.1f} dBc")

    rows = []

    def ck(name, ok, shown):
        rows.append(("A " + name, "PASS" if ok else "FAIL", shown))
        print(f"{'PASS' if ok else 'FAIL'}  {name:46s} {shown}")
    fs = lambda v: f"{v * 1e15:.1f} fs"
    o = out
    ck("A1 even INL: worst spur vs -52.9 dBc", abs(o["even"]["worst"] + 52.9) <= 1, f"{o['even']['worst']:.1f} dBc")
    ck("A2 even INL: jitter vs 57.2 fs", abs(o["even"]["jit"] / 57.2e-15 - 1) <= 0.15, fs(o["even"]["jit"]))
    ck("A3 even INL chopped: jitter vs 20.7 fs", abs(o["even chopped"]["jit"] / 20.7e-15 - 1) <= 0.15, fs(o["even chopped"]["jit"]))
    ck("A4 full INL: worst spur vs -52.8 dBc", abs(o["full"]["worst"] + 52.8) <= 1, f"{o['full']['worst']:.1f} dBc")
    ck("A5 full INL chopped: worst spur vs -68.0 dBc", abs(o["full chopped"]["worst"] + 68.0) <= 1.5,
       f"{o['full chopped']['worst']:.1f} dBc")
    ck("A6 full INL: jitter vs 57.9 fs, chopped vs 22.8 fs",
       abs(o["full"]["jit"] / 57.9e-15 - 1) <= 0.15 and abs(o["full chopped"]["jit"] / 22.8e-15 - 1) <= 0.15,
       f"{fs(o['full']['jit'])}, {fs(o['full chopped']['jit'])}")
    ck("A7 DTC flicker: jitter vs 18.1 fs", abs(o["flicker"]["jit"] / 18.1e-15 - 1) <= 0.15, fs(o["flicker"]["jit"]))
    ck("A8 DTC flicker chopped: jitter vs 3.6 fs", abs(o["flicker chopped"]["jit"] / 3.6e-15 - 1) <= 0.25,
       fs(o["flicker chopped"]["jit"]))
    w = o["static 342k"]["line684"]
    ck("A9 static INL, 342 kHz channel: spur vs -60.5 dBc", abs(w + 60.5) <= 2, f"{w:.1f} dBc")
    return rows, out, spec


# ------------------------------------------------------------------ part 2: the chip with journal inputs
def build(p, chop, cycles, frac=v10.FRAC, bits=16, seed=1):
    """V10's diagram, with the measured INL, the DTC flicker on the DTC, and a choice of channel."""
    f0 = (v10.NINT + frac) * FREF
    g = (1 / f0) / v10.FSR
    d = v10.build(p, A2_MEAS, chop, cycles, seed)
    for b in d["blocks"]:
        if b["id"] == "chop":
            b["params"]["h"] = H_DTC
        elif b["id"] == "dsm":
            b["params"].update(frac=frac, bits=bits)
        elif b["id"] == "dco":
            b["params"]["f0"] = f0
        elif b["id"] in ("dtc_r", "dtc_d"):
            b["params"]["gain"] = g if b["id"] == "dtc_r" else -g
    d["meta"] = {"f0": f0, "nbar": v10.NINT + frac}
    return d


def job(args):
    p, chop, cycles, full, frac, bits = args
    d = build(p, chop, cycles, frac, bits)
    f0 = d["meta"]["f0"]
    r = run(d, v10.lib10())
    x = out_phase(r, d, v10.SKIP)
    _, _, jt = pn(x, FREF, f0, 1e3, 100e6)
    f, L, _ = pn(x, FREF, f0, 300, 100e6)
    res = resolution(len(x), FREF)
    o = dict(jt=jt, spur=line_dbc(f, L, frac * FREF, res) - v10.DB2, mk=markers(f, L, MK1))
    if full:
        o["f"], o["L"] = f, L
    return o


H_DTC_V = 2 * 10 ** ((-163 + 10 * math.log10(200e3 / 1e3)) / 10) / (2 * math.pi * FREF) ** 2 * 1e3   # Section V-A


def job3(args):
    p, chop, cycles = args
    d = build(p, chop, cycles)
    for b in d["blocks"]:
        if b["id"] == "chop":
            b["params"]["h"] = H_DTC_V
    r = run(d, v10.lib10())
    x = out_phase(r, d, v10.SKIP)
    _, _, jt = pn(x, FREF, v10.F0, 1e3, 100e6)
    f, L, _ = pn(x, FREF, v10.F0, 300, 100e6)
    return dict(jt=jt, spur=line_dbc(f, L, v10.FRAC * FREF, resolution(len(x), FREF)) - v10.DB2, mk=markers(f, L, MK1))


def part3(cycles):
    p = json.load(open(HERE / "results" / "v10j_moleri2026_part2.json"))["part2"]["A"]["params"]
    with Pool(2) as pool:
        off, on = pool.map(job3, [(p, False, v10.SKIP + cycles), (p, True, v10.SKIP + cycles)])
    rows = []
    for nm, o in (("OFF", off), ("ON", on)):
        print(f"    chopping {nm:3s}: line {o['spur']:6.1f} dBc, jitter {o['jt'] * 1e15:6.1f} fs, markers 1k..10M "
              + " ".join(f"{m - v10.DB2:.2f}" for m in o["mk"]))
    d1 = on["mk"][0] - off["mk"][0]
    d3 = on["mk"][3] - off["mk"][3]
    for nm, v, ok in (("P4r PN at 1 kHz, ON - OFF vs -3.8 dB (+-1.5 dB), DTC flicker of Section V-A", d1, abs(d1 + 3.8) <= 1.5),
                      ("P3r PN at 1 MHz, ON - OFF vs +1.6 dB (+-1 dB), same run", d3, abs(d3 - 1.6) <= 1),
                      ("P2r OFF jitter vs 93.0 fs (+-10 %), same run", off["jt"] * 1e15, abs(off["jt"] * 1e15 / 93 - 1) <= 0.1)):
        rows.append((nm, "PASS" if ok else "FAIL", f"{v:+.2f}" if "PN" in nm else f"{v:.1f} fs"))
        print(f"{'PASS' if ok else 'FAIL'}  {nm:80s} {rows[-1][2]}")
    return rows, {"h": H_DTC_V, "off": off, "on": on}


def cal_markers(p):
    return job((p, True, v10.SKIP + 1_500_000, False, v10.FRAC, 16))["mk"][1:]


def part2(plot, cycles):
    betas = 2.0 ** np.arange(-2, 2.01, 0.5)
    sigb = [100e-15, 200e-15, 300e-15, 400e-15, 500e-15, 600e-15]
    cal, _ = bbcal.calibrate(cal_markers, v10.MK, 0.0, sigb, betas)
    cyc = v10.SKIP + cycles
    res, rows = {}, []
    for c in ("A", "B"):
        p, mk = cal[c]
        print(f"  frozen {c}: sigma_w {p['sig'] * 1e15:.0f} fs, h {p['h']:.3g}, gamma {p['gamma']:.3f}, beta {p['beta']:.3f}; "
              f"marker err " + " ".join(f"{t - m:+.2f}" for t, m in zip(v10.MK, mk)))
        with Pool(3) as pool:
            off, on, o342 = pool.map(job, [(p, False, cyc, True, v10.FRAC, 16), (p, True, cyc, True, v10.FRAC, 16),
                                           (p, False, cyc, False, F342, 24)])
        res[c] = dict(p=p, off=off, on=on, o342=o342)
        for nm, o in (("OFF", off), ("ON", on)):
            print(f"    21.3 kHz channel, chopping {nm:3s}: line {o['spur']:6.1f} dBc, jitter {o['jt'] * 1e15:6.1f} fs, "
                  "markers 1k..10M (9.275 GHz) " + " ".join(f"{m - v10.DB2:.2f}" for m in o["mk"]))
        print(f"    342 kHz channel, chopping OFF: line at {F342 * FREF / 1e3:.1f} kHz {o342['spur']:.1f} dBc, "
              f"jitter {o342['jt'] * 1e15:.1f} fs")

    def ck(name, va, vb, okf, fmt):
        oa, ob = okf(va), okf(vb)
        v = "PASS" if oa and ob else ("FAIL" if not oa and not ob else "OPEN")
        rows.append((name, v, f"A {fmt.format(va)}, B {fmt.format(vb)}"))
        print(f"{v}  {name:56s} A {fmt.format(va)}, B {fmt.format(vb)}")

    g = lambda fn: (fn(res["A"]), fn(res["B"]))
    ck("P1 342 kHz, OFF, static INL: spur vs -60.5 dBc (+-2 dB)", *g(lambda r: r["o342"]["spur"]),
       lambda v: abs(v + 60.5) <= 2, "{:.1f} dBc")
    ck("P2 21.3 kHz, OFF jitter vs 93.0 fs (+-10 %)", *g(lambda r: r["off"]["jt"] * 1e15),
       lambda v: abs(v / 93.0 - 1) <= 0.10, "{:.1f} fs")
    ck("P3 PN at 1 MHz, ON - OFF vs +1.6 dB (+-1 dB)", *g(lambda r: r["on"]["mk"][3] - r["off"]["mk"][3]),
       lambda v: abs(v - 1.6) <= 1, "{:+.2f} dB")
    ck("P4 PN at 1 kHz, ON - OFF vs -3.8 dB (+-1.5 dB)", *g(lambda r: r["on"]["mk"][0] - r["off"]["mk"][0]),
       lambda v: abs(v + 3.8) <= 1.5, "{:+.2f} dB")
    print("  reported: 21.3 kHz OFF spur from the static INL " + ", ".join(f"{c} {res[c]['off']['spur']:.1f}" for c in "AB")
          + " dBc vs measured -52.0 (dynamic INL, per the paper); ON line "
          + ", ".join(f"{c} {res[c]['on']['spur']:.1f}" for c in "AB") + " dBc; ON jitter "
          + ", ".join(f"{c} {res[c]['on']['jt'] * 1e15:.1f}" for c in "AB") + " fs (79.3 measured, calibrated)")
    if plot:
        plt = plot_setup()
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for c, ls in (("A", "-"), ("B", "--")):
            for k, col in (("off", "#cf222e"), ("on", "#1f6feb")):
                o = res[c][k]
                ax.semilogx(o["f"], o["L"] - v10.DB2, ls, color=col, lw=0.5,
                            label=f"{c} chopping {k.upper()}: {o['jt'] * 1e15:.1f} fs")
        ax.plot(v10.MK_F, [m - v10.DB2 for m in v10.MK], "o", color="k", mfc="white", ms=4, label="markers, ON (calibration)")
        ax.set(xlabel="offset (Hz)", ylabel="L(f) at 9.275 GHz (dBc/Hz)", ylim=(-160, -70), xlim=(1e3, 1e8),
               title="Moleri JSSC: measured static INL, DTC flicker on the DTC")
        ax.legend(fontsize=6, loc="lower left")
        fig.tight_layout()
        fig.savefig(FIG / "v10j_moleri2026.png")
    clean = lambda o: {k: v for k, v in o.items() if k not in ("f", "L")}
    return rows, {c: {"params": res[c]["p"], "off": clean(res[c]["off"]), "on": clean(res[c]["on"]),
                      "o342": clean(res[c]["o342"])} for c in res}


def plot1(spec):
    plt = plot_setup()
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for k, col in (("full", "#cf222e"), ("full chopped", "#1f6feb")):
        f, L = spec[k]
        ax[0].semilogx(f, L, color=col, lw=0.5, label=f"INL {k}")
    ax[0].set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", xlim=(1e3, 87.5e6), ylim=(-190, -60),
              title="authors' INL-only simulation (Fig. 10)")
    ax[0].legend(fontsize=7)
    for k, col in (("flicker", "#cf222e"), ("flicker chopped", "#1f6feb")):
        f, L = spec[k]
        ax[1].semilogx(f, L, color=col, lw=0.5, label=k)
    ax[1].set(xlabel="offset (Hz)", xlim=(1e3, 87.5e6), ylim=(-190, -90), title="DTC flicker only (Fig. 12(d))")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "v10j_moleri2026_part1.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=8_000_000)
    a = ap.parse_args()
    t0 = time.time()
    print(f"=== V10j  Moleri et al., JSSC (journal inputs): measured static INL a2 = {A2_MEAS:.4f} "
          f"({PP_MEAS * 1e15:.1f} fs pp), DTC flicker h = {H_DTC:.3g} s^2")
    out, rows = {}, []
    if a.part in (0, 1):
        print("part 1: the authors' linear simulations")
        r1, o1, spec = part1()
        rows += r1
        out["part1"] = o1
        if a.plot:
            plot1(spec)
    if a.part == 3:
        print(f"part 3: P4 rerun with the implemented DTC's flicker (Section V-A), h = {H_DTC_V:.3g} s^2")
        r3, o3 = part3(a.cycles)
        rows += r3
        out["part3"] = o3
    if a.part in (0, 2):
        print("part 2: the chip with journal inputs")
        r2, o2 = part2(a.plot, a.cycles)
        rows += r2
        out["part2"] = o2
    out["checks"] = rows
    fn = HERE / "results" / ("v10j_moleri2026.json" if a.part == 0 else f"v10j_moleri2026_part{a.part}.json")
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, v, _ in rows if v == k) for k in ("PASS", "OPEN", "FAIL")}
    print(f"{n['PASS']} pass, {n['OPEN']} open, {n['FAIL']} fail")


if __name__ == "__main__":
    main()
