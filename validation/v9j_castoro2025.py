"""V9j. The multi-DTC PLL of V9 rebuilt from its journal version: G. Castoro et al., "A Low-Jitter
Fractional-N Digital PLL With Spur Cancellation Based on a Multi-DTC Topology," IEEE JSSC, early access 2025 (doi 10.1109/JSSC.2025.3560870).

The journal states the inputs of the authors' behavioral simulation of the spur cancellation (Section III-A,
Fig. 4) and of its sensitivity to DTC mismatch (Section IV, Fig. 10), which the digest did not:
  fref 250 MHz, f0 = 10 GHz + 60 kHz (N = 40 + 2.4e-4), DTC range 240 ps, the same quadratic nonlinearity
  in every DTC, tau_NL ~ x^2 of the code, 1.8 ps peak-to-peak INL; one MASH 1-1 per DTC, phase shifts by
  presetting the first accumulator to h/3; white reference noise, 250 fs rms absolute jitter; random-walk
  DCO noise, -118 dBc/Hz at 1 MHz; no other noise.
  Published: conventional (one DTC/PD) first two spurs -49.3 and -60.6 dBc, discrete jitter 103 fs;
  three DTC/PD paths at 120 degrees: the largest residual is the third harmonic, -68.4 dBc, discrete jitter
  18 fs. Fig. 10, INLs 1.62 / 1.8 / 1.98 ps (10 % mismatch): residual first harmonic -74.0 dBc, second
  below -90 dBc.
Read before the run (not stated, chosen from the text):
  - INL is the deviation from the end-point line over the full 240 ps range (the usual definition):
    dtc a2 = -4 x 1.8 ps / 240 ps = -0.03. The MASH 1-1 code sweeps 2 Tdco = 200 ps of it, so the bow
    over the swept code is 1.25 ps pp. (Reading the 1.8 ps as the swept-code bow would add 3.2 dB to the
    spurs; reading it as the pp of a2 x^2 itself would take 15 dB off.)
  - Loop: bang-bang (the chip's PD), proportional/integral = 128, bandwidth 1.27 MHz, the optimum of the
    paper's eq. (8) for these noise levels; the proportional gain set from the linearised BBPD gain
    sqrt(2/pi) / 250 fs. In-band spurs (60-180 kHz) depend little on it; discrete jitter somewhat.
Part 1 (linear): the PD-input error of each path, INL(Q_h) with its best-fit line removed (the converged
  LMS), averaged over the paths, through a second-order low-pass with -3 dB at 1.27 MHz. This is the
  authors' eq. (4) with a linear PD.
Part 2 (closed loop): V9's diagram (three dsm, three lms, three dtc, three bbpd, avg3, tshift, dlf, dco,
  divider) with one common reference-noise source and the DCO noise above.
Checks, each in both parts, tolerances fixed before the first run:
  C1 conventional, h1: -49.3 dBc (+-1.5 dB)       C2 conventional, h2: -60.6 dBc (+-1.5 dB)
  C3 conventional, discrete jitter: 103 fs (+-15 %)
  C4 three paths at 120 degrees, worst residual line: -68.4 dBc (+-1.5 dB), and it is h3
  C5 three paths at 120 degrees, discrete jitter: 18 fs (+-25 %)
  C6 10 % INL mismatch, residual h1: -74.0 dBc (+-2 dB)
  C7 10 % INL mismatch, residual h2: below -90 dBc (<= -89; a linear 3-phasor sum gives -85.4 from C2,
     so the published value is itself a test of how the paths add)

    python3 validation/v9j_castoro2025.py [--plot] [--part 1|2]
"""
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

from common import FIG, HERE, diagram, library, plot_setup
from bbpll import discrete_jitter, line_dbc, out_phase, pn, resolution
from pllsim import run
from pllsim.analysis import signal_spectrum
import v9_castoro2023 as v9

FREF, NINT = 250e6, 40
FRAC = (round(60e3 / FREF * 2 ** 24) | 1) / 2 ** 24
F0 = (NINT + FRAC) * FREF
T0 = 1 / F0
FS = FRAC * FREF
FSR = 240e-12
G = T0 / FSR
A2 = -4 * 1.8e-12 / FSR
SIG_REF = 250e-15
JIT_DCO = math.sqrt(10 ** (-118 / 10) * 1e6 ** 2 / F0 ** 3)
FBW = 1.27e6
KDCO = 10e3
BETA = 2 * math.pi * F0 * FBW / (math.sqrt(2 / math.pi) / SIG_REF * KDCO)
MISMATCH = (0.9, 1.0, 1.1)
SKIP = 1_000_000
CASES = {"single": (1, 0.0, (1.0,)), "aligned": (3, 0.0, (1.0,) * 3), "120": (3, 120.0, (1.0,) * 3),
         "120 mismatch": (3, 120.0, MISMATCH)}
PUB = dict(h1=-49.3, h2=-60.6, jd=103e-15, h3_120=-68.4, jd_120=18e-15, h1_mm=-74.0, h2_mm=-90.0)


# ------------------------------------------------------------------ part 1: linear PD
def mash_q(n, phase):
    d = diagram([("dsm", "dsm", {"n_int": NINT, "frac": FRAC, "order": 2, "bits": 24, "phase": phase})], [],
                fref=FREF, cycles=n, pn_cycles=10, seed=1)
    return np.asarray(run(d, library()).signals["dsm.qacc"], float)


def h2(f, fbw=FBW, zeta=0.707):
    x = 1 + 2 * zeta ** 2
    wn = 2 * math.pi * fbw / math.sqrt(x + math.sqrt(x * x + 1))
    s = 2j * math.pi * f
    return np.abs((2 * zeta * wn * s + wn ** 2) / (s ** 2 + 2 * zeta * wn * s + wn ** 2)) ** 2


def lines_of(f, L, res):
    jd, _ = discrete_jitter(f, L, res, F0)
    h = [line_dbc(f, L, k * FS, res) for k in (1, 2, 3)]
    return jd, h


def part1():
    n = 3_000_000
    res = resolution(n, FREF)
    qs = {ph: mash_q(n, ph) for ph in (0.0, 1 / 3, 2 / 3)}
    print(f"  MASH 1-1 code range {qs[0.0].min():.3f} .. {qs[0.0].max():.3f}; dtc a2 {A2:.3f}, swept-code bow "
          f"{abs(A2) * FSR * G ** 2 * 1e12:.2f} ps pp")
    out, spec = {}, {}
    for name, (nbr, th, scale) in CASES.items():
        e = np.zeros(n)
        for i in range(nbr):
            ph = (i * th / 360.0) % 1.0
            q = qs[min(qs, key=lambda k: abs(k - ph))]
            tau = scale[i] * A2 * FSR * (G + G * q) ** 2
            A = np.vstack([np.ones(n), q]).T
            tau = tau - A @ np.linalg.lstsq(A, tau, rcond=None)[0]          # the converged LMS gain and offset
            e += tau / nbr
        f, s_db, _ = signal_spectrum(e, FREF, 1e3, FREF / 2)
        S = 10 ** (s_db / 10) * h2(f)
        L = 10 * np.log10(S * (2 * math.pi * F0) ** 2 / 2 + 1e-300)
        jd, h = lines_of(f, L, res)
        _, lines = discrete_jitter(f, L, res, F0)
        worst = max(lines, key=lambda t: t[1]) if lines else (float("nan"), float("nan"))
        out[name] = dict(jd=jd, h=h, worst_f=worst[0], worst=worst[1])
        spec[name] = (f, L)
        print(f"  {name:13s}: h1..h3 " + " ".join(f"{v:7.1f}" for v in h) + f" dBc, worst {worst[1]:.1f} dBc at "
              f"{worst[0] / 1e3:.0f} kHz, discrete {jd * 1e15:.1f} fs")
    return out, spec


# ------------------------------------------------------------------ part 2: closed loop, bang-bang
_EX2 = []


def ex2():
    """E[x^2] of the normalised DTC code x = G (1 + Q): sets each path's mean INL delay."""
    if not _EX2:
        q = mash_q(1_000_000, 0.0)
        _EX2.append(G ** 2 * float(np.mean((1 + q) ** 2)))
    return _EX2[0]


def build(nbr, theta, scale, cycles, seed=1, sig=SIG_REF, beta=BETA, null=False):
    """null: give each path's DTC an offset that cancels its mean INL delay against path 1's (the paper's
    auxiliary-DTC calibration of Fig. 9, converged: a zero-average error at every BBPD)."""
    blocks = [("ref", "reference", {"pn_dbc": -400}),
              ("en", "edge_noise", {"sigma": sig, "h": 0.0, "gamma": 1.0}),
              ("dlf", "dlf", {"alpha": beta / 128, "beta": beta, "bits": 40, "frac": 24}),
              ("dco", "dco", {"f0": F0, "kdco": KDCO, "jitter": JIT_DCO}),
              ("div", "divider", {}),
              ("probe", "probe", {})]
    wires = [("ref.t", "en.t"), ("dlf.code", "dco.code"), ("dco.clk", "div.clk"), ("div.div", "probe.t"),
             ("dsm0.N", "div.N")]
    for i in range(nbr):
        ph = (i * theta / 360.0) % 1.0
        blocks += [(f"dsm{i}", "dsm", {"n_int": NINT, "frac": FRAC, "order": 2, "bits": 24, "phase": ph}),
                   (f"lms{i}", "lms", {"mu1": 2 ** -20, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 0}),
                   (f"dtc{i}", "dtc", {"fsr": FSR, "bits": 20, "gain": G, "a2": A2 * scale[i], "a3": 0.0,
                                       "offset": G - (A2 * (scale[i] - 1) * ex2() if null else 0.0)}),
                   (f"bb{i}", "bbpd", {"sigma": 0.0})]
        wires += [("en.t_n", f"dtc{i}.t"), (f"dsm{i}.qacc", f"lms{i}.qacc"), (f"bb{i}.e", f"lms{i}.e"),
                  (f"lms{i}.d", f"dtc{i}.code"), (f"dtc{i}.t_d", f"bb{i}.ref")]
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
    d = diagram(blocks, wires, fref=FREF, cycles=cycles, pn_cycles=20_000, seed=seed)
    d["meta"] = {"f0": F0, "nbar": NINT + FRAC}
    return d


def job(args):
    name, cycles = args[:2]
    sig, beta, null = args[2:] if len(args) > 2 else (SIG_REF, BETA, False)
    nbr, th, scale = CASES[name]
    d = build(nbr, th, scale, cycles, sig=sig, beta=beta, null=null)
    r = run(d, v9.lib9())
    r.signals["dsm.qacc"] = r.signals["dsm0.qacc"]
    x = out_phase(r, d, SKIP)
    f, L, jt = pn(x, FREF, F0, 1e3, 100e6)
    res = resolution(len(x), FREF)
    jd, h = lines_of(f, L, res)
    _, lines = discrete_jitter(f, L, res, F0)
    worst = max(lines, key=lambda t: t[1]) if lines else (float("nan"), float("nan"))
    g1 = [float(r.signals[f"lms{i}.g1"][k]) for i in range(nbr) for k in (SKIP, -1)]
    return dict(name=name, jt=jt, jd=jd, h=h, worst_f=worst[0], worst=worst[1], g1=g1, f=f, L=L)


def part2(cycles):
    with Pool(4) as pool:
        outs = pool.map(job, [(nm, SKIP + cycles) for nm in CASES])
    out, spec = {}, {}
    for o in outs:
        spec[o["name"]] = (o.pop("f"), o.pop("L"))
        out[o["name"]] = o
        print(f"  {o['name']:13s}: h1..h3 " + " ".join(f"{v:7.1f}" for v in o["h"]) + f" dBc, worst {o['worst']:.1f} dBc"
              f" at {o['worst_f'] / 1e3:.0f} kHz, discrete {o['jd'] * 1e15:.1f} fs, total {o['jt'] * 1e15:.1f} fs, "
              "LMS g1 (at skip, end) " + " ".join(f"{g:.4f}" for g in o["g1"]))
    return out, spec


def diag():
    """Diagnostics added after the first run (not scored): (a) the mismatch case with each path's mean INL
    delay nulled, as the paper's auxiliary-DTC loop does; (b) a 2 ps reference noise (beta x 8, same
    linearised bandwidth), where the BBPDs are linearised, which should land on the linear-PD numbers."""
    sig2 = 2e-12
    beta2 = BETA * sig2 / SIG_REF
    jobs = [("120 mismatch", SKIP + 3_000_000, SIG_REF, BETA, True)]
    jobs += [(nm, SKIP + 10_000_000, sig2, beta2, True) for nm in ("single", "120", "120 mismatch")]
    with Pool(4) as pool:
        outs = pool.map(job, jobs)
    tags = ["250 fs, offsets nulled", "2 ps, offsets nulled", "2 ps, offsets nulled", "2 ps, offsets nulled"]
    res = []
    for t, o in zip(tags, outs):
        o.pop("f"), o.pop("L")
        o["setting"] = t
        res.append(o)
        print(f"  {o['name']:13s} ({t}): h1..h3 " + " ".join(f"{v:7.1f}" for v in o["h"]) + f" dBc, worst {o['worst']:.1f} dBc"
              f" at {o['worst_f'] / 1e3:.0f} kHz, discrete {o['jd'] * 1e15:.1f} fs, LMS g1 end "
              + " ".join(f"{g:.4f}" for g in o["g1"][1::2]))
    return res


def checks(tag, o):
    rows = []

    def ck(name, ok, shown):
        v = "PASS" if ok else "FAIL"
        rows.append((f"{tag} {name}", v, shown))
        print(f"{v}  {tag} {name:48s} {shown}")
    s, t, m = o["single"], o["120"], o["120 mismatch"]
    ck("C1 conventional h1 vs -49.3 dBc", abs(s["h"][0] + 49.3) <= 1.5, f"{s['h'][0]:.1f} dBc")
    ck("C2 conventional h2 vs -60.6 dBc", abs(s["h"][1] + 60.6) <= 1.5, f"{s['h'][1]:.1f} dBc")
    ck("C3 conventional discrete jitter vs 103 fs", abs(s["jd"] / 103e-15 - 1) <= 0.15, f"{s['jd'] * 1e15:.1f} fs")
    is_h3 = abs(t["worst_f"] - 3 * FS) < 0.05 * FS
    ck("C4 120 deg worst residual vs -68.4 dBc, at h3", abs(t["worst"] + 68.4) <= 1.5 and is_h3,
       f"{t['worst']:.1f} dBc at {t['worst_f'] / 1e3:.0f} kHz")
    ck("C5 120 deg discrete jitter vs 18 fs", abs(t["jd"] / 18e-15 - 1) <= 0.25, f"{t['jd'] * 1e15:.1f} fs")
    ck("C6 mismatch residual h1 vs -74.0 dBc", abs(m["h"][0] + 74.0) <= 2, f"{m['h'][0]:.1f} dBc")
    ck("C7 mismatch residual h2 <= -89 dBc", not (m["h"][1] > -89), f"{m['h'][1]:.1f} dBc")
    return rows


def plot(s1, s2):
    plt = plot_setup()
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for a, s, ttl in ((ax[0], s1, "linear PD (authors' eq. 4)"), (ax[1], s2, "closed loop, bang-bang")):
        if s is None:
            continue
        for k, col in (("single", "#cf222e"), ("120", "#1f6feb"), ("120 mismatch", "#8250df")):
            f, L = s[k]
            a.semilogx(f, L, color=col, lw=0.5, label=k)
        a.set(xlabel="offset (Hz)", xlim=(1e4, 1e8), title=ttl)
        a.legend(fontsize=7)
    ax[0].set(ylabel="L(f) at 10 GHz (dBc/Hz)", ylim=(-180, -40))
    fig.tight_layout()
    fig.savefig(FIG / "v9j_castoro2025.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=3_000_000)
    ap.add_argument("--diag", action="store_true")
    a = ap.parse_args()
    if a.diag:
        print(f"=== V9j diagnostics (not scored); mean INL delay per path: E[x^2] = {ex2():.4f}, path offsets "
              + ", ".join(f"{G - A2 * (s - 1) * ex2():.5f}" for s in MISMATCH))
        res = diag()
        json.dump(res, open(HERE / "results" / "v9j_castoro2025_diag.json", "w"), indent=1, default=float)
        return
    t0 = time.time()
    print(f"=== V9j  Castoro et al., JSSC (Fig. 4 / Fig. 10 simulation inputs): f0 {F0 / 1e9:.5f} GHz, spur {FS / 1e3:.2f} kHz, "
          f"a2 {A2:.3f}, ref {SIG_REF * 1e15:.0f} fs, DCO {JIT_DCO * 1e15:.2f} fs/period, beta {BETA:.3f}")
    out, rows, s1, s2 = {}, [], None, None
    if a.part in (0, 1):
        print("part 1: linear PD")
        o1, s1 = part1()
        rows += checks("lin", o1)
        out["part1"] = o1
    if a.part in (0, 2):
        print("part 2: closed loop, bang-bang")
        o2, s2 = part2(a.cycles)
        rows += checks("BB", o2)
        out["part2"] = o2
    if a.plot:
        plot(s1, s2)
    out["checks"] = rows
    fn = HERE / "results" / ("v9j_castoro2025.json" if a.part == 0 else f"v9j_castoro2025_part{a.part}.json")
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, v, _ in rows if v == k) for k in ("PASS", "OPEN", "FAIL")}
    print(f"{n['PASS']} pass, {n['OPEN']} open, {n['FAIL']} fail")


if __name__ == "__main__":
    main()
