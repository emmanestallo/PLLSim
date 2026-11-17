"""V8. M. Rossoni et al., "An 8.75GHz Fractional-N Digital PLL with a Reverse-Concavity Variable-Slope
DTC Achieving 57.3fsrms Integrated Jitter and -252.4dB FoM," ISSCC 2024, paper 10.1.

A DTC-based fractional-N bang-bang PLL. The paper publishes the measured DTC INL in both states of its
adaptive-concavity-zeroing loop (ACZ OFF: 1.2 ps pp bow; ACZ ON: 242 fs pp), and the spurs and jitter
they produce. The INL curves are fed to PLLSim as measured (digitized, validation/data/), so the spur
part has no fitted parameter.

Published, used as inputs:
  fref 250 MHz, carrier 8.75 GHz (N = 35 + FCWfrac), MASH 1-1 on the MMD, DTC on the reference path with
  sign-LMS gain calibration, DTC range 0..232 ps = 2 Tvco (Figs. 10.1.3, 10.1.4); measured INL OFF/ON
  (Fig. 10.1.4 top right); PN markers, ACZ ON, FCWfrac = 2^-16 (Fig. 10.1.5): 10 kHz -110.33,
  100 kHz -115.02, 1 MHz -120.03, 10 MHz -138.25 dBc/Hz.
Assumed (not published):
  PD-input noise = white sigma_w plus h / f^gamma (validation/blocks/edge_noise; the measured in-band PN
  falls about 5 dB/decade from 10 kHz to 1 MHz); DCO white FM only; DLF alpha/beta = 1/128; fine-DTC
  quantization off (the paper's fine DTC puts it under the thermal noise); LMS mu = 2^-20.
Calibration (ideal DTC, FCWfrac = 2^-16, random part only, PN markers only), then frozen:
  (h, gamma) to the 10 k / 100 kHz markers, DCO jitter to 10 MHz, beta (bandwidth) on a half-octave grid.
  Rule: a grid point must meet the 10 MHz marker (the oscillator) and the two in-band markers within
  0.5 dB; of those, the one closest at 1 MHz.
  The BBPD input sigma is not published and the markers do not fix it, so it is bracketed by two
  calibrations, A and B, and every prediction is reported for both:
    A  sigma_w = 101 fs: the white floor of the paper's simulated DTC phase noise (Fig. 10.1.2,
       -160 dBc/Hz, read as referred to the 250 MHz DTC edge), the published lower bound;
    B  the largest sigma_w (50 fs steps) whose best 1 MHz fit is within 0.5 dB of the best 1 MHz fit of
       any sigma_w (no grid point meets 1 MHz exactly: corner A itself misses it by 0.79 dB).
Predictions, not fitted. Tolerances fixed before the first run:
  P1  spur at fref * 2^-16 = 3.81 kHz: ACZ OFF -50.9 dBc (+-3 dB); ACZ ON -66.3 dBc and its 5th harmonic
      at 19.1 kHz -63.4 dBc (+-4 dB each: a 225 fs pp curve read off a figure)
  P2  discrete (spur) jitter, 1 kHz-100 MHz, at 2^-16: OFF 80.11 fs (+-15 %), ON 27.17 fs (+-30 %);
      with the measured random jitter (49.63 / 50.5 fs) this gives the published 94.2 / 57.3 fs
  P3  jitter with spurs vs FCWfrac 2^-16..2^-4 (Fig. 10.1.5 bottom, 13 channels, OFF and ON), computed
      as RSS(measured random 50 fs, PLLSim discrete): every point within 15 %
  P4  random part OFF vs ON (measured markers differ by -0.29 / -0.26 / +0.12 dB at 100 kHz / 1 MHz /
      10 MHz): PLLSim within 1 dB of the measured difference at each marker
  Verdict: PASS if A and B are both inside the tolerance, FAIL if both are outside, OPEN if they
  straddle it (the published data do not decide).
Diagnostic, added after run 1 (post hoc, not a pre-set check): the open-loop DTC residual of the
measured INL through |H| = 1 (the linear spur method of tests/fracspur.py), with the digitization error
bar of the ACZ ON curve.

Record. Run 3 (the one reported) is run 2's frozen calibration with the spur read-out fixed after the
independent review: the noise floor under a line was a median padded at the 1 kHz band edge, which read a
3.81 kHz line about 0.9 dB low; it is now a log-linear fit to the bins beside the lobe (bbpll._floor_db).
Run 2 first defined B as "meets 1 MHz within 0.5 dB" in absolute terms; no sigma_w did, so B
collapsed onto A. The rule was made relative (above) before any run-2 prediction had been read, and
run 2's calibration fits were kept (results/v8_rossoni2024_calibration.json) and reused.
Run 1 (kept: results/v8_rossoni2024_run1.json/.log, figures/v8_rossoni2024_run1.png) used
sigma_w = 0 and a cost that let the 10 MHz marker miss by 2.5 dB (DCO 0.47 fs: implausibly quiet). It
gave P1 OFF -48.2 (pass), P1 ON -61.7 (fail), P1 ON h5 -65.2 (pass), P2 OFF 104 fs (fail), P2 ON 29.6 fs
(pass), P3 OFF worst 22 % (fail), P3 ON 7 % (pass), P4 (fail by 0.05 dB). The BBPD input rms there was
about 120 fs; adding white BBPD noise moves the closed-loop OFF spur from -48.2 to -51.0 dBc (0 -> 600 fs)
toward the open-loop -51.5 dBc: a bang-bang PD follows the median of its input, and the ACZ-OFF error
is bimodal (the MASH toggles between two INL branches), so the spur depends on the dither the BBPD sees.

    python3 validation/v8_rossoni2024.py [--plot] [--quick]
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

from common import FIG, HERE, plot_setup
from bbpll import (bbpll, discrete_jitter, lib_bb, line_dbc, markers, out_phase, pn, resolution,
                   alias_check)
from pllsim import run
from pllsim.analysis import signal_spectrum

FREF, NINT = 250e6, 35
TABLE = str(HERE / "data" / "rossoni2024_inl.json")
MK_F = [1e4, 1e5, 1e6, 1e7]
MK_ON = [-110.33, -115.02, -120.03, -138.25]
MK_OFF = [-110.44, -115.31, -120.29, -138.13]
MEAS = dict(spur_off=-50.9, spur_on=-66.3, spur_on5=-63.4, jd_off=80.11e-15, jd_on=27.17e-15,
            jr_off=49.63e-15, jr_on=50.5e-15, jt_off=94.2e-15, jt_on=57.3e-15)
FCW_DATA = json.loads((HERE / "data" / "rossoni2024_jitter_vs_fcw.json").read_text())
SKIP = 300_000
OUT = HERE / "results"
SIG_A = 101e-15
SIG_B = [150e-15, 200e-15, 250e-15, 300e-15, 350e-15, 400e-15]


def config(p, frac, state, cycles, seed=1, ab=1 / 128):
    dtc = {"fsr": 232e-12, "bits": 20, "table": TABLE if state else "", "key": f"acz_{state}" if state else ""}
    return bbpll(FREF, NINT, frac, sig_w=p["sig"], h_fl=p["h"], gamma=p["gamma"], dco_jit=p["jit"],
                 beta=p["beta"], ab=ab, dtc=dtc, cycles=cycles, seed=seed)


def job(args):
    p, frac, state, cycles, seed, ab, full = args
    if cycles is None:                         # sweep: a shorter record once the lines are well resolved
        cycles = SKIP + (4_000_000 if frac <= 2 ** -13 else 1_500_000)
    d = config(p, frac, state, cycles, seed, ab)
    r = run(d, lib_bb())
    f0 = d["meta"]["f0"]
    x = out_phase(r, d, SKIP)
    f, L, jt = pn(x, FREF, f0, 1e3, 100e6)
    res = resolution(len(x), FREF)
    jd, lines = discrete_jitter(f, L, res, f0)
    fs = frac * FREF
    sp = [line_dbc(f, L, h * fs, res) for h in (1, 2, 3, 4, 5)] if fs * 5 < 100e6 else [float("nan")] * 5
    je, js = alias_check(r, d)
    jt_c = math.sqrt(max(jt ** 2 - js ** 2 + je ** 2, 0.0))       # 10-100 MHz from every DCO edge
    out = dict(frac=frac, state=state, jt=jt_c, jd=jd, jr=math.sqrt(max(jt_c ** 2 - jd ** 2, 0)),
               spurs=sp, mk=markers(f, L, MK_F), g1=float(r.signals["lms.g1"][-1]), nlines=len(lines))
    if full:
        out["f"], out["L"] = f, L
    return out


def _fit_inband(args):
    """For one (beta, sigma_w): fit (h, gamma) to the 10 k / 100 kHz markers and the DCO jitter to the 10 MHz
    marker (three passes). Returns (params, markers)."""
    beta, sig, cycles = args
    p = dict(sig=sig, h=4.6e-31, gamma=0.469, jit=1.49e-15, beta=beta)
    for _ in range(3):
        o = job((p, 2 ** -16, None, cycles, 1, 1 / 128, False))
        e = [t - m for t, m in zip(MK_ON, o["mk"])]
        dg = (e[0] - e[1]) / 10
        p = dict(p, gamma=min(max(p["gamma"] + dg, 0.0), 3.0), h=p["h"] * 10 ** (e[1] / 10) * 1e5 ** dg,
                 jit=p["jit"] * 10 ** (e[3] / 20))
    o = job((p, 2 ** -16, None, cycles, 1, 1 / 128, False))
    return p, o["mk"]


def calibrate(cycles, quick):
    """Corners A and B (see the docstring). Returns {"A": (p, err), "B": (p, err)}.
    The fits are cached in results/v8_rossoni2024_calibration.json (run 2's fits, from its log)."""
    cache = OUT / "v8_rossoni2024_calibration.json"
    if cache.exists() and not quick:
        rows = json.loads(cache.read_text())["fits"]
        fits = [(dict(sig=r["sig"], h=r["h"], gamma=r["gamma"], jit=r["jit"], beta=r["beta"]), r["err"]) for r in rows]
        print(f"  {len(fits)} grid fits from {cache.name}")
    else:
        betas = 2.0 ** np.arange(-3, 3.01, 0.5 if not quick else 1.0)
        sigs = [SIG_A] + (SIG_B if not quick else SIG_B[::2])
        args = [(b, s, cycles) for s in sigs for b in betas]
        with Pool(13) as pool:
            out = pool.map(_fit_inband, args)
        fits = [(p, [t - m for t, m in zip(MK_ON, mk)]) for p, mk in out]
        if not quick:
            OUT.mkdir(exist_ok=True)
            cache.write_text(json.dumps({"fits": [dict(p, err=e) for p, e in fits]}, default=float))
    best = {}
    for p, e in fits:
        if max(abs(e[3]), abs(e[0]), abs(e[1])) <= 0.5 and (p["sig"] not in best or abs(e[2]) < abs(best[p["sig"]][1][2])):
            best[p["sig"]] = (p, e)
    for s in sorted(best):
        p, e = best[s]
        print(f"  sigma_w {s * 1e15:4.0f} fs: best beta {p['beta']:.3f}, marker err " + " ".join(f"{x:+.2f}" for x in e))
    a = best[min(best, key=lambda s: abs(s - SIG_A))]
    floor = min(abs(e[2]) for _, e in best.values())
    admitted = [s for s, (_, e) in best.items() if abs(e[2]) <= floor + 0.5]
    return {"A": a, "B": best[max(admitted)]}


def predict(p, cyc, quick):
    fr = [2.0 ** e for e in FCW_DATA["fcw_exp"]]
    jobs = [(p, 2 ** -16, s, cyc, 1, 1 / 128, True) for s in ("off", "on")]
    jobs += [(p, x, s, None if not quick else cyc, 2, 1 / 128, False) for s in ("off", "on") for x in fr]
    with Pool(int(os.environ.get("V8_PROCS", 7))) as pool:   # ~0.8 GB per 4.3 M-cycle run
        outs = pool.map(job, jobs)
    sweep = {"off": outs[2:2 + len(fr)], "on": outs[2 + len(fr):]}
    return outs[0], outs[1], sweep


def open_loop(state, frac=2 ** -16, n=2_000_000, scale=1.0, extrap=False, wobble=0.0, seed=0):
    """Post-hoc diagnostic: the DTC residual INL(delay(qacc_k)) of the bit-true MASH 1-1, no loop.
    Returns (h1 dBc, in-band (1 kHz-1 MHz) residual rms s)."""
    d = json.loads(open(TABLE).read())[f"acz_{state}"]
    t, v = np.array(d["t_ps"]) * 1e-12, np.array(d["inl_fs"]) * 1e-15 * scale
    if wobble:
        v = v + np.random.default_rng(seed).uniform(-wobble, wobble, len(v))
    M = 2 ** 16
    F = round(frac * M)
    a1 = a2 = c2d = 0
    q, qs = 0.0, np.empty(n)
    for k in range(n):
        qs[k] = q
        s_ = a1 + F
        c1, a1 = divmod(s_, M)
        s_ = a2 + a1
        c2, a2 = divmod(s_, M)
        q += c1 + c2 - c2d - F / M
        c2d = c2
    nbar = NINT + F / M
    tau = (qs + 1) / (nbar * FREF)
    r = np.interp(tau, t, v)
    if extrap:                                 # linear extrapolation past the last digitized point
        hi = tau > t[-1]
        slope = (v[-1] - v[-6]) / (t[-1] - t[-6])
        r[hi] = v[-1] + slope * (tau[hi] - t[-1])
    f, s_db, _ = signal_spectrum(r, FREF, 1e3, 100e6)
    L = s_db + 20 * math.log10(2 * math.pi * nbar * FREF) - 10 * math.log10(2)
    return line_dbc(f, L, frac * FREF, resolution(n, FREF)), signal_spectrum(r, FREF, 1e3, 1e6)[2]


class Verdicts:
    """PASS (both corners inside), FAIL (both outside), OPEN (they straddle the tolerance)."""

    def __init__(self, title):
        self.rows, self.fail = [], False
        print(f"\n=== {title}")

    def __call__(self, name, a_ok, b_ok, detail):
        v = "PASS" if a_ok and b_ok else ("FAIL" if not a_ok and not b_ok else "OPEN")
        self.fail |= v == "FAIL"
        self.rows.append((name, v, detail))
        print(f"{v}  {name:58s} {detail}")
        return v

    def done(self):
        n = {k: sum(1 for _, v, _ in self.rows if v == k) for k in ("PASS", "OPEN", "FAIL")}
        print(f"{n['PASS']} pass, {n['OPEN']} open, {n['FAIL']} fail")
        return 1 if self.fail else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    ck = Verdicts("V8  Rossoni et al., ISSCC 2024 (8.75 GHz DTC bang-bang PLL, measured RCVS-DTC INL)")
    cyc_cal = SKIP + (600_000 if a.quick else 1_500_000)
    cyc = SKIP + (1_500_000 if a.quick else 4_000_000)
    print("calibration (ideal DTC, FCWfrac 2^-16, ACZ ON markers):")
    cal = calibrate(cyc_cal, a.quick)
    res = {}
    for c in ("A", "B"):
        p, mk = cal[c]
        mk = [t - x for t, x in zip(MK_ON, mk)]
        print(f"  frozen {c}: sigma_w {p['sig'] * 1e15:.0f} fs, h {p['h']:.3g}, gamma {p['gamma']:.3f}, beta {p['beta']:.3f} "
              f"(kdco 10 kHz, alpha = beta/128), DCO jitter {p['jit'] * 1e15:.3f} fs; markers "
              + " ".join(f"{m:.2f}" for m in mk))
        res[c] = predict(p, cyc, a.quick)
    for c in ("A", "B"):
        off, on, _ = res[c]
        print(f"\ncorner {c}, FCWfrac 2^-16 with the measured INL (LMS g1: OFF {off['g1']:.5f}, ON {on['g1']:.5f})")
        for nm, o in (("OFF", off), ("ON", on)):
            print(f"  ACZ {nm}: spurs h1..h5 " + " ".join(f"{s:7.1f}" for s in o["spurs"]) +
                  f" dBc | total {o['jt'] * 1e15:.1f} fs, discrete {o['jd'] * 1e15:.1f} fs, random "
                  f"{o['jr'] * 1e15:.1f} fs | markers " + " ".join(f"{m:.2f}" for m in o["mk"]))

    def both(fn):
        return fn(res["A"]), fn(res["B"])

    def ab_detail(va, vb, fmt):
        return f"A {fmt.format(va)}, B {fmt.format(vb)}"

    for nm, idx, st, meas, tol in (("P1 ACZ OFF spur 3.81 kHz vs -50.9 dBc (+-3 dB)", 0, 0, MEAS["spur_off"], 3),
                                   ("P1 ACZ ON spur 3.81 kHz vs -66.3 dBc (+-4 dB)", 0, 1, MEAS["spur_on"], 4),
                                   ("P1 ACZ ON 5th harm. 19.1 kHz vs -63.4 dBc (+-4 dB)", 4, 1, MEAS["spur_on5"], 4)):
        va, vb = both(lambda r: r[st]["spurs"][idx])
        ck(nm, abs(va - meas) <= tol, abs(vb - meas) <= tol, ab_detail(va, vb, "{:.1f} dBc"))
    for nm, st, jm, tol in (("P2 ACZ OFF discrete jitter vs 80.11 fs (+-15 %)", 0, MEAS["jd_off"], 0.15),
                            ("P2 ACZ ON discrete jitter vs 27.17 fs (+-30 %)", 1, MEAS["jd_on"], 0.30)):
        va, vb = both(lambda r: r[st]["jd"])
        ck(nm, abs(va / jm - 1) <= tol, abs(vb / jm - 1) <= tol,
           f"A {va * 1e15:.1f} fs ({(va / jm - 1) * 100:+.0f} %), B {vb * 1e15:.1f} fs ({(vb / jm - 1) * 100:+.0f} %)")
    pred3 = {c: {s: [math.hypot(50e-15, o["jd"]) * 1e15 for o in res[c][2][s]] for s in ("off", "on")} for c in "AB"}
    for s in ("off", "on"):
        meas = FCW_DATA[f"acz_{s}"]
        w = {c: max(abs(p_ / m_ - 1) for p_, m_ in zip(pred3[c][s], meas)) for c in "AB"}
        for c in "AB":
            print(f"  P3 {c} ACZ {s.upper():3s} pred " + " ".join(f"{x:5.1f}" for x in pred3[c][s]))
        print(f"  P3   ACZ {s.upper():3s} meas " + " ".join(f"{x:5.1f}" for x in meas))
        ck(f"P3 ACZ {s.upper()} jitter vs FCW, 13 channels, each within 15 %", w["A"] <= 0.15, w["B"] <= 0.15,
           f"worst: A {w['A'] * 100:.1f} %, B {w['B'] * 100:.1f} %")
    dm = [mo - mn for mo, mn in zip(MK_OFF, MK_ON)][1:]
    dd = {c: [mo - mn for mo, mn in zip(res[c][0]["mk"], res[c][1]["mk"])][1:] for c in "AB"}
    ok = {c: all(abs(x - y) <= 1 for x, y in zip(dd[c], dm)) for c in "AB"}
    ck("P4 random markers OFF-ON (100k/1M/10M) within 1 dB", ok["A"], ok["B"],
       "A " + " ".join(f"{x:+.2f}" for x in dd["A"]) + ", B " + " ".join(f"{x:+.2f}" for x in dd["B"]) +
       " dB; measured " + " ".join(f"{x:+.2f}" for x in dm))

    print("\ndiagnostic (post hoc): open-loop residual of the measured INL, |H| = 1, FCWfrac 2^-16")
    diag = {}
    for s in ("off", "on"):
        h1, rb = open_loop(s)
        diag[s] = (h1, rb)
        print(f"  ACZ {s.upper():3s}: h1 {h1:.1f} dBc, in-band (1 k-1 MHz) residual {rb * 1e15:.1f} fs")
    var = [open_loop("on", scale=242 / 225)[0], open_loop("on", extrap=True)[0]]
    var += [open_loop("on", wobble=3.2e-15, seed=k)[0] for k in range(4)]
    diag["on_bar"] = (min(var + [diag["on"][0]]), max(var + [diag["on"][0]]))
    print(f"  ACZ ON h1 digitization bar (242/225 rescale, extrapolation past 221 ps, +-1 px per point): "
          f"{diag['on_bar'][0]:.1f} .. {diag['on_bar'][1]:.1f} dBc (measured -66.3)")

    OUT.mkdir(exist_ok=True)
    clean = lambda o: {k: v for k, v in o.items() if k not in ("f", "L")}
    json.dump({"corners": {c: {"params": cal[c][0], "cal_marker_err_db": cal[c][1],
                               "off": clean(res[c][0]), "on": clean(res[c][1]),
                               "sweep_with_spurs_fs": pred3[c]} for c in "AB"},
               "verdicts": ck.rows, "diagnostic_open_loop": diag, "meas": MEAS, "fcw_meas": FCW_DATA},
              open(OUT / "v8_rossoni2024.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        inl = json.loads(open(TABLE).read())
        for s, c in (("off", "#cf222e"), ("on", "#1f6feb")):
            ax[0].plot(inl[f"acz_{s}"]["t_ps"], inl[f"acz_{s}"]["inl_fs"], color=c, label=f"ACZ {s.upper()}")
        ax[0].set(xlabel="DTC delay (ps)", ylabel="INL (fs)", title="Measured INL (digitized, Fig. 10.1.4)")
        ax[0].legend(fontsize=7)
        for c, ls in (("A", "-"), ("B", "--")):
            for o, col, lab in ((res[c][0], "#cf222e", "OFF"), (res[c][1], "#1f6feb", "ON")):
                ax[1].semilogx(o["f"], o["L"], ls, color=col, lw=0.5, label=f"{c} ACZ {lab}: {o['jt'] * 1e15:.1f} fs")
        ax[1].plot(MK_F, MK_ON, "o", color="k", mfc="white", ms=4, label="markers (ACZ ON, calibration)")
        rr = resolution(cyc - SKIP, FREF)
        for f_, s_, col in ((3.81e3, MEAS["spur_off"], "#cf222e"), (3.81e3, MEAS["spur_on"], "#1f6feb"),
                            (19.07e3, MEAS["spur_on5"], "#1f6feb")):
            ax[1].plot(f_, s_ - 10 * math.log10(1.5 * rr), "v", color=col, ms=6)
        ax[1].set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", ylim=(-160, -60), xlim=(1e3, 1e8),
                  title="FCWfrac = 2^-16 (triangles: measured spurs)")
        ax[1].legend(fontsize=6, loc="lower left")
        xs = FCW_DATA["fcw_exp"]
        for s, col in (("off", "#cf222e"), ("on", "#1f6feb")):
            ax[2].plot(xs, FCW_DATA[f"acz_{s}"], "o", color=col, mfc="white", ms=4, label=f"measured ACZ {s.upper()}")
            ax[2].fill_between(xs, pred3["A"][s], pred3["B"][s], color=col, alpha=0.25, lw=0)
            ax[2].plot(xs, pred3["A"][s], "-", color=col, lw=1.0, label=f"PLLSim A..B ACZ {s.upper()}")
            ax[2].plot(xs, pred3["B"][s], "--", color=col, lw=1.0)
        ax[2].set(xlabel="log2 FCWfrac", ylabel="jitter with spurs (fs)", title="Fig. 10.1.5: jitter vs channel")
        ax[2].legend(fontsize=6)
        fig.tight_layout()
        FIG.mkdir(exist_ok=True)
        fig.savefig(FIG / "v8_rossoni2024.png")
        print(f"plot: {FIG / 'v8_rossoni2024.png'}")
    print(f"({time.time() - t0:.0f} s)")
    return ck.done()


if __name__ == "__main__":
    raise SystemExit(main())
