"""F8. Functional check of the Rossoni et al. reverse-concavity DTC bang-bang PLL (ISSCC 2024 / JSSC 2024):
loop dynamics, hand-budget noise, spur positions, LMS locking, ACZ off/on. No fitting; no spur levels.

Model: the shared bang-bang builder (dsm, lms, dtc_lut with the paper's measured INL, bbpd, dlf, dco,
divider), fref 250 MHz, 8.75 GHz (N = 35 + frac), DTC 0..232 ps = 2 Tvco; per-cycle probes.
Noise sources by hand:
  DTC white floor -160 dBc/Hz at its 250 MHz edge (paper's simulated DTC noise) -> 101 fs per edge; the
  journal's integrated DTC jitter, 83-130 fs, brackets it
  DCO: white FM from the chip's 10 MHz marker (-138.25 dBc/Hz; by construction there)
  BBPD linearised as in F9/F10. Not published, so absent: reference, divider and the in-band 1/f the chip shows.
Loop: neither bandwidth nor gains are published. The design is the hand minimum-jitter bandwidth, where the
  in-band floor (pi/2 sigma_PD^2 white) meets the DCO's 1/f^2: f = (sigma_T / sigma_in) sqrt(f0 fref) / (2 pi);
  alpha/beta = 1/128, kdco 10 kHz/LSB (assumed).
ACZ: the paper's adaptive concavity loop is not modelled; its two converged states are the two measured INL
  tables (OFF 1.2 ps pp, ON 0.24 ps pp), so only its effect is shown.
Checks, tolerances fixed before the first run:
  B1 PLLSim |H| within 0.5 dB of the hand loop at 10-200 kHz; -3 dB and crossover within 15 %
  B2 PLLSim sigma_PD within 15 % of the hand value
  N1 ideal DTC: PLLSim vs hand, PN at 100 kHz and 1 MHz within 1.5 dB, jitter within 15 %
  N2 PLLSim vs chip (ACZ ON markers, 50.5 fs random): reported
  S1 ACZ OFF, channel 35 + 2^-12 (61 kHz): lines at 61 and 122 kHz
  T1 ACZ ON (same channel): the 61 kHz line drops by more than 6 dB (chip at its 3.8 kHz channel: 15.4 dB)
  L1 LMS from 0.9 settles to the hand value 1 / (1 + s) within 0.5 %, s = least-squares slope of the measured
     ACZ OFF INL over the delays the code visits

    python3 validation/f8_rossoni2024.py [--plot]
"""
import argparse
import json
import math
import time

import numpy as np

import functional as fn
from bbpll import bbpll, discrete_jitter, lib_bb, line_dbc, markers, out_phase, pn, resolution
from common import FIG, HERE, diagram, library, plot_setup
from pllsim import run

FREF, NINT, FSR = 250e6, 35, 232e-12
F0 = NINT * FREF
TABLE = str(HERE / "data" / "rossoni2024_inl.json")
SIG_DTC = math.sqrt(10 ** (-160 / 10) * FREF) / (2 * math.pi * FREF)
JIT_DCO = math.sqrt(10 ** (-138.25 / 10) * 1e7 ** 2 / F0 ** 3)
KDCO, AB, MU = 10e3, 1 / 128, 2 ** -19
SKIP, NA = 400_000, 600_000
F_NOISE = 2 ** -16 + 2 ** -24
F_SPUR = 2 ** -12 + 2 ** -24
CHIP = dict(mk=[-110.33, -115.02, -120.03, -138.25], j=50.5)


def hand_H(f, beta, sig_pd):
    z = np.exp(2j * math.pi * f / FREF)
    L = math.sqrt(2 / math.pi) / sig_pd * KDCO / (F0 * FREF) * (beta + beta * AB / (1 - 1 / z)) * (1 / z) / (1 - 1 / z)
    return L / (1 + L)


def dco_at_pd(f, H):
    s = F0 * JIT_DCO ** 2 / (2 * math.pi ** 2 * f ** 2) * np.abs(1 - H) ** 2
    return math.sqrt(np.trapezoid(s, f))


def design(sig_src):
    f = np.logspace(2, math.log10(FREF / 2), 4000)
    sig_pd, beta, fbw = 1.2 * sig_src, 1.0, 1e6
    for _ in range(30):
        sig_in = math.sqrt(sig_src ** 2 + (math.pi / 2 - 1) * sig_pd ** 2)
        fbw = JIT_DCO / sig_in * math.sqrt(F0 * FREF) / (2 * math.pi)
        lo, hi = 1e-3, 1e3
        for _ in range(60):
            beta = math.sqrt(lo * hi)
            b3, _ = fn.bw_hand(f, hand_H(f, beta, sig_pd))
            lo, hi = (beta, hi) if b3 < fbw else (lo, beta)
        sig_pd = math.sqrt(sig_src ** 2 + dco_at_pd(f, hand_H(f, beta, sig_pd)) ** 2)
    return beta, sig_pd, fbw


def lms_hand(key):
    """g1 at which the least-squares slope of the DTC delay against the code is one Tvco per unit code."""
    d = diagram([("dsm", "dsm", {"n_int": NINT, "frac": F_SPUR, "order": 2, "bits": 24})], [],
                fref=FREF, cycles=300_000, pn_cycles=10)
    q = np.asarray(run(d, library()).signals["dsm.qacc"], float)
    tab = json.loads(open(TABLE).read())[key]
    t_tab, i_tab = np.asarray(tab["t_ps"]) * 1e-12, np.asarray(tab["inl_fs"]) * 1e-15
    T0 = 1 / ((NINT + F_SPUR) * FREF)
    G = T0 / FSR
    g = 1.0
    for _ in range(20):
        tau = (G + G * g * q) * FSR
        dl = tau + np.interp(tau, t_tab, i_tab)
        slope = np.polyfit(q, dl, 1)[0]
        g *= T0 / slope
    return g


def one(frac, key, beta):
    dtc = {"fsr": FSR, "bits": 20, "table": TABLE if key else "", "key": key or ""}
    d = bbpll(FREF, NINT, frac, sig_w=SIG_DTC, h_fl=0.0, dco_jit=JIT_DCO, beta=beta, ab=AB, kdco=KDCO, bits=24,
              dtc=dtc, mu=MU, cycles=SKIP + NA, pn_cycles=1000)
    for b in d["blocks"]:
        if b["id"] == "lms":
            b["params"]["g1_0"] = 0.9
    d["blocks"] += [{"id": i, "type": "probe", "x": 0, "y": 0, "params": {}} for i in ("pref", "ppr", "ppd")]
    d["wires"] += [{"src": ["en", "t_n"], "dst": ["pref", "t"]}, {"src": ["dtc", "t_d"], "dst": ["ppr", "t"]},
                   {"src": ["div", "div"], "dst": ["ppd", "t"]}]
    r = run(d, lib_bb())
    y = np.asarray(out_phase(r, d, SKIP))
    sg = r.signals
    x = np.asarray(sg["pref.x"][SKIP:])
    e = np.asarray(sg["ppd.x"][SKIP:]) - np.asarray(sg["ppr.x"][SKIP:])
    g1 = np.asarray(sg["lms.g1"])[::500]
    del r, sg
    f, L, _ = pn(y, FREF, d["meta"]["f0"], 1e3, FREF / 2)
    return dict(x=x, y=y, spd=float(np.std(e - np.mean(e))), g1=g1, f=f, L=L, f0=d["meta"]["f0"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    beta, sig_pd, fbw = design(SIG_DTC)
    g1_hand = lms_hand("acz_off")
    print(f"=== F8 Rossoni 2024: DTC {SIG_DTC * 1e15:.0f} fs, DCO {JIT_DCO * 1e15:.2f} fs/period; hand sigma_PD {sig_pd * 1e15:.0f} fs, "
          f"minimum-jitter bandwidth {fbw / 1e6:.2f} MHz -> beta {beta:.3f}; LMS target (ACZ OFF INL) {g1_hand:.4f}", flush=True)
    rows = []

    def ck(name, ok, shown, verdict=None):
        vv = verdict or ("PASS" if ok else "FAIL")
        rows.append((name, vv, shown))
        print(f"{vv}  {name:60s} {shown}", flush=True)

    o = one(F_NOISE, None, beta)
    print(f"  ran loop/noise ({time.time() - t0:.0f} s)", flush=True)
    fh, H = fn.xfer(o["x"], o["y"], FREF)
    Hh = hand_H(fh, beta, sig_pd)
    b3, bc, inb = fn.bw(fh, H, Hh, inband=(10e3, 200e3))
    h3, hc = fn.bw_hand(fh, Hh)
    ck("B1 |H| vs hand within 0.5 dB in band; -3 dB, crossover within 15 %",
       abs(inb) <= 0.5 and abs(b3 / h3 - 1) <= 0.15 and abs(bc / hc - 1) <= 0.15,
       f"in band {inb:+.2f} dB; -3 dB {b3 / 1e6:.2f} vs {h3 / 1e6:.2f} MHz; crossover {bc / 1e6:.2f} vs {hc / 1e6:.2f} MHz")
    ck("B2 sigma_PD in PLLSim vs hand (15 %)", abs(o["spd"] / sig_pd - 1) <= 0.15, f"{o['spd'] * 1e15:.0f} vs {sig_pd * 1e15:.0f} fs")
    f, L = o["f"], o["L"]
    s_in = math.sqrt(SIG_DTC ** 2 + (math.pi / 2 - 1) * sig_pd ** 2)
    Lh, jh = fn.hand_budget(f, hand_H(f, beta, sig_pd), s_in, F0, FREF, JIT_DCO, 1e4, FREF / 2)
    m = f >= 1e4
    jn = math.sqrt(2 * np.trapezoid(10 ** (L[m] / 10), f[m])) / (2 * math.pi * F0)
    mk, mh = markers(f, L, [1e4, 1e5, 1e6, 1e7]), markers(f, Lh, [1e5, 1e6])
    ck("N1 ideal DTC: PLLSim vs hand, PN at 100 kHz / 1 MHz within 1.5 dB; jitter within 15 %",
       abs(mk[1] - mh[0]) <= 1.5 and abs(mk[2] - mh[1]) <= 1.5 and abs(jn / jh - 1) <= 0.15,
       f"PN {mk[1]:.1f} / {mk[2]:.1f} vs hand {mh[0]:.1f} / {mh[1]:.1f} dBc/Hz; jitter {jn * 1e15:.1f} vs {jh * 1e15:.1f} fs")
    ck("N2 PLLSim vs chip (reported)", None,
       "chip minus PLLSim at 10k / 100k / 1M / 10M: " + " ".join(f"{c - p_:+.1f}" for c, p_ in zip(CHIP["mk"], mk))
       + f" dB; jitter {jn * 1e15:.1f} vs {CHIP['j']} fs (random)", verdict="INFO")
    fn_, Ln_, Lhn = f, L, Lh
    del o
    res = resolution(NA, FREF)
    fs = F_SPUR * FREF
    out = {}
    for key in ("acz_off", "acz_on"):
        oo = one(F_SPUR, key, beta)
        _, lines = discrete_jitter(oo["f"], oo["L"], res, oo["f0"])
        out[key] = dict(lines=lines, line=line_dbc(oo["f"], oo["L"], fs, res), g1=oo["g1"], f=oo["f"], L=oo["L"])
        del oo
        print(f"  ran {key} ({time.time() - t0:.0f} s)", flush=True)
    hit = fn.lines_near(out["acz_off"]["lines"], [fs, 2 * fs], 3 * res)
    ck("S1 ACZ OFF: lines at 61 and 122 kHz", all(h is not None for h in hit),
       ", ".join("-" if h is None else f"{h[0] / 1e3:.1f} kHz" for h in hit))
    drop = out["acz_off"]["line"] - out["acz_on"]["line"]
    ck("T1 ACZ ON: the 61 kHz line drops by more than 6 dB", drop > 6,
       f"{drop:.1f} dB lower (chip, 3.8 kHz channel: 15.4 dB)")
    kset, gf = fn.settle(out["acz_off"]["g1"])
    ck("L1 LMS from 0.9 settles to 1/(1+s) of the measured INL within 0.5 %", abs(gf / g1_hand - 1) <= 0.005,
       f"final {gf:.4f} vs {g1_hand:.4f}; settled (1 %) by cycle {kset * 500:,}")
    json.dump(dict(rows=rows, design=dict(beta=beta, sig_pd=sig_pd, fbw=fbw),
                   bw=dict(pllsim_3db=b3, pllsim_cross=bc, hand_3db=h3, hand_cross=hc, inband_db=inb),
                   noise=dict(pn=mk, hand=mh, j=jn, j_hand=jh, chip=CHIP), acz_drop=drop, lms=dict(final=gf, hand=g1_hand),
                   lines_off=out["acz_off"]["lines"][:8]),
              open(HERE / "results" / "f8_rossoni2024.json", "w"), indent=1, default=float)
    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.7))
        fb, hb = fn.logbin(fh, H, fmin=10e3)
        ax[0].semilogx(fb, 20 * np.log10(np.abs(hb)), "o-", color="#1f6feb", ms=2.5, lw=0.8, label="PLLSim (measured)")
        ax[0].semilogx(fh, 20 * np.log10(np.abs(Hh)), "--", color="k", lw=1, label="hand (linearised BBPD)")
        ax[0].set(xlim=(1e4, 5e7), ylim=(-25, 6), xlabel="offset (Hz)", ylabel="|H| (dB)",
                  title=f"loop (no published BW; design {fbw / 1e6:.1f} MHz)")
        ax[0].legend(fontsize=7)
        ax[1].semilogx(fn_, Ln_, color="#1f6feb", lw=0.5, label=f"PLLSim, hand sources: {jn * 1e15:.1f} fs")
        ax[1].semilogx(fn_, Lhn, "--", color="k", lw=1, label=f"hand budget: {jh * 1e15:.1f} fs")
        ax[1].plot([1e4, 1e5, 1e6, 1e7], CHIP["mk"], "o", color="#cf222e", mfc="white", label="chip, ACZ ON: 50.5 fs random")
        ax[1].set(xlim=(1e3, 1.25e8), ylim=(-165, -100), xlabel="offset (Hz)", ylabel="L(f) at 8.75 GHz (dBc/Hz)",
                  title="noise from hand sources only")
        ax[1].legend(fontsize=7)
        ax[2].semilogx(out["acz_off"]["f"], out["acz_off"]["L"], color="#cf222e", lw=0.5, label="ACZ OFF INL (1.2 ps pp)")
        ax[2].semilogx(out["acz_on"]["f"], out["acz_on"]["L"], color="#1f6feb", lw=0.5, label="ACZ ON INL (0.24 ps pp)")
        for k in (1, 2, 3):
            ax[2].axvline(k * fs, color="k", lw=0.5, ls=":")
        ax[2].set(xlim=(2e4, 1e6), ylim=(-140, -50), xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)",
                  title="spurs at k x 61 kHz, ACZ off / on")
        ax[2].legend(fontsize=7)
        g = out["acz_off"]["g1"]
        ax[3].plot(np.arange(len(g)) * 500 / 1e3, g, color="#1f6feb", lw=0.8, label="PLLSim g1 (ACZ OFF INL)")
        ax[3].axhline(g1_hand, color="k", ls="--", lw=1, label="hand 1/(1+s)")
        ax[3].set(xlabel="reference cycles (thousands)", ylabel="LMS DTC gain", title="LMS locking")
        ax[3].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "f8_rossoni2024.png")
    print(f"({time.time() - t0:.0f} s)")
    n = {k: sum(1 for _, x_, _ in rows if x_ == k) for k in ("PASS", "FAIL")}
    print(f"{n['PASS']} pass, {n['FAIL']} fail (N2 reported)")


if __name__ == "__main__":
    main()
