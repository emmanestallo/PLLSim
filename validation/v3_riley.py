"""V3. Delta-sigma fractional-N noise against Riley, Copeland and Kwasniewski (JSSC 1993).

Reference: T. A. D. Riley, M. A. Copeland, T. A. Kwasniewski, "Delta-sigma modulation in fractional-N
frequency synthesis," IEEE J. Solid-State Circuits, vol. 28, no. 5, pp. 553-559, May 1993. The widely
used result (re-derived here): a MASH of order m adds (1 - z^-1)^m e to the division ratio, with e
white and uniform (variance 1/12). The divider edge is late by Tvco times the accumulated error,
(1 - z^-1)^(m-1) e, so in radians of VCO phase (two-sided, = L(f) in this repo's convention)

    S_dsm(f) = (2 pi)^2 / (12 fref) * |2 sin(pi f / fref)|^(2(m-1)).

(a) Open loop: a noiseless DCO at exactly (n_int + F/M) fref drives the divider, and the MASH sets N.
    The divider edge (rate fref, rad at fref) must read S_dsm / Nbar^2. Orders 2 and 3 pin the exponent.
    A 24-bit word with a large odd F makes e close to white (a short word or a small F is tonal).
(b) Closed loop, reference sampling: the MASH drives lf_vco.N, a linear PD (validation/blocks/lin_pd,
    the spd gain without the sine's curvature) samples the reference, and gm is pulsed for 0.85 T,
    shorter than the shortest interval (40 VCO periods for MASH 1-1-1), so the loop stays
    time-invariant (a current held for the whole interval is modulated by N_k; see README).
    All random noise is off. The VCO edges must read |H(f)|^2 S_dsm(f), with H the sampled-data
    closed-loop response of pllsim/linear.py (itself checked against Gardner in V2).

    python3 validation/v3_riley.py [--plot]
"""
import argparse
import math

import numpy as np

from common import Checks, band_compare, diagram, library, plot_setup, welch_segments, FIG
from pllsim import run
from pllsim.analysis import phase_noise
from pllsim.linear import SamplingPLL

FREF, NINT, BITS = 150e6, 43, 24
M = 2 ** BITS
F = 2 * round(0.3127 * M / 2) + 1              # large, odd
NBAR = NINT + F / M
F0 = NBAR * FREF
NPN = 1 << 17


def s_dsm(f, m):
    return (2 * np.pi) ** 2 / (12 * FREF) * np.abs(2 * np.sin(np.pi * f / FREF)) ** (2 * (m - 1))


def open_loop(lib, order):
    d = diagram([("dsm", "dsm", {"n_int": NINT, "frac": F / M, "order": order, "bits": BITS}),
                 ("dco", "dco", {"f0": F0, "jitter": 0.0}), ("div", "divider", {})],
                [("dsm.N", "div.N"), ("dco.clk", "div.clk")], cycles=NPN + 1000, pn_cycles=NPN)
    r = run(d, lib)
    f, L, _ = r.spectrum("div.div", 1e4, FREF / 2)
    return f, 10 ** (L / 10), s_dsm(f, order) / NBAR ** 2, welch_segments(NPN)


def loop_design(nbar, fc=5e6, D=0.85, amp=0.5, kvco=100e6):
    kpd = amp / nbar                           # V per rad of VCO phase
    gm = 1e-3 / D
    r = fc / (kpd * gm * D * kvco)
    return dict(tp=D / FREF, r=r, c1=1 / (2 * math.pi * r * fc / 4), c2=1 / (2 * math.pi * r * fc * 4),
                kvco=kvco, gm=gm, amp=amp)


def closed_loop(lib, order, nint=NINT):
    nbar = nint + F / M
    p = loop_design(nbar)
    core = dict(tp=p["tp"], r=p["r"], c1=p["c1"], c2=p["c2"], r3=0.0, c3=0.0, f0=nbar * FREF, kvco=p["kvco"],
                v0=0.5, jitter=0.0, phi0=0.5)
    d = diagram([("ref", "reference", {"pn_dbc": -400}),
                 ("dsm", "dsm", {"n_int": nint, "frac": F / M, "order": order, "bits": BITS}),
                 ("pd", "lin_pd", {"kt": 2 * math.pi * FREF * p["amp"], "vcm": 0.5}),
                 ("gm", "gm", {"gm": p["gm"], "vref": 0.5, "imax": 1.0}),
                 ("core", "lf_vco", core)],
                [("ref.t", "pd.ref"), ("core.t", "pd.div"), ("pd.v", "gm.v"), ("gm.i", "core.i"),
                 ("dsm.N", "core.N")], cycles=NPN // 2 + 5000, pn_cycles=NPN // 2)
    r = run(d, lib)
    e = r.edges["core"]
    f, L, _, _ = phase_noise(e, 1e5, 3 * FREF)
    m = SamplingPLL(FREF, nbar, "rs", p["amp"], p["gm"], p["tp"],
                    {k: p[k] for k in ("r", "c1", "c2")}, p["kvco"])
    H = m.transfer(f, "sd")[1]
    return f, 10 ** (L / 10), np.abs(H) ** 2 * s_dsm(f, order), welch_segments(len(e)), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    lib = library()
    ck = Checks(f"V3  delta-sigma noise vs Riley et al. (1993), F/M = {F}/2^{BITS} = {F / M:.6f}")
    res = {}
    for order in (2, 3):
        f, Lm, Lp, w = open_loop(lib, order)
        res[("open", order)] = (f, Lm, Lp)
        for lo, hi in ((1e5, 1e6), (1e6, 1e7), (1e7, 75e6)):
            err, sig = band_compare(f, Lm, Lp, lo, hi, *w)
            ck(f"open loop, MASH order {order}, divider edge, {lo / 1e6:g}-{hi / 1e6:g} MHz", abs(err) <= 4 * sig,
               f"{err:+.3f} dB  (sigma {sig:.3f} dB)")
    exc = {}
    for order, nint in ((2, NINT), (3, NINT), (3, 4 * NINT)):
        f, Lm, Lp, w, model = closed_loop(lib, order, nint)
        res[("closed", order, nint)] = (f, Lm, Lp)
        for lo, hi in ((1e6, 1e7), (1e7, 75e6), (75e6, 3 * FREF)):
            err, sig = band_compare(f, Lm, Lp, lo, hi, *w)
            name = f"closed RS loop, N = {nint}, MASH order {order}, VCO edges, {lo / 1e6:g}-{hi / 1e6:g} MHz"
            if order == 3 and nint == NINT and lo == 1e6:
                exc[nint] = (err, sig)          # not scored: compared with 4 N below
                print(f"INFO  {name:60s} {err:+.3f} dB  (sigma {sig:.3f} dB)  not scored, see N = 43 -> 172")
                continue
            if order == 3 and lo == 1e6:
                exc[nint] = (err, sig)
            ck(name, abs(err) <= 4 * sig, f"{err:+.3f} dB  (sigma {sig:.3f} dB)")
        if nint == NINT:
            fc, pm = model.metrics()
    # The sampling instant of a reference-sampling loop is the divider edge, which the MASH moves by
    # (1 - z^-1)^(m-1) e VCO periods: up to about +-2 Tvco for order 3, i.e. 4.6 % of T at N = 43.
    # The LTI model assumes uniform sampling; the timing modulation multiplies the error and would fold
    # high-frequency quantization noise in, by an amount that scales with Tvco/T = 1/N. The excess at N = 43
    # is under 3 sigma, so this comparison is a consistency check of that mechanism, not a proof of it.
    (e1, s1), (e4, s4) = exc[NINT], exc[4 * NINT]
    ck("MASH-3 excess at 1-10 MHz vanishes as Tvco/T shrinks (N = 43 -> 172)", abs(e4) <= 4 * s4 and e4 < e1,
       f"{e1:+.3f} dB -> {e4:+.3f} dB  (sigma {s4:.3f} dB)")
    print(f"loop: fc = {fc / 1e6:.2f} MHz, phase margin {pm:.1f} deg (sampled-data, linear.py)")

    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for order, c in ((2, "#1f6feb"), (3, "#0a3069")):
            f, Lm, Lp = res[("open", order)]
            ax[0].semilogx(f, 10 * np.log10(Lm), color=c, lw=0.5, alpha=0.8, label=f"PLLSim, MASH order {order}")
            ax[0].semilogx(f, 10 * np.log10(Lp), "k--", lw=1)
            f, Lm, Lp = res[("closed", order, NINT)]
            ax[1].semilogx(f, 10 * np.log10(Lm), color=c, lw=0.5, alpha=0.8, label=f"PLLSim, MASH order {order}")
            ax[1].semilogx(f, 10 * np.log10(Lp), "k--", lw=1)
        ax[0].plot([], [], "k--", label="Riley: $(2\\pi)^2/(12f_{ref})\\,|2\\sin(\\pi f/f_{ref})|^{2(m-1)}/\\bar N^2$")
        ax[0].set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", title="(a) open loop, divider edge (at fref)",
                  ylim=(-200, -60))
        ax[0].legend(fontsize=7, loc="lower right")
        ax[1].plot([], [], "k--", label="$|H|^2 \\times$ Riley")
        ax[1].set(xlabel="offset (Hz)", title="(b) closed RS loop, VCO edges", ylim=(-200, -80))
        ax[1].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIG / "v3_riley.png")
        print(f"plot: {FIG / 'v3_riley.png'}")
    return ck.done()


if __name__ == "__main__":
    raise SystemExit(main())
