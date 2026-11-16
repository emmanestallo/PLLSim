"""V1. Noise generation and the phase-noise estimator against closed forms (units, 2 pi, one/two-sided).

Every other validation reads its result through pllsim.analysis, so this one runs first.

(a) Free-running oscillator, white FM. A DCO with period jitter sigma per cycle drives the divider
    open loop. The phase is a random walk, and its edge-sampled density (two-sided, rad^2/Hz) is

        L(f) = (2 pi)^2 f0 sigma^2 / (4 sin^2(pi f / f0))  ->  f0^3 sigma^2 / f^2   for f << f0,

    the far-from-carrier limit of the Lorentzian of Demir, Mehrotra and Roychowdhury, IEEE TCAS-I
    47(5), 2000, with c = sigma^2 f0 (re-derived here). At the divider edge (rate fref) it is the
    same random walk with N sigma^2 per step: (2 pi)^2 fref N sigma^2 / (4 sin^2(pi f/fref)) in rad
    at fref, which is 20 log10 N below the oscillator in band.
(b) Reference floor. pn_dbc = -150 must read -150 dBc/Hz from 0 to fref/2, and the edge jitter
    must be sqrt(2 * L * fref/2) / (2 pi fref).
(c) A phase tone of amp rad gives spurs at 20 log10(amp/2) dBc. README rule: dBc = peak (dBc/Hz)
    + 10 log10(1.5 * fs / nperseg) (Hann equivalent noise bandwidth).

    python3 validation/v1_conventions.py [--plot]
"""
import argparse
import math

import numpy as np

from common import Checks, band_compare, diagram, library, plot_setup, welch_segments, FIG
from pllsim import run
from pllsim.analysis import phase_noise, edge_phase_noise

FREF, N = 150e6, 43
F0 = N * FREF
SIG = 2e-15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    lib = library()
    ck = Checks("V1  noise generation and estimator conventions")

    # (a) free-running DCO -> divider (code input unconnected = 0, so f = f0 = N fref exactly)
    d = diagram([("dco", "dco", {"f0": F0, "jitter": SIG}), ("div", "divider", {})],
                [("dco.clk", "div.clk")], cycles=60_000, pn_cycles=50_000)
    r = run(d, lib)
    e = r.edges["div"]
    f, L, jit, fs = phase_noise(e, 1e5, 1e9)
    K, _ = welch_segments(len(e))
    Lpred = (2 * np.pi) ** 2 * F0 * SIG ** 2 / (4 * np.sin(np.pi * f / F0) ** 2)
    for lo, hi in ((1e5, 1e6), (1e6, 1e7), (1e7, 1e8), (1e8, 1e9)):
        err, sig = band_compare(f, 10 ** (L / 10), Lpred, lo, hi, K)
        ck(f"oscillator edges, white FM, {lo:.0e}-{hi:.0e} Hz", abs(err) <= 4 * sig,
           f"{err:+.3f} dB  (sigma {sig:.3f} dB)")
    fj, _, jit_m, _ = phase_noise(e, 1e6, 1e8)
    jit_p = math.sqrt(2 * F0 ** 3 * SIG ** 2 * (1 / 1e6 - 1 / 1e8)) / (2 * math.pi * F0)
    ck("oscillator jitter 1-100 MHz vs sqrt(2 int f0^3 s^2/f^2)/(2 pi f0)",
       abs(jit_m / jit_p - 1) < 0.05, f"{jit_m * 1e15:.2f} fs vs {jit_p * 1e15:.2f} fs")
    fd, Ld, _ = r.spectrum("div.div", 1e5, FREF / 2)
    Kd, _ = welch_segments(len(r.times["div.div"]))
    Ldp = (2 * np.pi) ** 2 * FREF * N * SIG ** 2 / (4 * np.sin(np.pi * fd / FREF) ** 2)
    err, sig = band_compare(fd, 10 ** (Ld / 10), Ldp, 1e5, FREF / 2, Kd)
    ck("divider edge (rate fref), 0.1-75 MHz", abs(err) <= 4 * sig, f"{err:+.3f} dB  (sigma {sig:.3f} dB)")
    off = 10 * math.log10(np.interp(1e6, f, 10 ** (L / 10)) / np.interp(1e6, fd, 10 ** (Ld / 10)))
    ck("divider reads 20 log10 N below the oscillator at 1 MHz", abs(off - 20 * math.log10(N)) < 1.5,
       f"{off:.2f} dB vs {20 * math.log10(N):.2f} dB (single bins)")

    # (b) reference floor
    d = diagram([("ref", "reference", {"pn_dbc": -150.0})], [], cycles=50_000, pn_cycles=50_000)
    r2 = run(d, lib)
    fr, Lr, jr = r2.spectrum("ref.t")
    Kr, _ = welch_segments(len(r2.times["ref.t"]))
    err, sig = band_compare(fr, 10 ** (Lr / 10), np.full(fr.shape, 1e-15), 1e5, FREF / 2, Kr)
    ck("reference floor -150 dBc/Hz, 0.1-75 MHz", abs(err) <= 4 * sig, f"{err:+.3f} dB  (sigma {sig:.3f} dB)")
    jp = math.sqrt(2 * 1e-15 * (fr[-1] - fr[0])) / (2 * math.pi * FREF)
    ck("reference jitter vs sqrt(2 L B)/(2 pi fref)", abs(jr / jp - 1) < 0.03, f"{jr * 1e15:.1f} fs vs {jp * 1e15:.1f} fs")

    # (c) phase tone and the dBc/Hz -> dBc rule
    n = 50_000
    K3, seg = welch_segments(n)
    nfft = 1 << (seg - 1).bit_length()
    fm = round(5e6 / (FREF / nfft)) * FREF / nfft        # on an FFT bin
    amp = 1e-3
    d = diagram([("ref", "ref_pm", {"amp": amp, "fm": fm})], [], cycles=n, pn_cycles=n)
    r3 = run(d, lib)
    ft, Lt, _ = edge_phase_noise(r3.times["ref.t"], 1 / FREF)
    pk = Lt[np.argmin(abs(ft - fm))]
    dbc = pk + 10 * math.log10(1.5 * FREF / seg)
    ck("tone 1 mrad: peak + 10 log10(1.5 fs/nperseg) = 20 log10(amp/2)", abs(dbc - 20 * math.log10(amp / 2)) < 0.05,
       f"{dbc:.3f} dBc vs {20 * math.log10(amp / 2):.3f} dBc")

    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].semilogx(f, L, color="#1f6feb", lw=0.6, label="PLLSim: DCO edges")
        ax[0].semilogx(f, 10 * np.log10(Lpred), "k--", lw=1, label="closed form")
        ax[0].semilogx(fd, Ld, color="#79c0ff", lw=0.6, label="PLLSim: divider edge")
        ax[0].semilogx(fd, 10 * np.log10(Ldp), "k:", lw=1)
        ax[0].set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)", title="(a) white FM, 2 fs per cycle")
        ax[0].legend(fontsize=7)
        ax[1].semilogx(fr, Lr, color="#1f6feb", lw=0.6, label="PLLSim: reference")
        ax[1].axhline(-150, color="k", ls="--", lw=1, label="set: -150 dBc/Hz")
        ax[1].set(xlabel="offset (Hz)", ylim=(-165, -135), title="(b) reference floor")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "v1_conventions.png")
        print(f"plot: {FIG / 'v1_conventions.png'}")
    return ck.done()


if __name__ == "__main__":
    raise SystemExit(main())
