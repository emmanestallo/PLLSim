"""V5. Sampler kT/C noise in the time-domain engine (sub-sampling and reference sampling) and DTC
quantization noise, against published closed forms and worked numbers.

(a) In-band sampler noise. One sampler with capacitor C and gain kpd (V per rad of VCO phase) adds
    kT/C per sample, so in band (two-sided, = L(f))

        L = kT / (C * kpd^2 * fref),      kpd = amp (sub-sampling), amp / N (reference sampling)

    (re-derived; differential samplers halve it). Vectors:
    - sub-sampling, single-ended, published: X. Gao et al., JSSC 44(12), 2009, eq. 14 is this formula,
      L = kT / (C_sam A_vco^2 fref), with no factor 1/2. Its example, C = 10 fF, fref = 55 MHz,
      A_vco = 0.4 V, is printed as -133 dBc/Hz; the equation gives -133.27 at 300 K;
    - sub-sampling, differential, second-hand: C = 5 fF, fref = 40 MHz, A_vco = 0.5 V, -133.83 dBc/Hz
      as tabulated in PLLDesigner. It is not in that paper;
    - reference sampling, differential, published: Sharma and Krishnaswamy, JSSC 54(5), 2019, eq. 4,
      L = [2kT / (C fref)] (N / (2 A_ref))^2, C = 10 pF, N = 48, A_ref = 0.5 V, fref = 50 MHz:
      -134.18 dBc/Hz. The paper's text prints -134.9, which the equation gives at N = 44.2
      (2.21 GHz / 50 MHz, the carrier its Fig. 7 is normalised to).
    PLLSim's samplers are single-ended, so the time-domain loops must read Gao's level as it is and the
    two differential ones +3.01 dB in band.
    tests/test_linear.py checks the same vectors for linear.py only; here the timestamp engine is
    run (sspd + gm + lf_vco, spd + gm + lf_vco), with every other source off, and its VCO-edge L(f)
    is compared with |H|^2 times the level.
(b) DTC quantization noise. W. Wu, "Design of DTC-assisted high performance fractional-N PLLs," IEEE
    CAS tutorial, Nov. 2024, slide 15: input-referred (2 pi Tres)^2 fref / 12, e.g. -163 dBc/Hz for
    Tres = 400 fs at 104 MHz. Two dtc blocks get the same busy code (a 24-bit MASH 1-1 error, scaled to
    the DTC range), one with 10 bits, one with 52 bits; their difference is the quantization error.

    python3 validation/v5_sampler_dtc.py [--plot]
"""
import argparse
import math

import numpy as np

from common import Checks, band_compare, diagram, library, plot_setup, welch_segments, FIG
from pllsim import run
from pllsim.analysis import phase_noise, edge_phase_noise
from pllsim.linear import from_diagram

KB = 1.380649e-23
TEMP = 300.0


def sampler_case(lib, mode, fref, N, amp, cs, fc_ratio=0.01, kvco=50e6, pn=65_536, seed=1):
    """Hold-current loop (zero at fc/4, C2 pole at 4 fc) with only the sampler's kT/C on."""
    T = 1 / fref
    kpd = amp if mode == "ss" else amp / N
    gm, fc = 1e-4, fc_ratio * fref
    r = fc / (kpd * gm * kvco)
    core = dict(tp=0.0, r=r, c1=1 / (2 * math.pi * r * fc / 4), c2=1 / (2 * math.pi * r * fc * 4), r3=0.0, c3=0.0,
                f0=N * fref, kvco=kvco, v0=0.5, jitter=0.0, phi0=0.5)
    pd = {"amp": amp, "vcm": 0.5, "cs": cs, "temp": TEMP}
    blocks = [("ref", "reference", {"pn_dbc": -400}), ("core", "lf_vco", core),
              ("gm", "gm", {"gm": gm, "vref": 0.5, "imax": 1.0})]
    if mode == "ss":
        blocks.append(("pd", "sspd", pd))
        wires = [("ref.t", "core.stop"), ("core.phi", "pd.phi")]
    else:
        blocks.append(("pd", "spd", pd))
        wires = [("ref.t", "pd.ref"), ("core.t", "pd.div")]
    wires += [("pd.v", "gm.v"), ("gm.i", "core.i")]
    d = diagram(blocks, wires, fref=fref, cycles=pn + 10_000, pn_cycles=pn, seed=seed)
    if mode == "rs":
        d["blocks"].append({"id": "dsm", "type": "dsm", "x": 0, "y": 0,
                            "params": {"n_int": N, "order": 0}})
        d["wires"].append({"src": ["dsm", "N"], "dst": ["core", "N"]})
    r = run(d, lib)
    e = r.edges["core"]
    f, L, _, _ = phase_noise(e, 1e3, fref / 2)
    m = from_diagram(d, lib)
    pred = m.contributions(f)["sampler"]
    level = KB * TEMP / (cs * kpd ** 2 * fref)
    return f, 10 ** (L / 10), pred, level, welch_segments(len(e))


def dtc_case(lib, tres=400e-15, fref=104e6, bits=10, n=65_536):
    fsr = tres * 2 ** bits
    nint, M = 60, 2 ** 24
    F = 2 * round(0.3127 * M / 2) + 1
    tv = 1 / ((nint + F / M) * fref)
    g = tv / fsr                                       # one VCO period in DTC full scales
    p = {"fsr": fsr, "gain": g, "offset": g, "a2": 0.0, "a3": 0.0}
    d = diagram([("ref", "reference", {"pn_dbc": -400}),
                 ("dsm", "dsm", {"n_int": nint, "frac": F / M, "order": 2, "bits": 24}),
                 ("dq", "dtc", dict(p, bits=bits)), ("di", "dtc", dict(p, bits=52))],
                [("ref.t", "dq.t"), ("ref.t", "di.t"), ("dsm.qnext", "dq.code"), ("dsm.qnext", "di.code")],
                fref=fref, cycles=n, pn_cycles=n)
    r = run(d, lib)
    q = r.times["dq.t_d"] - r.times["di.t_d"]
    t = np.arange(n) / fref + q
    f, L, _ = edge_phase_noise(t, 1 / fref, 1e4, fref / 2)
    return f, 10 ** (L / 10), (2 * np.pi * tres) ** 2 * fref / 12, welch_segments(n), np.std(q), tres / math.sqrt(12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    lib = library()
    ck = Checks("V5  sampler kT/C (SS and RS, time domain) and DTC quantization noise")
    res = {}
    # key, mode, name, fref, N, amp, cs, vector (dBc/Hz), its offset to single-ended (dB), seed (its own for Gao, so
    # that it is not the second-hand vector's noise sequence again; its N = 40 does not enter the level)
    cases = (("gao", "ss", "sub-sampling, Gao eq. 14 example: 10 fF, 55 MHz, 0.4 V", 55e6, 40, 0.4, 10e-15, -133.27, 0.0, 2),
             ("ss", "ss", "sub-sampling, second-hand vector: 5 fF, 40 MHz, 0.5 V", 40e6, 55, 0.5, 5e-15, -133.83, 3.0103, 1),
             ("rs", "rs", "reference sampling, Sharma eq. 4: 10 pF, N=48, 50 MHz", 50e6, 48, 0.5, 10e-12, -134.18, 3.0103, 1))
    for key, mode, name, fref, N, amp, cs, pub, to_se, seed in cases:
        f, Lm, Lp, level, w = sampler_case(lib, mode, fref, N, amp, cs, seed=seed)
        res[key] = (f, Lm, Lp, level, pub, name)
        lev_db = 10 * math.log10(level)
        ck(f"{name}: closed form single-ended = vector" + (" (diff.) + 3.01 dB" if to_se else ""),
           abs(lev_db - (pub + to_se)) < 0.05, f"{lev_db:.2f} vs {pub + to_se:.2f} dBc/Hz")
        if key == "gao":
            ck(f"{name}: within 0.5 dB of the printed -133", abs(lev_db + 133) <= 0.5, f"{lev_db:.2f} dBc/Hz")
        lo, hi = 1e3 * 10, fref * 0.01 / 4                  # in band: below fc/4
        err, sig = band_compare(f, Lm, Lp, lo, hi, *w)
        inb = 10 * math.log10(Lm[(f >= lo) & (f < hi)].mean())
        ck(f"{name}: timestamp engine in band ({lo / 1e3:g}-{hi / 1e3:g} kHz)", abs(err) <= 4 * sig,
           f"{inb:.2f} dBc/Hz, {err:+.3f} dB vs |H|^2 level (sigma {sig:.3f})")
        err, sig = band_compare(f, Lm, Lp, hi, fref / 2, *w)
        ck(f"{name}: timestamp engine out of band (to fref/2)", abs(err) <= 4 * sig, f"{err:+.3f} dB (sigma {sig:.3f})")

    f, Lq, Lqp, w, sq, sqp = dtc_case(lib)
    res["dtc"] = (f, Lq, Lqp)
    ck("DTC quantization error rms = Tres / sqrt(12)", abs(sq / sqp - 1) < 0.01, f"{sq * 1e15:.1f} fs vs {sqp * 1e15:.1f} fs")
    err, sig = band_compare(f, Lq, np.full(f.shape, Lqp), 1e4, 52e6, *w)
    ck(f"DTC QN, Tres 400 fs at 104 MHz: Wu (2 pi Tres)^2 fref/12 = {10 * math.log10(Lqp):.1f} dBc/Hz",
       abs(err) <= 4 * sig and abs(10 * math.log10(Lqp) - (-163)) < 0.5, f"{err:+.3f} dB (sigma {sig:.3f}); slide: -163")

    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
        for i, mode in enumerate(("ss", "rs")):
            f, Lm, Lp, level, pub, name = res[mode]
            ax[i].semilogx(f, 10 * np.log10(Lm), color="#1f6feb", lw=0.5, label="PLLSim timestamp engine")
            ax[i].semilogx(f, 10 * np.log10(Lp), "k--", lw=1, label="$|H|^2\\,kT/(C k_{pd}^2 f_{ref})$")
            ax[i].axhline(pub + 3.0103, color="#cf222e", lw=0.8, ls=":", label=("second-hand:" if mode == "ss" else "Sharma eq. 4:") + f" {pub} (diff.) + 3 dB")
            ax[i].set(xlabel="offset (Hz)", ylabel="L(f) (dBc/Hz)" if i == 0 else None,
                      title=("(a) sub-sampling" if mode == "ss" else "(b) reference sampling") + ": sampler only",
                      ylim=(10 * math.log10(level) - 30, 10 * math.log10(level) + 8))
            ax[i].legend(fontsize=7, loc="lower left")
        f, Lq, Lqp = res["dtc"]
        ax[2].semilogx(f, 10 * np.log10(Lq), color="#1f6feb", lw=0.5, label="PLLSim dtc block, 10 b, 400 fs")
        ax[2].axhline(10 * math.log10(Lqp), color="k", ls="--", lw=1, label="Wu: $(2\\pi T_{res})^2 f_{ref}/12$")
        ax[2].set(xlabel="offset (Hz)", title="(c) DTC quantization noise at 104 MHz", ylim=(-180, -150))
        ax[2].legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(FIG / "v5_sampler_dtc.png")
        print(f"plot: {FIG / 'v5_sampler_dtc.png'}")
    return ck.done()


if __name__ == "__main__":
    raise SystemExit(main())
