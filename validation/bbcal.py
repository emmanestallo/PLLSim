"""Marker-only calibration shared by the bang-bang checks V9 and V10 (the same rule as V8, run 2).

For each (beta, sigma_w) on a grid, the coloured PD-input noise h / f^gamma is fitted to the 10 k and
100 kHz markers and the DCO jitter to the 10 MHz marker (three passes). A grid point counts only if it
meets the 10 MHz marker and the two in-band markers within 0.5 dB; of those, the one closest at 1 MHz is
taken.
The BBPD input sigma is not published and the markers do not fix it, so two corners are kept:
  A  sigma_w = sig_a (a published white floor if there is one, else 0)
  B  the largest sigma_w on the grid whose best 1 MHz fit is within 0.5 dB of the best 1 MHz fit of any
     sigma_w (the white-limited end; V8 showed no grid point meets 1 MHz exactly).
`run_markers(p) -> markers` is the caller's simulation of the clean loop (ideal DTC).
"""
from multiprocessing import Pool

import numpy as np


def _fit(args):
    run_markers, mk_t, beta, sig = args
    p = dict(sig=sig, h=4.6e-31, gamma=0.47, jit=1.0e-15, beta=beta)
    for _ in range(3):
        mk = run_markers(p)
        e = [t - m for t, m in zip(mk_t, mk)]
        dg = (e[0] - e[1]) / 10
        p = dict(p, gamma=min(max(p["gamma"] + dg, 0.0), 3.0), h=p["h"] * 10 ** (e[1] / 10) * 1e5 ** dg,
                 jit=p["jit"] * 10 ** (e[3] / 20))
    return p, run_markers(p)


def calibrate(run_markers, mk_t, sig_a, sig_b, betas, procs=13):
    args = [(run_markers, mk_t, b, s) for s in [sig_a] + list(sig_b) for b in betas]
    with Pool(procs) as pool:
        fits = pool.map(_fit, args)
    best, table = {}, []
    for (_, _, b, s), (p, mk) in zip(args, fits):
        e = [t - m for t, m in zip(mk_t, mk)]
        ok = abs(e[3]) <= 0.5 and abs(e[0]) <= 0.5 and abs(e[1]) <= 0.5   # oscillator and in-band fitted
        table.append((s, b, p, e, ok))
        print(f"  sigma_w {s * 1e15:4.0f} fs beta {b:7.3f}: h {p['h']:.3g} gamma {p['gamma']:.3f} jit "
              f"{p['jit'] * 1e15:.3f} fs -> err " + " ".join(f"{x:+.2f}" for x in e) + ("" if ok else "  (10 MHz missed)"))
        if ok and (s not in best or abs(e[2]) < abs(best[s][2][2])):
            best[s] = (p, mk, e)
    if not best:
        raise RuntimeError("no grid point meets the oscillator and in-band markers")
    sa = sig_a if sig_a in best else min(best)        # no fit at sig_a: the least white noise that fits
    if sa != sig_a:
        print(f"  corner A: no qualifying fit at sigma_w {sig_a * 1e15:.0f} fs; using {sa * 1e15:.0f} fs")
    out = {"A": best[sa][:2]}
    floor = min(abs(v[2][2]) for v in best.values())
    admitted = [s for s in best if abs(best[s][2][2]) <= floor + 0.5]
    out["B"] = best[max(admitted)][:2]
    return out, table
