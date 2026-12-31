"""Noise cross-check: the sampling-PLL timestamp model vs the linear phase-domain models.

Each case (tests/cases.py) runs once per noise source with the others off: the reference floor,
the VCO's white FM, and the sampler's kT/C. Two comparisons are made.

A. At the sampling instants (1M cycles). The VCO phase at t = kT is taken every cycle and its
   density compared with the sampled-data prediction (SamplingPLL.sampled_contributions). The
   long record makes this a tight test of the noise transfer through the sampled loop.
B. At the VCO output (the last pn_cycles cycles). L(f) is estimated from the VCO edge times with
   the same steps as pllsim.analysis.phase_noise (Hann Welch, L = one-sided PSD / 2, with more
   segments) and compared up to 3 fref with the sampled-data (SD) and continuous-time (CT)
   models. Above fref/2 this checks VCO-noise folding and the current-pulse shape. Measuring at
   the VCO edges samples the phase at f_vco, so the free-running VCO noise near multiples of
   f_vco aliases back; this is added to the prediction (it is under 0.05 dB below 400 MHz).

Both use log-spaced groups (10 per decade, power average). For each group, z = error / sigma,
where sigma = 4.34 dB * pllsim.band_scatter is the estimator scatter of the group's power: K Hann
segments at 50 % overlap, no zero padding, the correlation between bins, and each bin weighted by
its predicted density (the group error is a ratio of sums over the bins). A comparison passes
when every |z| <= 4. Groups within 3 bins of n*fref, or more than 50 dB below the source's
peak, are left out.

    python3 tests/crosscheck.py [--quick] [--plots DIR] [--skip-a] [--skip-b]
"""
import argparse
import math
import sys
from pathlib import Path
import time

import numpy as np
from scipy.signal import welch, detrend

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cases  # noqa: E402
from pllsim import band_scatter, run, only_noise
from pllsim.linear import from_diagram

SOURCES = {"reference": ("ref", "pn_dbc"), "vco": ("core", "jitter"), "sampler": ("pd", "cs")}
DB = 10 / math.log(10)


def edge_pn(edges, nperseg):
    """Same estimator as analysis.phase_noise with a chosen segment length -> f, L, K, f_vco."""
    t = np.asarray(edges, float)
    t = t - t[0]
    k = np.arange(len(t))
    tnom = np.polyfit(k, t, 1)[0]
    fs = 1 / tnom
    phi = detrend(2 * np.pi * fs * (t - k * tnom), type="linear")
    f, psd = welch(phi, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2,
                   detrend=False, return_onesided=True, scaling="density")
    K = (len(phi) - nperseg) // (nperseg // 2) + 1
    return f, psd / 2, K, fs


def groups(f, meas, pred, K, nperseg, fref, band, extra=None):
    """Rows (f, error dB, z, extra error dB) over log-spaced groups inside band. K segments of nperseg, unpadded."""
    res = f[1] - f[0]
    keep = (f >= band[0]) & (f <= band[1])
    nn = np.round(f / fref)
    keep &= ~((np.abs(f - nn * fref) < 3 * res) & (nn >= 1))
    keep &= pred > pred[keep].max() * 1e-5
    edges = 10 ** (np.arange(math.floor(10 * math.log10(band[0])), math.ceil(10 * math.log10(band[1])) + 1) / 10)
    idx = np.digitize(f, edges)
    rows = []
    for g in np.unique(idx[keep]):
        m = keep & (idx == g)
        err = DB * math.log(meas[m].mean() / pred[m].mean())
        i = np.flatnonzero(m)
        p = np.where(m, pred, 0.0)[i[0]:i[-1] + 1]          # a bin left out inside the group counts as 0
        sig = DB * band_scatter(p, nperseg, nperseg, K)
        ex = DB * math.log(meas[m].mean() / extra[m].mean()) if extra is not None else float("nan")
        rows.append((f[m].mean(), err, err / sig, ex))
    return np.array(rows)


def tier_a(lib, mode, wide, pulsed, args, seed):
    """VCO phase at kT, every cycle, vs the sampled-data prediction."""
    d0 = cases.with_probes(cases.diagram(mode, wide, pulsed, cycles=args.na, pn_cycles=1, seed=seed + 100))
    m = from_diagram(d0, lib)
    out = {}
    for src, key in SOURCES.items():
        r = run(only_noise(d0, lib, keep=key), lib)
        if mode == "ss":         # phase at the reference edge, minus f0 times the edge's offset from kT
            x = (r.signals["core.phi"] - 0.5) - cases.F0 * r.signals["pref.x"]
        else:                    # the divider edge is a VCO edge: phase at kT = -f0 * (t_div - kT)
            x = -cases.F0 * r.signals["pcore.x"]
        x = 2 * np.pi * x[args.pre:]
        nps = 1 << 14
        f, p = welch(x, fs=cases.FREF, window="hann", nperseg=nps, noverlap=nps // 2, detrend="linear")
        f, p = f[3:-1], p[3:-1] / 2
        K = (len(x) - nps) // (nps // 2) + 1
        pred = m.sampled_contributions(f)[src]
        out[src] = groups(f, p, pred, K, nps, cases.FREF, (f[0], f[-1]))
    return out


def tier_b(lib, mode, wide, pulsed, args, seed):
    """VCO-edge phase noise vs SD and CT predictions up to 3 fref."""
    d0 = cases.diagram(mode, wide, pulsed, cycles=args.pre + args.pn, pn_cycles=args.pn, seed=seed)
    m = from_diagram(d0, lib)
    fc, pm = m.metrics()
    band = (max(fc / 30, 10 * cases.F0 / args.nperseg), 3 * cases.FREF)
    out, curves = {}, {}
    for src, key in SOURCES.items():
        r = run(only_noise(d0, lib, keep=key), lib)
        f, Ltd, K, fv = edge_pn(r.edges["core"], args.nperseg)
        f, Ltd = f[1:], Ltd[1:]
        Lsd, Lct = m.contributions(f, "sd")[src], m.contributions(f, "ct")[src]
        if src == "vco":          # the edges sample the phase at f_vco: add the aliased free-running noise
            alias = m.vco_level() * ((np.pi / fv) ** 2 / np.sin(np.pi * f / fv) ** 2 - 1 / f ** 2)
            Lsd, Lct = Lsd + alias, Lct + alias
        out[src] = groups(f, Ltd, Lsd, K, args.nperseg, cases.FREF, band, extra=Lct)
        jit = lambda L: math.sqrt(2 * np.trapezoid(L[(f >= band[0]) & (f <= band[1])],
                                                   f[(f >= band[0]) & (f <= band[1])])) / (2 * math.pi * fv)
        out[src + "_jit"] = (jit(Ltd), jit(Lsd), jit(Lct))
        curves[src] = (f, Ltd, Lsd, Lct)
    return fc, pm, K, band, out, curves


def plot_case(folder, title, fc, pm, curves, band):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    cols = {"reference": "#1f77b4", "vco": "#d62728", "sampler": "#2ca02c"}
    for src, (f, Ltd, Lsd, Lct) in curves.items():
        ax.semilogx(f, 10 * np.log10(Ltd), color=cols[src], alpha=0.25, lw=0.6)
        ax.semilogx(f, 10 * np.log10(Lsd), color=cols[src], lw=1.6, label=f"{src}: sampled-data")
        ax.semilogx(f, 10 * np.log10(Lct), color="k", lw=0.9, ls="--", alpha=0.7,
                    label="continuous-time" if src == "reference" else None)
    ax.set_xlim(band[0], band[1])
    pk = max(10 * np.log10(c[2][(c[0] > band[0]) & (c[0] < band[1])]).max() for c in curves.values())
    ax.set_ylim(pk - 90, pk + 5)
    ax.set_xlabel("offset frequency (Hz)")
    ax.set_ylabel("L(f) at the VCO output (dBc/Hz)")
    ax.set_title(f"{title}: fc = {fc / 1e6:.2f} MHz, PM = {pm:.1f}°   (light: timestamp model)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{folder}/{title}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one case only")
    ap.add_argument("--na", type=int, default=1_000_000, help="cycles for comparison A")
    ap.add_argument("--pn", type=int, default=65536, help="edge window for comparison B")
    ap.add_argument("--pre", type=int, default=20000)
    ap.add_argument("--nperseg", type=int, default=1 << 17)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plots", default=None)
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    args = ap.parse_args()
    if args.plots:
        import os
        os.makedirs(args.plots, exist_ok=True)
    lib = cases.library()
    todo = [("ss", True, True)] if args.quick else [
        (mo, w, p) for mo in ("ss", "rs") for w in (False, True) for p in (False, True)]
    allok = True
    fs = lambda x: x * 1e15
    for i, (mo, w, p) in enumerate(todo):
        name = cases.name(mo, w, p)
        seed = args.seed + i          # a separate noise realization per case
        if not args.skip_a:
            t0 = time.time()
            A = tier_a(lib, mo, w, p, args, seed)
            print(f"\n{name}  A: VCO phase at kT vs sampled-data, {args.na} cycles ({time.time() - t0:.0f} s)")
            for src, rows in A.items():
                ok = np.max(np.abs(rows[:, 2])) <= 4
                allok &= ok
                print(f"    {src:9s} max|z| {np.max(np.abs(rows[:, 2])):4.1f}  mean z {rows[:, 2].mean():+5.2f}"
                      f"  max|err| {np.max(np.abs(rows[:, 1])):.2f} dB  mean err {rows[:, 1].mean():+.3f} dB"
                      f"  {'ok' if ok else 'BAD'}")
        if not args.skip_b:
            t0 = time.time()
            fc, pm, K, band, B, curves = tier_b(lib, mo, w, p, args, seed)
            print(f"{name}  B: VCO-edge L(f), {band[0] / 1e6:.2f}-{band[1] / 1e6:.0f} MHz, K = {K}, "
                  f"fc {fc / 1e6:.2f} MHz, PM {pm:.1f} deg ({time.time() - t0:.0f} s)")
            for src in SOURCES:
                rows = B[src]
                ok = np.max(np.abs(rows[:, 2])) <= 4
                allok &= ok
                jt, js, jc = B[src + "_jit"]
                print(f"    {src:9s} SD: max|z| {np.max(np.abs(rows[:, 2])):4.1f}  mean z {rows[:, 2].mean():+5.2f}"
                      f"  max|err| {np.max(np.abs(rows[:, 1])):.2f} dB  {'ok ' if ok else 'BAD'} |"
                      f" CT max|err| {np.max(np.abs(rows[:, 3])):5.2f} dB |"
                      f" jitter fs: td {fs(jt):6.2f} SD {fs(js):6.2f} CT {fs(jc):6.2f}")
            if args.plots:
                plot_case(args.plots, name, fc, pm, curves, band)
    print("\nevery comparison with the sampled-data model is within the estimator scatter (|z| <= 4)"
          if allok else "\nSOME COMPARISONS FAILED")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
