"""Fractional spurs in a DTC-assisted fractional-N reference-sampling PLL (tests/cases.py: frac_diagram).

A MASH 1-1 drives the divider, and a reference-path DTC cancels the accumulated quantization error.
The DTC's INL bow (a2) leaves a periodic residual at the fractional frequency alpha*fref and its
harmonics. Two channels:
- alpha*fref = 300 kHz, inside the 1.4 MHz loop bandwidth: the spurs pass to the output;
- alpha*fref = 15 MHz, outside it: the loop attenuates them.

The prediction: the loop is linear, and the nonlinearity sits in the open-loop DTC residual
r_k = (DTC delay - ideal delay), which is computed bit-true from the DSM sequence. Its
VCO-referred phase 2 pi f0 r_k is a sampled input, so the output is |H|^2 times its spectrum,
added to the linear model's reference, VCO and sampler noise. Spur line powers are compared as
integrated power (sum of L df over the window main lobe, minus the local floor), not peak height:
- open loop: exact DFT line of 2 pi f0 r_k over whole MASH periods;
- predicted: that line times |H(f_m)|^2;
- measured: from the timestamp model's VCO edges.

    python3 tests/fracspur.py [--plot docs/fractional_spurs.png] [--pn 131072]
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cases  # noqa: E402
from crosscheck import edge_pn  # noqa: E402
from pllsim import run, only_noise  # noqa: E402
from pllsim.linear import from_diagram  # noqa: E402

NSEG = 1 << 19                     # edges per Welch segment: 12 kHz resolution at 6.45 GHz


def dtc_residual(q, p, f0):
    """DTC error (s) for the code sequence q, with the dtc block's formula, relative to the ideal delay."""
    L = 2 ** p["bits"]
    xi = p["gain"] * q + p["offset"]
    x = np.floor(xi * L) / L
    return (x + p["a2"] * x * x + p["a3"] * x ** 3 - xi) * p["fsr"]


def line_power(f, L, fm, half=4, gap=10, wide=40):
    """Integrated power (dBc) of the line at fm: sum of L df over +-half bins, minus the local floor."""
    df = f[1] - f[0]
    i = int(round(fm / df))
    lobe = L[i - half:i + half + 1].sum() * df
    side = np.concatenate((L[max(1, i - wide):i - gap], L[i + gap:i + wide]))
    floor = np.median(side) * df * (2 * half + 1)
    return 10 * math.log10(max(lobe - floor, 1e-30)), 10 * math.log10(max(floor, 1e-30))


def run_case(lib, frac, args, a2=-8.65e-3, bits=10, quiet=False):
    d, alpha, f0 = cases.frac_diagram(frac, cycles=args.pre + args.pn, pn_cycles=args.pn, seed=args.seed,
                                      a2=a2, bits=bits, pulsed=args.pulsed)
    m = from_diagram(d, lib)
    r = run(only_noise(d, lib) if quiet else d, lib)     # quiet: random noise off, the DTC residual stays
    f, Ltd, K, fv = edge_pn(r.edges["core"], NSEG)
    f, Ltd = f[1:], Ltd[1:]
    p = next(b["params"] for b in d["blocks"] if b["id"] == "dtc")
    # residual over the same window, at the same resolution, through |H|^2
    q = r.signals["dsm.qnext"][-args.pn:]
    e = 2 * math.pi * f0 * dtc_residual(q, p, f0)
    nr = int(round(NSEG * cases.FREF / fv))
    fr, pr = welch(e - e.mean(), fs=cases.FREF, window="hann", nperseg=nr, noverlap=nr // 2, detrend=False)
    H2 = np.abs(m.transfer(f)[1]) ** 2
    Ldtc = H2 * np.interp(f, fr, pr / 2)
    Llin = m.total(f, "sd")
    # exact open-loop lines over whole MASH periods (the DSM alone, run longer)
    from types import SimpleNamespace
    from pllsim import load_block_file
    dsm = load_block_file(cases.ROOT / "blocks" / "dsm.py")
    b = SimpleNamespace(**dict(dsm.params, n_int=cases.N, frac=frac, order=2, bits=16))   # phase, half: defaults
    dsm.reset(b)
    n = 4 * 65536
    qq = np.empty(n)
    for k in range(n):
        dsm.step(b)
        qq[k] = b.qacc
    ee = 2 * math.pi * f0 * dtc_residual(qq, p, f0)
    E = np.fft.rfft(ee - ee.mean()) / n
    spurs = []
    for mm in (1, 2, 3):
        fm = mm * alpha * cases.FREF
        k = int(round(fm / (cases.FREF / n)))
        open_db = 10 * math.log10(np.abs(E[k]) ** 2 + 1e-300)          # (beta/2)^2 = |two-sided line|^2
        h2 = np.abs(m.transfer(np.array([fm]))[1][0]) ** 2
        meas, floor = line_power(f, Ltd, fm)
        spurs.append((fm, open_db, open_db + 10 * math.log10(h2), meas, floor))
    return dict(f=f, Ltd=Ltd, Llin=Llin, Ldtc=Ldtc, K=K, alpha=alpha, spurs=spurs, fc=m.metrics()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pn", type=int, default=131072)
    ap.add_argument("--pre", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--controls", action="store_true", help="also run a2 = 0 at 10 and 20 bits (in band)")
    ap.add_argument("--pulsed", action="store_true", help="gm pulsed for T/10 instead of held for the whole period")
    args = ap.parse_args()
    lib = cases.library()
    runs = [("in band", 0.002, -8.65e-3, 10), ("out of band", 0.1, -8.65e-3, 10)]
    if args.controls:
        runs += [("in band, a2 = 0, 10 bits", 0.002, 0.0, 10), ("in band, a2 = 0, 20 bits", 0.002, 0.0, 20)]
    res = {}
    for label, frac, a2, bits in runs:
        R = run_case(lib, frac, args, a2, bits)
        Q = run_case(lib, frac, args, a2, bits, quiet=True)
        res[label] = (R, Q)
        print(f"\n{label}{' (gm pulsed T/10)' if args.pulsed else ' (gm held)'}: alpha*fref = {R['alpha'] * cases.FREF / 1e3:.1f} kHz, fc = {R['fc'] / 1e6:.2f} MHz, "
              f"DTC a2 = {a2}, {bits} bits, K = {R['K']} segments")
        print("   harmonic      f       open-loop  predicted | measured, noise off (floor) | measured, all noise (floor)")
        for mm, ((fm, o, pdb, meas, fl), (_, _, _, mq, flq)) in enumerate(zip(R["spurs"], Q["spurs"]), 1):
            show = lambda v, f: f"{v:7.1f} ({f:6.1f})" if v > f - 3 else f"  below ({f:6.1f})"
            print(f"   {mm}     {fm / 1e6:8.3f} MHz   {o:7.1f}   {pdb:7.1f}   |  {show(mq, flq)}            |"
                  f"  {show(meas, fl)}   dBc")
    if args.plot:
        plot(res, args.plot)


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in ("in band", "out of band") if k in res]
    fig, axs = plt.subplots(len(keys), 1, figsize=(9, 4.2 * len(keys)), sharex=True)
    for ax, k in zip(np.atleast_1d(axs), keys):
        R, Q = res[k]
        f = R["f"]
        ax.semilogx(f, 10 * np.log10(R["Llin"] + R["Ldtc"]), color="#d62728", lw=2.2, alpha=0.6,
                    label="linear model + DTC residual through |H|²")
        ax.semilogx(f, 10 * np.log10(R["Llin"]), color="k", lw=1.0, ls="--", label="linear model (noise only)")
        ax.semilogx(f, 10 * np.log10(R["Ltd"]), color="#1f77b4", lw=0.7, label="timestamp model")
        df = f[1] - f[0]
        rows = ["spur (integrated power)   measured*   predicted"]
        for mm, ((fm, o, pdb, meas, fl), (_, _, _, mq, flq)) in enumerate(zip(R["spurs"], Q["spurs"]), 1):
            i = int(round(fm / df))
            y = 10 * math.log10(max(R["Ltd"][i - 3:i + 3].max(), (R["Llin"] + R["Ldtc"])[i - 3:i + 3].max()))
            ax.plot([fm], [y + 2.5], marker="v", color="k", ms=4)
            ax.annotate(f"{mm}", (fm, y + 4), ha="center", fontsize=7)
            got = f"{mq:6.1f}" if mq > flq - 3 else " below"
            rows.append(f"{mm}: {fm / 1e6:7.3f} MHz        {got}      {pdb:6.1f} dBc")
        rows.append("* timestamp model, random noise off")
        ax.text(0.015, 0.97, "\n".join(rows), transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
                family="monospace", bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
        if k == "in band":
            ax.annotate("DTC 10-bit quantization spurs\n(out of band, filtered)", (10e6, -117), xytext=(2.2e6, -88),
                        fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.6))
        ax.axvline(R["fc"], color="0.6", lw=0.8, ls=":")
        ax.set_xlim(20e3, 75e6)
        ax.set_ylim(-175, -55)
        ax.set_ylabel("L(f) (dBc/Hz)")
        ax.set_title(f"Fractional-N reference sampling, {k}: fractional spur at "
                     f"{R['alpha'] * 150e6 / 1e3:.0f} kHz, fc = {R['fc'] / 1e6:.2f} MHz (dotted)", fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    np.atleast_1d(axs)[-1].set_xlabel("offset frequency (Hz), resolution 12 kHz")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
