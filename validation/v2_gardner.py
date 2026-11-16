"""V2. Sampled-loop dynamics of lf_vco against Gardner's charge-pump PLL analysis (RS and SS modes).

Reference: F. M. Gardner, "Charge-pump phase-lock loops," IEEE Trans. Commun., vol. COM-28,
no. 11, pp. 1849-1858, Nov. 1980. His sampled model: each comparison delivers a charge
proportional to the phase error, as an impulse at the sampling instant, into a series R-C1 filter
(no C2). The VCO then advances by kvco*(R*Q + Q*T/C1) in the next period and by kvco*Q*T/C1 in
every period after it. Re-derived here in the z-domain, with phi the error in VCO radians:

    a = 2 pi kvco gm kpd tp R,   b = 2 pi kvco gm kpd tp T / C1      (charge Q = gm kpd tp phi)
    characteristic polynomial   z^2 + (a + b - 2) z + (1 - a)
    stable  <=>  2a + b < 4  (and a < 2),  i.e.  K < 4 / (T (2 tau2 + T))  with K = b/T^2, tau2 = R C1,

which is Gardner's limit wn^2 < wi^2 / (pi (pi + wi tau2)) (wi = 2 pi fref, wn^2 = K).
kpd is amp/N V per VCO radian for reference sampling (spd) and amp for sub-sampling (sspd).

A pulse of width tp delivers its charge over tp, so in its own period the C1 part sees T - tp/2
instead of T. That adds e = tp/(2T):  z^2 + (a + b - b e - 2) z + (1 - a + b e). Both the exact
(with e) and Gardner's impulse form are shown; tp = T/100 here.

The simulation: noise off, reference phase step of 1e-3 VCO period at cycle K0 (tests/blocks/ref_step).
The step is 1e-4 VCO period (1e-5 for the unstable points, whose error grows 100x inside the fit).
The residual against the linear recurrence scales with the step, so it is large-signal physics, not
a model error: linearly in reference sampling (the sampling instant, the N-th VCO edge, moves with
the error, so the C1 ramp integrates over a slightly different interval) and quadratically in
sub-sampling (the curvature of the sine PD, which sees the VCO phase itself, with no division by N).
At tau2 = T, K = 0.95 Kc the max residual over 60 cycles is 7e-5 (RS) and 9e-5 (SS) of the step for a
1e-3 VCO-period step, 7e-6 and 9e-7 for 1e-4. The error obeys the homogeneous recurrence x[k+1] = -c1 x[k] - c0 x[k-1]; c1 and c0
are fitted by least squares from the timestamp model's error sequence and compared with the
prediction. Points above the limit must grow, points below it must decay.

    python3 validation/v2_gardner.py [--plot]
"""
import argparse
import math

import numpy as np

from common import Checks, diagram, library, plot_setup, FIG
from pllsim import run
from pllsim.linear import from_diagram

FREF, N = 150e6, 43
T, F0 = 1 / FREF, N * FREF
K0, AFTER = 50, 300
KVCO, C1 = 100e6, 100e-12
AMP = {"rs": 0.5, "ss": 0.3}
TP = T / 100


def build(mode, tau2_T, K_over_crit, tp=TP, step=1e-4):
    """Diagram for one point: series R-C1 (no C2), pulse tp, loop gain K = K_over_crit * Gardner's limit."""
    kpd = AMP[mode] / N if mode == "rs" else AMP[mode]
    tau2 = tau2_T * T
    Kcrit = 4 / (T * (2 * tau2 + T))
    K = K_over_crit * Kcrit
    gm = K * T * C1 / (2 * math.pi * KVCO * kpd * tp)           # so that b = K T^2
    a = 2 * math.pi * KVCO * gm * kpd * tp * (tau2 / C1)
    b = 2 * math.pi * KVCO * gm * kpd * tp * T / C1
    delta = step / F0
    core = dict(tp=tp, r=tau2 / C1, c1=C1, c2=0.0, f0=F0, kvco=KVCO, v0=0.5, jitter=0.0, phi0=0.5)
    blocks = [("ref", "ref_step", {"delta": delta, "k0": K0}), ("core", "lf_vco", core),
              ("gm", "gm", {"gm": gm, "vref": 0.5, "imax": 1e3})]
    if mode == "rs":
        blocks.append(("pd", "spd", {"amp": AMP[mode], "vcm": 0.5, "cs": 0.0}))
        wires = [("ref.t", "pd.ref"), ("core.t", "pd.div")]
    else:
        blocks.append(("pd", "sspd", {"amp": AMP[mode], "vcm": 0.5, "cs": 0.0}))
        wires = [("ref.t", "core.stop"), ("core.phi", "pd.phi")]
    wires += [("pd.v", "gm.v"), ("gm.i", "core.i")]
    n = K0 + AFTER
    return diagram(blocks, wires, cycles=n, pn_cycles=n), a, b, delta


def error_sequence(mode, r, delta):
    if mode == "rs":
        return (r.times["ref.t"] - r.times["core.t"])[K0:] / delta
    return (r.signals["core.phi"][K0:] - 0.5) / (F0 * delta)


def fit(x, lo=1e-3, hi=1e2, nmax=150):
    """Least-squares c1, c0 of x[k+1] = -c1 x[k] - c0 x[k-1], rows weighted to equal relative error.

    Only the rows from k = 2 on whose samples stay between lo and hi times the step are used (from
    the start up to the first one outside): below lo the sequence is at float rounding (about 1e-7
    of the step), above hi an unstable loop leaves the PD's linear range.
    """
    rows = []
    for k in range(2, min(len(x) - 1, nmax)):
        m = max(abs(x[k]), abs(x[k - 1]))
        if m < lo or max(m, abs(x[k + 1])) > hi:
            break
        rows.append(k)
    k = np.array(rows)
    A = np.column_stack((-x[k], -x[k - 1]))
    s = np.max(np.abs(A), axis=1)
    return np.linalg.lstsq(A / s[:, None], x[k + 1] / s, rcond=None)[0]


def radius(c1, c0):
    return float(np.max(np.abs(np.roots([1, c1, c0]))))


def linear_step(m, n, nfft=1 << 14):
    f = np.arange(nfft) * FREF / nfft
    S = np.zeros(nfft, complex)
    S[1:] = 1 / (1 + m.loop_sd(f[1:]))
    return np.cumsum(np.fft.ifft(S).real)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a_ = ap.parse_args()
    lib = library()
    ck = Checks("V2  sampled-loop dynamics vs Gardner (1980), reference sampling and sub-sampling")
    print(f"{'case':26s} {'a':>7s} {'b':>7s} | {'c1 sim':>9s} {'c1 exact':>9s} {'c1 Gard.':>9s} | "
          f"{'c0 sim':>9s} {'c0 exact':>9s} {'c0 Gard.':>9s} | {'|z| sim':>7s} {'|z| exact':>8s}  lin.py |z|")
    rows = []
    for mode in ("rs", "ss"):
        for tau2_T in (0.1, 1.0, 5.0):
            for kr in (0.3, 0.8, 0.95, 1.05):
                d, a, b, delta = build(mode, tau2_T, kr, step=1e-4 if kr < 1 else 1e-5)
                r = run(d, lib)
                x = error_sequence(mode, r, delta)
                c1s, c0s = fit(x)
                e = TP / (2 * T)
                c1x, c0x = a + b - b * e - 2, 1 - a + b * e
                c1g, c0g = a + b - 2, 1 - a
                zs, zx = radius(c1s, c0s), radius(c1x, c0x)
                ml = from_diagram(d, lib)
                zl = radius(*fit(linear_step(ml, AFTER))) if kr < 1 else float("nan")   # FFT step: stable loops only
                tag = f"{mode} tau2={tau2_T:g}T K={kr:g}Kc"
                print(f"{tag:26s} {a:7.4f} {b:7.4f} | {c1s:9.5f} {c1x:9.5f} {c1g:9.5f} | "
                      f"{c0s:9.5f} {c0x:9.5f} {c0g:9.5f} | {zs:7.4f} {zx:8.4f}  {zl:.4f}")
                good = abs(c1s - c1x) < 1e-4 and abs(c0s - c0x) < 1e-4 and (kr > 1 or abs(zl - zx) < 1e-3)
                grow = np.max(np.abs(x[30:40])) > np.max(np.abs(x[2:12]))
                good &= (grow == (kr > 1))
                rows.append((mode, tau2_T, kr, a, b, zs, zx, zl, good, x))
                ck.ok &= good
    n_ok = sum(r[8] for r in rows)
    ck(f"{len(rows)} points: fitted c1, c0 within 1e-4 of the exact recurrence", n_ok == len(rows), f"{n_ok}/{len(rows)}")
    ck("every point above Gardner's limit grows, every point below decays",
       all((np.max(np.abs(r[9][30:40])) > np.max(np.abs(r[9][2:12]))) == (r[2] > 1) for r in rows))

    if a_.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
        wt = np.geomspace(0.3, 60, 200)                          # wi tau2
        wi = 2 * math.pi * FREF
        ax[0].loglog(wt, np.sqrt(wi ** 2 / (math.pi * (math.pi + wt))) / wi, "k-", lw=1.2,
                     label="Gardner limit  $\\omega_n^2=\\omega_i^2/(\\pi(\\pi+\\omega_i\\tau_2))$")
        for mode, mk in (("rs", "o"), ("ss", "s")):
            for (mo, t2, kr, a, b, zs, zx, zl, good, x) in rows:
                if mo != mode:
                    continue
                K = b / T ** 2
                ax[0].loglog(wi * t2 * T, math.sqrt(K) / wi, mk, ms=6 if mode == "rs" else 4,
                             mfc=("#1f6feb" if zs < 1 else "white"), mec="#cf222e" if zs >= 1 else "#1f6feb",
                             label=None)
        ax[0].plot([], [], "o", color="#1f6feb", label="PLLSim decays (RS o, SS □)")
        ax[0].plot([], [], "o", mfc="white", mec="#cf222e", label="PLLSim grows")
        ax[0].set(xlabel="$\\omega_i\\tau_2$", ylabel="$\\omega_n/\\omega_i$", title="(a) stability boundary")
        ax[0].legend(fontsize=7)
        zx_ = [r[6] for r in rows]
        ax[1].plot(zx_, [r[5] for r in rows], "o", color="#1f6feb", ms=5, label="timestamp model")
        ax[1].plot(zx_, [r[7] for r in rows], "x", color="#0a3069", ms=6, label="linear.py (stable points)")
        ax[1].plot([0, 1.2], [0, 1.2], "k--", lw=0.8)
        ax[1].axvline(1, color="#cf222e", lw=0.6)
        ax[1].set(xlabel="pole radius, closed form", ylabel="pole radius, model", title="(b) dominant pole |z|")
        ax[1].legend(fontsize=7)
        cols = ["#9ecbff", "#58a6ff", "#1f6feb", "#cf222e"]
        for c, (mo, t2, kr, a, b, zs, zx, zl, good, x) in zip(cols, [r for r in rows if r[0] == "rs" and r[1] == 1.0]):
            k = np.arange(60)
            ax[2].semilogy(k, np.abs(x[:60]) + 1e-12, color=c, lw=1, label=f"K = {kr:g} K$_c$")
            ax[2].semilogy(k, 2 * zx ** k, "--", color=c, lw=0.7)
        ax[2].set(xlabel="cycles after the step", ylabel="|error| / step", ylim=(1e-8, 1e4),
                  title="(c) RS, $\\tau_2$ = T: |error|, dashed $2|z|^k$")
        ax[2].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "v2_gardner.png")
        print(f"plot: {FIG / 'v2_gardner.png'}")
    return ck.done()


if __name__ == "__main__":
    raise SystemExit(main())
