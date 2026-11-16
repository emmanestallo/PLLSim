"""V4. First-order bang-bang PLL timing jitter against Tertinek, Gleeson and Feely (TCAS-I 2010).

Reference: S. Tertinek, J. P. Gleeson, O. Feely, "Statistical analysis of first-order bang-bang
phase-locked loops using sign-dependent random walk theory," IEEE Trans. Circuits Syst. I, vol. 57,
no. 9, pp. 2367-2380, Sep. 2010. Their loop (eq. 17), with accumulative (random-walk) clock jitter:

    dt[n+1] = dt[n] + dT - K sgn(dt[n]) + xi[n],     xi ~ N(0, sigma^2) i.i.d.

and the exact steady-state rms timing jitter (eq. 60, with G2 from eqs. 48 and 50):

    sigma_dt^2 = K^2/3 + sigma^2 + sigma^2 G2((K - dT)/sigma) + sigma^2 G2((K + dT)/sigma)
    G2(x) = sum_n [ (n x^2 + 1)/2 erfc(x sqrt(n/2)) - sqrt(n/(2 pi)) x exp(-n x^2/2) ]

plus the approximation (62), sigma_dt^2 ~ K^2/3 + sigma^2 + sigma^4/(2K^2) at dT = 0, its optimum
K_opt ~ 1.107 sigma and sigma_dt,min ~ 1.348 sigma.

PLLSim: reference (noise off) -> bbpd -> dlf (alpha = 0, so proportional only: a first-order loop;
terr unconnected, so no gear shifting) -> dco -> divider. The bbpd at cycle k reads the divider edge of
cycle k-1, and the DLF sets this cycle's period, so dt[k] = dt[k-1] - K sgn(dt[k-1]) + w[k]: exactly
eq. 17, with no extra loop delay.
- K: the DCO is linear in frequency, so the period steps are K+ = N/f0 - N/(f0 + fb) and
  K- = N/(f0 - fb) - N/f0 with fb = kdco * beta. Then K = (K+ + K-)/2 and dT = (K- - K+)/2 (about
  1e-5 K), both used exactly.
- sigma = sqrt(N) * (DCO period jitter): the divider adds N independent periods per cycle.
dt is bbpd.terr, recorded every cycle by validation/blocks/tap. The scatter of the measured rms is
estimated by batch means (20 batches); tolerance 4 sigma.

The formula's transcription is checked first against a direct numpy run of eq. 17.

    python3 validation/v4_tertinek.py [--plot]
"""
import argparse
import math

import numpy as np
from scipy.special import erfc

from common import Checks, diagram, library, plot_setup, FIG
from pllsim import run

FREF, N = 150e6, 43
F0 = N * FREF
KDCO = 1e9 / 2 ** 20
SDCO = 2e-15
SIG = math.sqrt(N) * SDCO
CYCLES, WARM = 1_000_000, 20_000


def G2(x, nmax=2_000_000):
    if x <= 0:
        return np.inf
    n = np.arange(1, min(nmax, int(80 / x ** 2) + 50), dtype=float)
    return float(np.sum(0.5 * (n * x * x + 1) * erfc(x * np.sqrt(n / 2))
                        - np.sqrt(n / (2 * np.pi)) * x * np.exp(-n * x * x / 2)))


def tertinek_exact(K, dT, s):
    return math.sqrt(K * K / 3 + s * s + s * s * G2((K - dT) / s) + s * s * G2((K + dT) / s))


def tertinek_approx(K, s):
    return math.sqrt(K * K / 3 + s * s + s ** 4 / (2 * K * K))


def steps(beta):
    fb = KDCO * beta
    kp, km = N / F0 - N / (F0 + fb), N / (F0 - fb) - N / F0
    return (kp + km) / 2, (km - kp) / 2


def batch_rms(x, nb=20):
    x = x[: len(x) // nb * nb].reshape(nb, -1)
    r = np.sqrt(np.mean(x ** 2, axis=1))
    return math.sqrt(np.mean(r ** 2)), np.std(r) / math.sqrt(nb)


def numpy_eq17(K, dT, s, n, seed):
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(n) * s
    x, out = 0.0, np.empty(n)
    for i in range(n):                          # plain loop: this is the reference recurrence
        x = x + dT - (K if x >= 0 else -K) + xi[i]
        out[i] = x
    return out[WARM:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    lib = library()
    ck = Checks(f"V4  first-order BB-PLL rms timing jitter vs Tertinek et al. (2010), sigma = {SIG * 1e15:.2f} fs")

    # transcription check of eq. 60 against a direct run of eq. 17 (normalized: sigma = 1)
    for Kn in (0.2, 1.0, 5.0):
        m, e = batch_rms(numpy_eq17(Kn, 0.0, 1.0, 400_000, 7))
        p = tertinek_exact(Kn, 0.0, 1.0)
        ck(f"eq. 60 vs direct numpy eq. 17, K = {Kn:g} sigma", abs(m - p) <= 4 * e, f"{m:.4f} vs {p:.4f} (+-{e:.4f})")

    rows = []
    print(f"{'beta':>5s} {'K/sigma':>8s} | {'PLLSim':>9s} {'+-':>6s} {'eq. 60':>9s} {'eq. 62':>9s}  (fs)")
    for beta in (1, 2, 4, 8, 16, 32, 64, 128):
        K, dT = steps(beta)
        d = diagram([("ref", "reference", {"pn_dbc": -400}), ("bbpd", "bbpd", {"sigma": 0.0}),
                     ("dlf", "dlf", {"alpha": 0.0, "beta": float(beta), "bits": 20, "frac": 0}),
                     ("dco", "dco", {"f0": F0, "kdco": KDCO, "jitter": SDCO}), ("div", "divider", {}),
                     ("tap", "tap", {})],
                    [("ref.t", "bbpd.ref"), ("div.div", "bbpd.div"), ("bbpd.e", "dlf.e"), ("dlf.code", "dco.code"),
                     ("dco.clk", "div.clk"), ("bbpd.terr", "tap.t")],
                    cycles=CYCLES, pn_cycles=1000, seed=beta)
        r = run(d, lib)
        m, e = batch_rms(r.signals["tap.x"][WARM:])
        p, q = tertinek_exact(K, dT, SIG), tertinek_approx(K, SIG)
        print(f"{beta:5d} {K / SIG:8.3f} | {m * 1e15:9.3f} {e * 1e15:6.3f} {p * 1e15:9.3f} {q * 1e15:9.3f}")
        rows.append((beta, K, m, e, p, q))
        ck(f"PLLSim BB-PLL, beta = {beta} (K = {K / SIG:.3f} sigma)", abs(m - p) <= 4 * e,
           f"{(m / p - 1) * 100:+.2f} %  (scatter {e / p * 100:.2f} %)")
    i = int(np.argmin([r[2] for r in rows]))
    Kg = np.geomspace(0.3, 4, 400) * SIG
    ex = np.array([tertinek_exact(k, 0.0, SIG) for k in Kg])
    j = int(np.argmin(ex))
    print(f"eq. 60 optimum: K = {Kg[j] / SIG:.3f} sigma, {ex[j] / SIG:.4f} sigma "
          f"(eq. 62 approximation: 1.107 sigma, 1.348 sigma)")
    ck("measured best point vs the optimum of eq. 60",
       abs(rows[i][2] / ex[j] - 1) < 0.02,
       f"best K = {rows[i][1] / SIG:.2f} sigma, {rows[i][2] / SIG:.3f} sigma vs eq. 60 min {ex[j] / SIG:.3f} sigma "
       f"at K = {Kg[j] / SIG:.2f} sigma")

    if a.plot:
        plt = plot_setup()
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        Kg = np.geomspace(0.05, 12, 200) * SIG
        ax.loglog(Kg / SIG, [tertinek_exact(k, 0.0, SIG) / SIG for k in Kg], "k-", lw=1.2, label="Tertinek eq. 60 (exact)")
        ax.loglog(Kg / SIG, [tertinek_approx(k, SIG) / SIG for k in Kg], "k:", lw=1, label="eq. 62 (approx.)")
        ax.loglog(Kg / SIG, Kg / SIG / math.sqrt(3), "--", color="#8c959f", lw=0.8, label="hunting $K/\\sqrt{3}$")
        ax.errorbar([r[1] / SIG for r in rows], [r[2] / SIG for r in rows], yerr=[4 * r[3] / SIG for r in rows],
                    fmt="o", color="#1f6feb", ms=5, label="PLLSim (bbpd, dlf, dco, divider)")
        ax.set(xlabel="bang-bang step K / $\\sigma$", ylabel="rms timing jitter / $\\sigma$",
               title="First-order BB-PLL, accumulative jitter", ylim=(0.5, 30))
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "v4_tertinek.png")
        print(f"plot: {FIG / 'v4_tertinek.png'}")
    return ck.done()


if __name__ == "__main__":
    raise SystemExit(main())
