"""Scatter of a band-averaged spectrum estimate: pllsim.band_scatter against closed forms and Monte Carlo.

Every "within 4 sigma" check of tests/crosscheck.py and validation/ takes its sigma from band_scatter.
- Bin correlations and relative sigma at five hand-computed cases (with and without zero padding, flat and 1/f^2).
- Flat band, no padding: sigma^2 = {B + 2 c1 (B-1) + 2 c2 (B-2) + 2 (K-1)/K [x0 B + 2 sum x_d (B-d)]} / (B^2 K),
  with c1 = 4/9 and c2 = 1/36 exactly.
- Monte Carlo through pllsim.analysis.phase_noise (800 white-phase-noise records): band_scatter fits; the factor used
  before, 1.5 (the noise bandwidth) with K / 1.06, is more than 10 % too small.
- Monte Carlo of the Welch call itself (80 000 records) to 0.25 %: this one separates x_d from x_0 c_d. A band variance
  divided by the single-bin K / (1 + 2 x0 (K-1)/K) would be 1.2 % low in sigma.

    python3 tests/test_band_scatter.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pllsim import band_scatter  # noqa: E402
from pllsim.analysis import _bin_correlation, _welch, phase_noise, welch_segment  # noqa: E402


def main():
    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name:66s} {got:.6g}  (expected {want:.6g} ± {tol:.2g})")

    # ---- hand-computed values, to the printed digits
    for m, nfft, c, x in ((4096, 4096, (0.444444, 0.027778, 0.0), (0.027778, 0.020014, 0.006944, 0.000801)),
                          (7281, 8192, (0.528913, 0.064466, 0.000474), (0.027747, 0.021438, 0.009454, 0.001963))):
        gc, gx = _bin_correlation(m, nfft, 0, 3), _bin_correlation(m, nfft, m - m // 2, 3)     # the estimator's step
        for d in (1, 2, 3):
            check(f"nperseg {m}, nfft {nfft}: c_{d}", gc[d], c[d - 1], 0.51e-6)
        for d in range(4):
            check(f"nperseg {m}, nfft {nfft}: x_{d} (shift {m - m // 2})", gx[d], x[d], 0.51e-6)
    c, x = (_bin_correlation(4096, 4096, s, 2048) for s in (0, 2048))
    check("sum of c over all lags = 35/18", c[0] + 2 * c[1:].sum(), 35 / 18, 1e-6)
    check("sum of x over all lags = 1/12", x[0] + 2 * x[1:].sum(), 1 / 12, 1e-6)
    for b, want in ((9, 0.17428), (36, 0.08957), (144, 0.04508)):
        check(f"nperseg 7281, nfft 8192, K = 8, flat, {b} bins", band_scatter(np.ones(b), 7281, 8192, 8), want, 0.51e-5)
    check("nperseg = nfft = 4096, K = 8, flat, 10 bins", band_scatter(np.ones(10), 4096, 4096, 8), 0.157223, 0.51e-6)
    check("nperseg = nfft = 4096, K = 8, 1/i^2, i = 10..49", band_scatter(1 / np.arange(10, 50.0) ** 2, 4096, 4096, 8),
          0.113386, 0.51e-6)

    # ---- closed form, flat band, no padding
    for b, k in ((3, 1), (10, 8), (400, 8), (1500, 42)):
        d = np.arange(1, b)
        want = math.sqrt((b + 2 * 4 / 9 * (b - 1) + 2 / 36 * (b - 2)
                          + 2 * (k - 1) / k * (x[0] * b + 2 * np.sum(x[d] * (b - d)))) / (b * b * k))
        check(f"closed form, {b} bins, K = {k}: ratio", band_scatter(np.ones(b), 4096, 4096, k) / want, 1.0, 1e-9)

    # ---- Monte Carlo through phase_noise
    n, runs, fs = 32768, 800, 100e6
    seg, nfft = welch_segment(n)
    K = (n - seg) // (seg - seg // 2) + 1
    rng = np.random.default_rng(1)
    bands = {36: [], 144: []}
    for _ in range(runs):
        _, L, _, _ = phase_noise((np.arange(n) + 1e-4 * rng.standard_normal(n)) / fs, 0.0, fs)
        s = 10 ** (L / 10)
        for b, v in bands.items():
            v.append(s[1000:1000 + b].mean())
    for b, v in bands.items():
        meas, new = np.std(v, ddof=1) / np.mean(v), band_scatter(np.ones(b), seg, nfft, K)
        old = math.sqrt(1.5 / (K / 1.06 * b))
        check(f"phase_noise, {runs} records, {b} bins: measured / band_scatter", meas / new, 1.0, 0.08)
        good = meas / old > 1.10
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {'  measured / former factor sqrt(1.5 / (K / 1.06 bins)), above 1.10':66s} {meas / old:.4f}")

    # ---- Monte Carlo of the estimator, to 0.25 %
    n, runs, b = 4608, 80_000, 36
    seg, nfft = welch_segment(n)                          # 1024, 1024: 8 segments
    v = np.empty(runs)
    for i in range(runs):
        v[i] = _welch(rng.standard_normal(n), 1.0)[1][100:100 + b].mean()
    meas = np.std(v, ddof=1) / np.mean(v)
    check(f"Welch call, {runs} records, {b} bins: measured / band_scatter", meas / band_scatter(np.ones(b), seg, nfft, 8), 1.0, 0.01)
    print("all passed" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
