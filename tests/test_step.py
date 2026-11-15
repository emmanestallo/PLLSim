"""Deterministic check of the sampling-PLL timestamp model against the linear sampled-data model.

With every noise source off, the reference edges are delayed by delta from cycle k0 on. Each
cycle the phase error at the sampling instant is measured, normalized to the step (2 pi f0 delta):
- sub-sampling: the VCO phase at the reference edge, phi - 0.5 (cycles), divided by f0 * delta;
- reference sampling: (t_ref - t_div) / delta.
The linear model predicts the step response of S(z) = 1 / (1 + L(z)), where L(z) = sum_n G(f + n fref)
is evaluated on an FFT grid and inverted. There is no estimator scatter, so any latency, sign,
gain or pulse-shape error shows up directly. delta is 1e-4 of a VCO period. The residual, about
1e-6 of the step, is float rounding of the absolute edge times (a few 1e-21 s, so it scales as
1/delta); the sin() phase detector's curvature takes over above about 1e-3 of a VCO period.

    python3 tests/test_step.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cases  # noqa: E402
from pllsim import run, only_noise
from pllsim.linear import from_diagram

K0, AFTER, NFFT = 2000, 4000, 1 << 15


def linear_step(model, n):
    f = np.arange(NFFT) * model.fref / NFFT
    S = np.zeros(NFFT, complex)
    S[1:] = 1 / (1 + model.loop_sd(f[1:]))          # S(0) = 0: type-II loop
    s = np.fft.ifft(S).real
    return np.cumsum(s)[:n]


def r3c3(mode, wide, pulsed):
    """An R3-C3 pole at 8 fc in front of the VCO."""
    p = cases.design(mode, wide, pulsed)
    fc = 15e6 if wide else 1.5e6
    return {"r3": p["r"], "c3": 1 / (2 * np.pi * p["r"] * 8 * fc)}


def main():
    lib = cases.library()
    ok = True
    todo = [(mo, w, p, None, "") for mo in ("ss", "rs") for w in (False, True) for p in (False, True)]
    todo += [("ss", False, True, r3c3("ss", False, True), "+R3C3"),
             ("rs", True, True, r3c3("rs", True, True), "+R3C3"),
             ("rs", False, False, {"c2": 0.0}, ", no C2"),
             ("ss", True, True, {"c2": 0.0}, ", no C2")]
    print(f"{'case':28s} {'fc (MHz)':>9s} {'PM':>6s}   max |measured - linear|   (step = 1)")
    for mode, wide, pulsed, over, tag in todo:
        delta = 1e-4 / cases.F0
        d = cases.diagram(mode, wide, pulsed, cycles=K0 + AFTER, pn_cycles=K0 + AFTER,
                          ref_type="ref_step", ref_params={"delta": delta, "k0": K0}, core_overrides=over)
        d = only_noise(d, lib)                  # every random source off
        r = run(d, lib)
        if mode == "ss":
            x = (r.signals["core.phi"][K0:] - 0.5) / (cases.F0 * delta)
        else:
            x = (r.times["ref.t"][K0:] - r.times["core.t"][K0:]) / delta
        m = from_diagram(d, lib)
        y = linear_step(m, len(x))
        fc, pm = m.metrics()
        err = np.max(np.abs(x - y))
        good = err < 1e-4
        ok &= good
        print(f"{cases.name(mode, wide, pulsed) + tag:28s} {fc / 1e6:9.3f} {pm:6.1f}   {err:.2e}   "
              f"{'PASS' if good else 'FAIL'}   (first samples: meas {x[:3].round(6)}, lin {y[:3].round(6)})")
    print("all passed" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
