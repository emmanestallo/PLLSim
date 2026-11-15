"""Anchor the linear model's absolute noise levels to published test vectors (PLLDesigner/MODEL.md).

The timestamp model and the linear model share the kT/C formula, so their agreement does not fix
its absolute level. These vectors do: in-band L = kT / (C * fref * kpd^2) per single-ended
sampler, halved for a differential pair (twice the noise, twice the gain).
- SSPD, C = 5 fF, fref = 40 MHz, A_vco = 0.5 V, differential: -134 dBc/Hz (Gao 2015; PLLDesigner -133.83)
- RS-PD, C = 10 pF, N = 48, A_ref = 0.5 V, fref = 50 MHz, differential: -134.2 dBc/Hz (Sharma JSSC'19 eq. 4)
Also: the reference floor passes as N^2 * L_ref in band, and free-running VCO noise is f0^3 sigma^2 / f^2.

    python3 tests/test_linear.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pllsim.linear import SamplingPLL  # noqa: E402

LF = dict(r=1e3, c1=400e-12, c2=25e-12)


def inband(m, src, f=1e3):
    return 10 * math.log10(m.contributions(np.array([f]))[src][0])


def main():
    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name:52s} {got:9.3f}  (expected {want} ± {tol})")

    ss = SamplingPLL(40e6, 55, "ss", 0.5, 1e-4, 0.0, LF, 50e6, cs=5e-15, temp=300.0)
    check("SSPD kT/C, 5 fF, 40 MHz, 0.5 V, differential", inband(ss, "sampler") - 10 * math.log10(2), -133.83, 0.05)
    rs = SamplingPLL(50e6, 48, "rs", 0.5, 1e-3, 0.0, LF, 100e6, cs=10e-12, temp=300.0)
    check("RS-PD kT/C, 10 pF, N = 48, 50 MHz, 0.5 V, differential", inband(rs, "sampler") - 10 * math.log10(2), -134.18, 0.05)
    ref = SamplingPLL(150e6, 43, "ss", 0.3, 1e-4, 0.0, LF, 50e6, ref_dbc=-150.0)
    check("reference -150 dBc/Hz in band, N = 43 (+32.67 dB)", inband(ref, "reference"), -150 + 20 * math.log10(43), 0.02)
    vco = SamplingPLL(150e6, 43, "ss", 0.3, 1e-4, 0.0, LF, 50e6, vco_jitter=2e-15)
    f = np.array([400e6])                    # far outside the loop: free-running
    got = 10 * math.log10(vco.contributions(f, "ct")["vco"][0])
    check("VCO 2 fs white FM at 400 MHz offset (f0^3 s^2 / f^2)", got, round(10 * math.log10(6.45e9 ** 3 * 4e-30 / 16e16), 3), 0.05)
    print("all passed" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
