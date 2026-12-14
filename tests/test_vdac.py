"""Checks of the voltage-domain quantization-error canceller (blocks/vdac.py: v_out = v_in - pol fsr (y(x) - y(center)),
x = floor((gain code + offset) 2^bits + d) / 2^bits, y(x) = x + a2 x^2 + a3 x^3, plus white noise vn; e = sign of
(v_out - vth) pol).

1. Cancellation: an ideal linear ramp sample v = vc + K q T_vco with the gain matched (gain = K T_vco / fsr, code = q)
   gives an output that does not depend on q to within one LSB, for q spread over +-1 period (MASH 1-1) and over
   +-0.5 (range reduction, gain doubled), and for a falling ramp (pol = -1).
2. Quantization: the output steps by exactly fsr / 2^bits (a fine code sweep at a fixed input), and truncation
   gives an error in [0, 1) LSB.
3. Noise: vn gives that rms per sample (200 k samples); vn = 0 makes no draws on the shared generator.
4. INL: with a2, a3 the subtracted voltage is fsr (y(x) - y(center)) on the code grid, its departure from the ideal
   line fsr (x - c) is fsr (a2 (x^2 - c^2) + a3 (x^3 - c^3)), and a2 alone is an end-point bow of |a2| 2^bits / 4 LSB
   (0.51 LSB for a2 = -2e-3 at 10 bits).
5. Comparator: e = +1 when (v_out - vth) pol >= 0, else -1, for both polarities; and the code-0 / center point leaves
   the input unchanged (the lock point does not move).
6. Dither: the block's own generator (shared generator untouched, same sequence for the same seed and id),
   rectangular dither unbiased.
7. Linear model: from_diagram adds the vdac's vn as a white PD-referred source, (2 pi f_vco)^2 (vn / K)^2 / fref in
   band.

    python3 tests/test_vdac.py           (a few seconds)
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pllsim import load_block_file, load_library  # noqa: E402
from pllsim.linear import from_diagram  # noqa: E402

TYP = load_block_file(ROOT / "blocks" / "vdac.py")
TVCO = 100e-12


class Checks:
    def __init__(self):
        self.ok = True
        self.n = 0

    def __call__(self, name, good, detail=""):
        self.ok &= bool(good)
        self.n += 1
        print(f"{'PASS' if good else 'FAIL'}  {name:74s} {detail}")


def make(n=1, seed=1, bid="vdac", **p):
    sim = SimpleNamespace(n=n, k=0, seed=seed, rng=np.random.default_rng(seed))
    params = dict(TYP.params)
    params.update(p)
    b = SimpleNamespace(**params, id=bid, sim=sim)
    TYP.reset(b)
    return b


def out(b, v, code, k=0):
    b.sim.k = k
    return TYP.step(b, v, code)


def main():
    ck = Checks()

    # ---------------------------------------------------------------- 1. cancellation
    print("1. cancellation of an ideal linear ramp")
    rng = np.random.default_rng(3)
    for K, span, pol, label in ((2e9, 1.0, 1.0, "K = 2 V/ns, q in +-1 (MASH 1-1)"),
                                (4e9, 0.5, 1.0, "K = 4 V/ns, q in +-0.5 (range reduction)"),
                                (2e9, 1.0, -1.0, "falling ramp, K = -2 V/ns, pol = -1")):
        fsr, bits = 0.5, 10
        b = make(fsr=fsr, bits=bits, gain=K * TVCO / fsr, offset=0.5, center=0.5, pol=pol)
        vc = 0.5
        q = rng.uniform(-span, span, 20000)
        y = np.array([out(b, vc + pol * K * qq * TVCO, qq)[0] for qq in q])
        lsb = fsr / 2 ** bits
        ck(f"output independent of q within 1 LSB: {label}", np.ptp(y) < lsb,
           f"p-p {np.ptp(y) * 1e3:.4f} mV vs LSB {lsb * 1e3:.4f} mV (input p-p {2 * K * span * TVCO:.2f} V)")

    # ---------------------------------------------------------------- 2. quantization
    print("2. quantization step")
    for fsr, bits in ((0.5, 10), (0.4, 6)):
        b = make(fsr=fsr, bits=bits, gain=1.0, offset=0.0, center=0.0)
        codes = np.linspace(0.1, 0.9, 40001)
        y = np.array([out(b, 0.0, c)[0] for c in codes])
        lv = np.unique(np.round(y / (fsr / 2 ** bits) * 1e6) / 1e6)
        steps = np.diff(np.sort(np.unique(y)))
        lsb = fsr / 2 ** bits
        ck(f"step = fsr / 2^bits (fsr {fsr} V, {bits} bits)", np.allclose(steps, lsb, rtol=1e-9, atol=0),
           f"{steps.mean() * 1e3:.6f} mV vs {lsb * 1e3:.6f} mV, {len(lv)} levels")
        err = (-y) / lsb - codes * 2 ** bits                      # x 2^bits - u: truncation, in [-1, 0]
        ck(f"  truncation error in (-1, 0] LSB (fsr {fsr} V, {bits} bits)", err.max() <= 1e-9 and err.min() > -1,
           f"{err.min():.4f} .. {err.max():.4f} LSB")

    # ---------------------------------------------------------------- 3. noise
    print("3. noise")
    n = 200_000
    vn = 100e-6
    b = make(n=n, vn=vn)
    y = np.array([out(b, 0.5, 0.0, k)[0] for k in range(n)]) - 0.5
    tol = 4 * math.sqrt(1 / (2 * n))
    ck("vn gives that rms per sample", abs(y.std() / vn - 1) < tol and abs(y.mean()) < 4 * vn / math.sqrt(n),
       f"{y.std() * 1e6:.3f} uV vs {vn * 1e6:.1f} uV (tol {tol * 100:.2f} %), mean {y.mean() * 1e9:.1f} nV")
    s1, s2 = SimpleNamespace(n=100, k=0, seed=5, rng=np.random.default_rng(5)), \
        SimpleNamespace(n=100, k=0, seed=5, rng=np.random.default_rng(5))
    bb = SimpleNamespace(**dict(TYP.params, vn=0.0, dither=2), id="v", sim=s1)
    TYP.reset(bb)
    ck("vn = 0 (and a dither) leaves the shared generator untouched",
       s1.rng.standard_normal() == s2.rng.standard_normal())

    # ---------------------------------------------------------------- 4. INL
    print("4. INL bend")
    a2, a3, c, fsr, bits = -2e-3, 1.5e-3, 0.5, 0.5, 10
    b = make(fsr=fsr, bits=bits, gain=1.0, offset=0.0, center=c, a2=a2, a3=a3)
    xs = np.arange(0, 2 ** bits) / 2 ** bits
    got = np.array([0.5 - out(b, 0.5, x + 1e-9)[0] for x in xs])        # + 1e-9 keeps floor() on the grid point
    y = lambda x: x + a2 * x ** 2 + a3 * x ** 3
    want = fsr * (y(xs) - y(c))
    ck("subtracted voltage = fsr (y(x) - y(center)) on every code", np.max(np.abs(got - want)) < 1e-12,
       f"max err {np.max(np.abs(got - want)):.1e} V")
    bend = got - fsr * (xs - c)
    want_b = fsr * (a2 * (xs ** 2 - c ** 2) + a3 * (xs ** 3 - c ** 3))
    end_fit = bend - (bend[0] + (bend[-1] - bend[0]) * xs / xs[-1])
    ck("bend against the ideal line = fsr (a2 (x^2 - c^2) + a3 (x^3 - c^3))", np.max(np.abs(bend - want_b)) < 1e-12,
       f"end-point INL {np.ptp(end_fit) / (fsr / 2 ** bits):.3f} LSB p-p")
    b0 = make(fsr=fsr, bits=bits, a2=-2e-3)
    xs2 = np.arange(0, 2 ** bits) / 2 ** bits
    v2 = np.array([out(b0, 0.5, (x + 1e-9 - 0.5) / 0.5)[0] for x in xs2])   # default gain 0.5, offset 0.5
    lin = 0.5 - fsr * (xs2 - 0.5)
    bow = v2 - lin
    bow_ep = bow - (bow[0] + (bow[-1] - bow[0]) * xs2 / xs2[-1])
    want_bow = 2e-3 * 2 ** bits / 4                                    # |a2| x (1 - x) at x = 1/2, in LSB
    ck("a2 = -2e-3 at 10 bits: end-point bow |a2| 2^bits / 4 = 0.51 LSB",
       abs(np.ptp(bow_ep) / (fsr / 2 ** bits) - want_bow) < 0.005,
       f"{np.ptp(bow_ep) / (fsr / 2 ** bits):.4f} vs {want_bow:.4f} LSB")

    # ---------------------------------------------------------------- 5. comparator and lock point
    print("5. comparator, polarity, lock point")
    for pol in (1.0, -1.0):
        b = make(pol=pol, vth=0.5)
        hi, lo = out(b, 0.501, 0.0), out(b, 0.499, 0.0)
        want = (1, -1) if pol > 0 else (-1, 1)
        ck(f"e = sign((v_out - vth) pol), pol = {pol:+.0f}", (hi[1], lo[1]) == want and out(b, 0.5, 0.0)[1] == 1,
           f"e(+1 mV) = {hi[1]:+d}, e(-1 mV) = {lo[1]:+d}")
        up = out(b, 0.5, 0.1)[0]
        ck(f"  a positive code moves the output by -pol fsr gain code (pol = {pol:+.0f})",
           abs((up - 0.5) + pol * 0.5 * 0.5 * 0.1) <= 0.5 / 1024 + 1e-15, f"{(up - 0.5) * 1e3:+.3f} mV")
    b = make(a2=-2e-3, a3=1e-3)
    ck("code 0 with offset = center: the input passes unchanged (lock point kept)", out(b, 0.4321, 0.0)[0] == 0.4321)

    # ---------------------------------------------------------------- 6. dither
    print("6. dither")
    n = 100_000
    b1, b2 = make(n=n, dither=1, gain=1.0, offset=0.0, center=0.0), make(n=n, dither=1, gain=1.0, offset=0.0,
                                                                          center=0.0)
    ck("same seed and id: same dither sequence", b1.dz == b2.dz)
    b3 = make(n=n, dither=1, bid="other", gain=1.0, offset=0.0, center=0.0)
    ck("another id: another sequence", b1.dz != b3.dz)
    u = 100.3
    lsb = 0.5 / 1024
    e = np.array([-(out(b1, 0.0, u / 1024, k)[0]) / lsb - u for k in range(n)])
    ck("rectangular dither: unbiased, variance r (1 - r) = 0.21 LSB^2",
       abs(e.mean()) < 0.01 and abs(e.var() - 0.21) < 0.01, f"mean {e.mean():+.4f}, var {e.var():.4f} LSB^2")

    # ---------------------------------------------------------------- 7. linear model
    print("7. linear model")
    lib, _ = load_library(ROOT / "blocks")
    K, vn = 2e9, 100e-6
    d = {"sim": {"fref": 250e6},
         "blocks": [{"id": "ref", "type": "reference", "params": {"pn_dbc": -400}},
                    {"id": "spd", "type": "slope_spd", "params": {"r": 4.5 / (K * 1e-12), "cs": 1e-12, "v0": 0.1,
                                                                  "vdd": 5.0, "vth": 0.5, "temp": 0.0}},
                    {"id": "vdac", "type": "vdac", "params": {"vn": vn}},
                    {"id": "gm", "type": "gm", "params": {"gm": 2.5e-4, "vref": 0.5}},
                    {"id": "lf", "type": "loop_filter", "params": {"r": 2000.0, "c1": 2e-10, "c2": 1.4e-11}},
                    {"id": "vco", "type": "vco", "params": {"f0": 1e10, "jitter": 0.0}},
                    {"id": "dsm", "type": "dsm", "params": {"n_int": 40, "frac": 0.0, "order": 0}},
                    {"id": "div", "type": "divider", "params": {}}],
         "wires": [{"src": a.split("."), "dst": c.split(".")} for a, c in
                   (("ref.t", "spd.ref"), ("div.div", "spd.div"), ("spd.v", "vdac.v"), ("vdac.v", "gm.v"),
                    ("gm.i", "lf.i"), ("lf.v", "vco.v"), ("vco.clk", "div.clk"), ("dsm.N", "div.N"))]}
    m = from_diagram(d, lib)
    c = m.contributions(np.array([1e3]))
    want = (2 * math.pi * m.fvco) ** 2 * (vn / K) ** 2 / 250e6
    ck("from_diagram: vdac source in band = (2 pi f_vco)^2 (vn / K)^2 / fref", "vdac" in c and
       abs(c["vdac"][0] / want - 1) < 1e-3, f"{10 * math.log10(c['vdac'][0]):.2f} vs {10 * math.log10(want):.2f} dBc/Hz")

    print(f"{ck.n} checks: " + ("all passed" if ck.ok else "FAILURES"))
    return 0 if ck.ok else 1


def test_vdac():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
