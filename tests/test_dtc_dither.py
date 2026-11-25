"""DTC requantization dither (blocks/dtc.py, dither = 1 rectangular, 2 triangular).

1. Statistics at a fixed code u = 100 + r LSB (r = 0, 0.3, 0.5): the quantizer error x·2^bits - u has
   mean -r and variance 0 without dither (truncation), mean 0 and variance r(1 - r) with rectangular
   dither, mean 0 and variance 1/4 with triangular dither, for every r.
2. The dither comes from the block's own generator: the shared generator is untouched (so adding a dither
   does not change any other block's noise), and two DTCs get different sequences.
3. Open loop, a MASH 1-1 code (frac = 0.2371, 450 ps, 11 bits, as in the validation design that showed a
   -64 dBc truncation spur): without dither the quantization error has lines at least 10 dB over the floor;
   with triangular dither it has none, and its level is white at (2 pi f0)² (Delta²/4) / fref.
4. The dither is the same in every contribution run, so the report's edge-by-edge subtraction removes it:
   a random source's component (the reference) is the same with and without dither.
5. Closed loop (lf_vco reference-sampling PLL, tests/cases.py frac_diagram, ideal gain, no INL, 6 bits so the
   quantization dominates): the no-noise run's in-band phase noise equals the linear model's
   "dtc quantization" source within 1 dB, triangular (exact) and rectangular (average over a busy code).

    python3 tests/test_dtc_dither.py          (about 1 min)
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import cases  # noqa: E402
from pllsim import load_block_file, run, only_noise  # noqa: E402
from pllsim.analysis import _welch, phase_noise, welch_segment  # noqa: E402
from pllsim.linear import from_diagram  # noqa: E402
from pllsim.report import components, find_spurs, net_components  # noqa: E402

DTC = load_block_file(ROOT / "blocks" / "dtc.py")
DSM = load_block_file(ROOT / "blocks" / "dsm.py")
ok = True


def check(name, got, want, tol):
    global ok
    good = abs(got - want) <= tol
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name:66s} {got:10.4f}  (expected {want:.4f} ± {tol})")


def block(n, dither, bid="dtc", seed=1, **p):
    sim = SimpleNamespace(n=n, k=0, seed=seed, rng=np.random.default_rng(seed))
    params = dict(DTC.params, a2=0.0, a3=0.0, jitter=0.0, dither=dither)
    params.update(p)
    b = SimpleNamespace(**params, id=bid, sim=sim)
    DTC.reset(b)
    return b


def errors(b, codes, t=0.0):
    """x·2^bits - u per cycle (LSB): the quantizer's error (a2 = a3 = 0, so the delay is x·fsr)."""
    L = 2 ** b.bits
    out = np.empty(len(codes))
    for k, c in enumerate(codes):
        b.sim.k = k
        out[k] = (DTC.step(b, t, c) - t) / b.fsr * L - (b.gain * c + b.offset) * L
    return out


def mash_code(frac, n):
    b = SimpleNamespace(n_int=50, frac=frac, order=2, bits=24, phase=0.0, half=0)
    DSM.reset(b)
    q = np.empty(n)
    for k in range(n):
        q[k] = DSM.step(b)[2]
    return q


def main():
    # ---- 1. statistics at a fixed code
    n = 400_000
    for r in (0.0, 0.3, 0.5):
        codes = np.full(n, (100 + r) / 1024)
        for mode, mean, var in ((0, -r, 0.0), (1, 0.0, r * (1 - r)), (2, 0.0, 0.25)):
            e = errors(block(n, mode, bits=10, gain=1.0, offset=0.0, fsr=1.0), codes)
            check(f"r = {r}: dither {mode}: mean error (LSB)", float(e.mean()), mean, 0.004)
            check(f"r = {r}: dither {mode}: error variance (LSB²)", float(e.var()), var, 0.004)

    # ---- 2. own generator
    sim_rng = np.random.default_rng(7)
    before = sim_rng.bit_generator.state["state"]["state"]
    b = SimpleNamespace(**dict(DTC.params, dither=2), id="dtc",
                        sim=SimpleNamespace(n=1000, k=0, seed=7, rng=sim_rng))
    DTC.reset(b)
    check("dither leaves the shared generator untouched", float(sim_rng.bit_generator.state["state"]["state"] == before), 1, 0)
    a, c = block(1000, 1, bid="dtc_a"), block(1000, 1, bid="dtc_b")
    check("two DTCs get different dither sequences", float(a.dz != c.dz), 1, 0)
    check("same id and seed: same sequence", float(block(1000, 1, bid="dtc_a").dz == a.dz), 1, 0)

    # ---- 3. open loop: truncation spurs removed, white level
    npn, f0, fsr, bits = 131_072, 50.2371 * 100e6, 450e-12, 11
    q = mash_code(0.2371, npn)
    g = (1 / f0) / fsr
    lsb = fsr / 2 ** bits
    for mode in (0, 2):
        bb = block(npn, mode, bits=bits, gain=g, offset=g, fsr=fsr)
        e = 2 * math.pi * f0 * errors(bb, q) * lsb                           # quantization error, rad of VCO phase
        fr, psd = _welch(e - e.mean(), 100e6)
        fr, Lq = fr[1:], psd[1:] / 2
        res = 100e6 / welch_segment(npn)[0]
        spurs = find_spurs(fr, 10 * np.log10(Lq), res, thresh=10.0)
        if mode == 0:
            check("no dither: lines ≥ 10 dB over the floor (count > 0)", float(len(spurs) > 0), 1, 0)
        else:
            check("triangular dither: lines ≥ 10 dB over the floor (count)", float(len(spurs)), 0, 0)
            white = (2 * math.pi * f0 * lsb) ** 2 * 0.25 / 100e6
            check("triangular dither: white level vs (2π f0)²(Δ²/4)/fref (dB)",
                  10 * math.log10(np.mean(Lq) / white), 0, 0.2)

    # ---- 4. contribution runs: the dither is the same in each, and the subtraction removes it
    refj = {}
    for mode in (0, 1):
        d, _, _ = cases.frac_diagram(0.002, cycles=24_000, pn_cycles=8_192, a2=0.0, bits=8)
        p = next(x for x in d["blocks"] if x["id"] == "dtc")["params"]
        p.update(dither=mode)
        if mode:
            lib = cases.library()
            r_full, r_quiet = run(d, lib), run(only_noise(d, lib), lib)
            check("dither sequence identical in the full and the no-noise run",
                  float(r_full.blocks["dtc"].dz == r_quiet.blocks["dtc"].dz), 1, 0)
        lib = cases.library()
        parts = components(d, lib, "core", parallel=False, edges=True)
        comps, net = net_components(parts, d)
        refj[mode] = next(cc["jit"] for cc in comps if cc["label"].startswith("ref."))
    check("reference component, rectangular dither vs none (ratio - 1)", refj[1] / refj[0] - 1, 0, 0.005)

    # ---- 5. closed loop vs the linear model's "dtc quantization"
    for mode, tol in ((2, 1.0), (1, 1.0)):
        d, alpha, f0c = cases.frac_diagram(0.1, cycles=80_000, pn_cycles=65_536, a2=0.0, bits=6)
        next(x for x in d["blocks"] if x["id"] == "dtc")["params"].update(dither=mode)
        lib = cases.library()
        r = run(only_noise(d, lib), lib)
        f, L, jit, _ = phase_noise(r.edges["core"], 50e3, 1e6)
        m = from_diagram(d, lib)
        lin = m.contributions(f)["dtc quantization"]
        got = 10 * math.log10(np.mean(10 ** (L / 10)) / np.mean(lin))
        check(f"closed loop, dither {mode}: no-noise run / linear 'dtc quantization', 50 kHz–1 MHz (dB)", got, 0, tol)

    print("all passed" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
