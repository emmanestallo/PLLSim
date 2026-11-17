"""DTC range reduction, oscillator duty cycle and the extended LMS: functional checks.

    python3 tests/test_range_reduction.py            # all checks (about a minute, one run at a time)

1. dsm half mode
   a. its N (end phase) and qnext sequences equal those of the validation fixture validation/blocks/dsm_half.py;
   b. the counts average to N_bar, and the accumulated error spans half the ordinary range (MASH 1-1);
   c. order 0 counts whole periods only; a phase preload is a pure phase shift (same range, no DC shift).
2. Alignment, noise off, open loop (a free-running oscillator at exactly N_bar * f_ref, an ideal DTC), in both
   loop styles: the registered divider fed by a vco (dsm.qacc, divider.h) and lf_vco (dsm.qnext, lf_vco.h).
   The PD time error (divider edge minus delayed reference) must be ("flat" = under 0.1 fs peak-to-peak, the
   floating-point floor of absolute times accumulated over 20 000 cycles)
   a. flat with duty 0.5;
   b. with duty D != 0.5 and no correction, two levels exactly (D - 0.5) * T apart, the late level on the
      cycles flagged h = 1 (checks the duty model, the h flag and its timing);
   c. flat again with the LMS duty term preset by hand, gdc = D - 0.5 (negative for D < 0.5).
3. Closed loop (examples/bbpd_dpll_rr.json: a bang-bang DPLL with range reduction, a DCO duty of 47 %, a DTC
   with second- and third-order INL), LMS starting from g2 = g3 = gdc = 0:
   a. every coefficient settles: the mean of the last 10 % of the run is within 10 % of its total move from the
      mean of the 10 % before (a sign-LMS keeps dithering by a few steps, so this tests drift, not stillness);
   b. gdc settles within 10 % of (duty - 0.5) * g1;
   c. the open-loop residual of the DTC with the final coefficients, DTC(d(q, h)) - [q + (duty - 0.5) h] T, is at
      least 10x smaller (rms, mean removed) than with the gain-only correction (g2 = g3 = gdc = 0);
   d. the closed-loop jitter with full calibration is lower than with gain-only calibration;
   e. with the duty error taken out, the second- and third-order INL terms alone cut the INL residual at least 3x.
4. Closed loop, sampling PLL (lf_vco with range reduction, 47 % duty, a BBPD in parallel for the LMS sign): gdc
   settles within 10 % of (duty - 0.5) * g1 and the jitter is lower than without the duty correction.
"""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pllsim import load_block_file, load_library, run  # noqa: E402
from pllsim.analysis import phase_noise  # noqa: E402

LIB, _ = load_library(ROOT / "blocks")
LIB["probe"] = load_block_file(ROOT / "tests" / "blocks" / "probe.py")
LIB["dsm_half"] = load_block_file(ROOT / "validation" / "blocks" / "dsm_half.py")
FREF = 150e6
FAIL = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAIL.append(name)


def diagram(blocks, wires, cycles, pn=100, seed=1):
    return {"sim": {"fref": FREF, "cycles": cycles, "seed": seed, "pn_cycles": pn},
            "blocks": [{"id": i, "type": t, "x": 0, "y": 0, "params": p} for i, t, p in blocks],
            "wires": [{"src": a.split("."), "dst": c.split(".")} for a, c in wires]}


def dsm_run(params, cycles=60_000, kind="dsm"):
    r = run(diagram([("dsm", kind, params)], [], cycles), LIB)
    return {k.split(".")[1]: np.asarray(v) for k, v in r.signals.items()}


# ------------------------------------------------------------------ 1. dsm half mode
def test_dsm():
    p = dict(n_int=43, frac=0.3, order=2, bits=16)
    new = dsm_run(dict(p, half=1))
    fix = dsm_run(p, kind="dsm_half")
    check("1a half-mode N and qnext equal the fixture", np.array_equal(new["N"], fix["N"])
          and np.array_equal(new["qnext"], fix["qnext"]), f"{len(new['N'])} cycles compared")
    starts = np.concatenate([[0.0], new["N"][:-1] - np.floor(new["N"][:-1])])
    span = new["N"] - starts                                     # periods per count
    two = 2 * 0.3
    nbar = 43 + (math.floor(two) + round((two - math.floor(two)) * 2 ** 16) / 2 ** 16) / 2
    ordinary = dsm_run(p)
    rng_half, rng_ord = np.ptp(new["qacc"]), np.ptp(ordinary["qacc"])
    check("1b counts average to N_bar; error range halved", abs(span.mean() - nbar) < 1e-4
          and abs(rng_half / rng_ord - 0.5) < 0.05,
          f"mean count {span.mean():.6f} vs {nbar:.6f}; qacc span {rng_half:.3f} vs {rng_ord:.3f} periods ordinary")
    z = dsm_run(dict(p, order=0, half=1))
    pre = dsm_run(dict(p, half=1, phase=1 / 3))
    check("1c order 0 counts whole periods; phase preload is a pure shift",
          np.all(z["N"] == 43) and np.all(z["qacc"] == 0)
          and abs(np.ptp(pre["qacc"]) - rng_half) < 0.02 and abs(pre["qacc"].mean() - new["qacc"].mean()) < 0.02,
          f"order 0 end phases {set(z['N'].tolist())}; preload span {np.ptp(pre['qacc']):.3f}, "
          f"mean {pre['qacc'].mean():+.3f} vs {new['qacc'].mean():+.3f}")


# ------------------------------------------------------------------ 2. alignment, noise off, open loop
def nbar_half(n_int, frac, bits=16):
    two = 2 * frac
    return n_int + (math.floor(two) + round((two - math.floor(two)) * 2 ** bits) / 2 ** bits) / 2


def align(style, duty, gdc):
    """PD time error (s) per cycle and the h flag of the edge the PD read, open loop, noise off."""
    nb = nbar_half(43, 0.3)
    f0 = nb * FREF
    T = 1 / f0
    fsr = 1.25 * T
    dtc = ("dtc", "dtc", {"fsr": fsr, "bits": 30, "gain": T / fsr, "offset": 0.5, "a2": 0.0, "a3": 0.0})
    lms = ("lms", "lms", {"mu1": 0.0, "g1_0": 1.0, "gdc_0": gdc, "start": 0})
    common = [("ref", "reference", {"pn_dbc": -400}), dtc, lms,
              ("dsm", "dsm", {"n_int": 43, "frac": 0.3, "order": 2, "bits": 16, "half": 1}),
              ("pref", "probe", {}), ("pdiv", "probe", {})]
    wires = [("ref.t", "dtc.t"), ("lms.d", "dtc.code"), ("dtc.t_d", "pref.t")]
    if style == "divider":
        blocks = common + [("osc", "vco", {"f0": f0, "jitter": 0.0, "duty": duty}), ("div", "divider", {})]
        wires += [("osc.clk", "div.clk"), ("dsm.N", "div.N"), ("dsm.qacc", "lms.qacc"), ("div.h", "lms.h"),
                  ("div.div", "pdiv.t")]
        hkey = "div.h"
    else:
        blocks = common + [("div", "lf_vco", {"f0": f0, "jitter": 0.0, "duty": duty})]
        wires += [("dsm.N", "div.N"), ("dsm.qnext", "lms.qacc"), ("div.h", "lms.h"), ("div.t", "pdiv.t")]
        hkey = "div.h"
    r = run(diagram(blocks, wires, 20_000), LIB)
    err = np.asarray(r.signals["pdiv.x"]) - np.asarray(r.signals["pref.x"])
    h = np.asarray(r.signals[hkey])
    if style == "divider":                       # registered: the PD reads the edge (and flag) made last cycle
        h = np.concatenate([[0], h[:-1]])
    return err[1000:], h[1000:], T


def test_alignment():
    for style in ("divider", "lf_vco"):
        e, h, T = align(style, 0.5, 0.0)
        check(f"2a {style}: duty 0.5, flat PD error", np.ptp(e) < 1e-16, f"peak-to-peak {np.ptp(e) * 1e15:.3f} fs")
        D = 0.47
        e, h, T = align(style, D, 0.0)
        lev1, lev0 = e[h == 1].mean(), e[h == 0].mean()
        step = lev1 - lev0
        flat = np.ptp(e - step * h)
        check(f"2b {style}: duty {D}, two levels (D - 0.5) T apart, following h",
              abs(step / ((D - 0.5) * T) - 1) < 1e-6 and flat < 1e-16 and 0.2 < h.mean() < 0.8,
              f"step {step * 1e15:.4f} fs vs (D-0.5)T = {(D - 0.5) * T * 1e15:.4f} fs; residual {flat * 1e15:.3f} fs; "
              f"{h.mean() * 100:.0f} % of edges falling")
        e, h, T = align(style, D, D - 0.5)
        check(f"2c {style}: gdc preset to D - 0.5 = {D - 0.5:+.2f}, flat again", np.ptp(e) < 1e-16,
              f"peak-to-peak {np.ptp(e) * 1e15:.3f} fs")


# ------------------------------------------------------------------ 3. closed loop with the example
def example():
    return json.loads((ROOT / "examples" / "bbpd_dpll_rr.json").read_text())


def blk(d, bid):
    return next(b for b in d["blocks"] if b["id"] == bid)["params"]


def closed(d):
    r = run(d, LIB)
    s = {k: np.asarray(v) for k, v in r.signals.items()}
    f, L, jit, f0 = phase_noise(r.edges["div"], 1e4, 1e8)
    return s, jit


def residual(d, g1, g2, g3, gdc, q, h):
    """Open-loop DTC error (s) for codes q, flags h, with the given coefficients: DTC delay minus its target."""
    dt, osc = blk(d, "dtc"), blk(d, "dco")
    T = 1 / osc["f0"]
    m2, m4 = np.mean(q ** 2), np.mean(q ** 4)
    code = g1 * q + g2 * (q ** 2 - m2) + g3 * (q ** 3 - (m4 / m2) * q) + gdc * h
    x = dt["gain"] * code + dt["offset"]
    delay = (x + dt["a2"] * x ** 2 + dt["a3"] * x ** 3) * dt["fsr"]
    target = (q + (osc["duty"] - 0.5) * h) * T
    r = delay - target
    return r - r.mean()


def test_closed_loop():
    d = example()
    s, jit_full = closed(d)
    n = len(s["lms.g1"])
    tail = slice(int(0.8 * n), n)
    last, before = slice(int(0.9 * n), n), slice(int(0.8 * n), int(0.9 * n))
    drift = {}
    for g in ("g1", "g2", "g3", "gdc"):
        tr = s[f"lms.{g}"]
        total = abs(tr[last].mean() - tr[blk(d, "lms")["start"]]) + 1e-30
        drift[g] = abs(tr[last].mean() - tr[before].mean()) / total
    check("3a every LMS coefficient settles (no drift)", all(v < 0.10 for v in drift.values()),
          ", ".join(f"{g} {s['lms.' + g][last].mean():+.5f} (drift {drift[g] * 100:.1f} % of its move)" for g in drift))
    duty = blk(d, "dco")["duty"]
    g1, g2, g3, gdc = (float(s[f"lms.{g}"][last].mean()) for g in ("g1", "g2", "g3", "gdc"))
    want = (duty - 0.5) * g1
    check("3b gdc settles at (duty - 0.5) * g1", abs(gdc / want - 1) < 0.10, f"gdc {gdc:+.5f} vs {want:+.5f}")
    q, h = s["dsm.qacc"][tail], np.concatenate([[0], s["div.h"][:-1]])[tail]
    r_full = residual(d, g1, g2, g3, gdc, q, h)
    r_gain = residual(d, g1, 0.0, 0.0, 0.0, q, h)
    ratio = np.std(r_gain) / np.std(r_full)
    check("3c open-loop DTC residual at least 10x smaller than gain-only", ratio > 10,
          f"rms {np.std(r_full) * 1e15:.2f} fs vs {np.std(r_gain) * 1e15:.2f} fs gain-only ({ratio:.0f}x)")
    r_nodc = residual(d, g1, g2, g3, 0.0, q, h * 0)          # duty corrected exactly: isolates the INL part
    r_noinl = residual(d, g1, 0.0, 0.0, 0.0, q, h * 0)
    ratio_inl = np.std(r_noinl) / np.std(r_nodc)
    check("3e the INL terms alone cut the INL residual at least 3x (second and third order)", ratio_inl > 3,
          f"INL residual rms {np.std(r_nodc) * 1e15:.2f} fs with g2, g3 vs {np.std(r_noinl) * 1e15:.2f} fs "
          f"without ({ratio_inl:.1f}x)")
    dg = copy.deepcopy(d)
    blk(dg, "lms").update(mu2=0.0, mu3=0.0, mudc=0.0)
    _, jit_gain = closed(dg)
    check("3d closed-loop jitter lower with full calibration", jit_full < jit_gain,
          f"{jit_full * 1e15:.1f} fs vs {jit_gain * 1e15:.1f} fs gain-only")


# ------------------------------------------------------------------ 4. closed loop, sampling PLL (lf_vco)
def sampling_rr(mudc):
    """Reference-sampling PLL on lf_vco with range reduction and a 47 % duty VCO; a BBPD in parallel with the
    sampler gives the LMS its sign."""
    nb = nbar_half(43, 0.3)
    f0 = nb * FREF
    T = 1 / f0
    fsr = 1.25 * T
    blocks = [("ref", "reference", {"pn_dbc": -150.0}),
              ("dtc", "dtc", {"fsr": fsr, "bits": 12, "gain": T / fsr, "offset": 0.5, "a2": 0.0, "a3": 0.0}),
              ("spd", "spd", {"amp": 0.5, "cs": 1e-11}),
              ("gm", "gm", {"gm": 1e-3, "imax": 1e-2}),
              ("vco", "lf_vco", {"r": 1290.0, "c1": 3.29e-10, "c2": 2.06e-11, "f0": f0, "kvco": 100e6,
                                 "jitter": 2e-15, "duty": 0.47}),
              ("dsm", "dsm", {"n_int": 43, "frac": 0.3, "order": 2, "bits": 16, "half": 1}),
              ("bbpd", "bbpd", {}),
              ("lms", "lms", {"mu1": 2 ** -12, "mudc": mudc, "g1_0": 1.0, "start": 5000})]
    wires = [("ref.t", "dtc.t"), ("dtc.t_d", "spd.ref"), ("vco.t", "spd.div"), ("spd.v", "gm.v"),
             ("gm.i", "vco.i"), ("dsm.N", "vco.N"), ("dsm.qnext", "lms.qacc"), ("vco.h", "lms.h"),
             ("lms.d", "dtc.code"), ("dtc.t_d", "bbpd.ref"), ("vco.t", "bbpd.div"), ("bbpd.e", "lms.e")]
    r = run(diagram(blocks, wires, 150_000, pn=30_000), LIB)
    s = {k: np.asarray(v) for k, v in r.signals.items()}
    f, L, jit, f0m = phase_noise(r.edges["vco"], 1e4, 1e8)
    return s, jit


def test_sampling_closed_loop():
    s, jit_on = sampling_rr(2 ** -12)
    n = len(s["lms.gdc"])
    g1, gdc = s["lms.g1"][int(0.9 * n):].mean(), s["lms.gdc"][int(0.9 * n):].mean()
    want = (0.47 - 0.5) * g1
    _, jit_off = sampling_rr(0.0)
    check("4 lf_vco loop: gdc settles at (duty - 0.5) * g1 and lowers the jitter",
          abs(gdc / want - 1) < 0.10 and jit_on < jit_off,
          f"gdc {gdc:+.5f} vs {want:+.5f}; jitter {jit_on * 1e15:.1f} fs vs {jit_off * 1e15:.1f} fs without it")


if __name__ == "__main__":
    test_dsm()
    test_alignment()
    if (ROOT / "examples" / "bbpd_dpll_rr.json").exists():
        test_closed_loop()
    test_sampling_closed_loop()
    print("all passed" if not FAIL else f"{len(FAIL)} failed: {', '.join(FAIL)}")
    raise SystemExit(1 if FAIL else 0)
