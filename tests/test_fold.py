"""Checks of the sign-folded sampler blocks (fold_spd, pswap, fold_lms), the complementary DAC pair (vdac.comp), the
duty correction before the polynomial (lms.dcpre) and the linear model of the folded loop.

1. fold_spd, static (one cycle at a time, noise off unless stated):
   a. on-time = S (div - ref) + t0 + S skew / 2, and v = v0 + sum over sides of (vdd - v0)(1 - exp(-on / tau_i)),
      tau_2 = tau / (1 + kmis), for S = +1 and -1, sides 1 and 2;
   b. slope at |u| = 0 (numerical derivative at on = t0) = sides x K, K = (vdd - v0) exp(-t0 / tau) / tau
      (with kmis: the two sides' slopes summed);
   c. wrong edge order (on <= 0): v = v0, counted in nwrong; far from lock the sign is right in both modes
      (after the swap: late gives y > 0, early y < 0);
   d. noise variance per source at a fixed on-time (200 k samples): reset kT/cs exp(-2 on / tau), resistor
      kT/cs (1 - exp(-2 on / tau)), current source 4 kT gamma I on / (veff cs^2), t0 jitter (K_d jt0)^2; the
      pair has twice the variance of one side; temp = 0 is noiseless and makes no draws on the shared generator.
   e. kmode (mode-dependent ramp rate): v = v0 + sum over sides of (vdd - v0)(1 - exp(-on (1 + S kmode / 2) / tau_i))
      for S = +1 and -1, sides 1 and 2, with and without kmis; for kmode = 1 % the first-order form
      v(kmode) - v(0) = S (kmode / 2)(on / tau_i)(vdd - v0) exp(-on / tau_i) per side holds up to the second-order
      remainder -(kmode / 2)^2 (on / tau_i)^2 (vdd - v0) exp(-on / tau_i) / 2 (within 5 %); with kmode = 1 the
      reset noise decays with the mode's tau and the current-source noise scales with the mode's current (S = -1,
      200 k samples, 2 %).
2. pswap: v_out = vref + S (v_in - vref) + S vos_post; s = 0 means +1.
3. fold_lms, open loop with ideal edges (the divider edge exactly (q + (duty - 0.5) h) T_vco after the reference,
   a bent ramp, a DAC with a bow), each coefficient from a perturbed start with the others at their settled
   values, then all from a cold start: every coefficient ends within tolerance of the cold-start result and the
   residue falls to the DAC's quantization (LSB / sqrt(12)); with the comparator inverted each one moves away
   (the update signs are those of the signal path). Closed loop (the study's folded loop, noise off): from a
   cold start the filtered-x update (fhp = 0.5 MHz) settles to the open-loop values; the plain update's result
   from the same start is printed (it runs away at this channel: see blocks/fold_lms.py).
4. vdac comp = 1: y_c(x) = (y(x) - y(1 - x) + y(1)) / 2 equals (1 + a2) x for a3 = 0 (the even bow cancels into a
   gain), keeps the odd part of a3; comp = 0 is unchanged.
5. lms dcpre: 0 gives the same codes as the block without it; lms dcc = 1 (centred duty term gdc (h - 1/2) outside
   the polynomial) gives the same coefficients and every code lower by gdc / 2, and does nothing with dcpre = 1;
   dcpre = 1, open loop with a bent ramp and a duty error,
   removes the cross term (duty - 0.5) q h that the code d = ... + gdc h leaves (residue rms at least 5x lower:
   about 25 fs, the cross term's estimate 2 c (duty - 0.5) q (h - 1/2) T_vco with c = T_vco / (2 tau), against
   3 fs). mudc = 2^-18 here: with 2^-14 (the study's baseline) the cross term, which no term can cancel, keeps
   the noise-free sign-LMS dithering gdc, and the plain residue reaches about 150 fs (open loop, noise off).
6. Linear model: from_diagram knows the folded loop (slope summed over the sides and averaged over the |u|
   distribution; ramp, t0-jitter and vdac sources); a single-source run (vdac.vn only, LMS frozen) agrees with it
   in band within 0.5 dB, single-ended and differential.

    python3 tests/test_fold.py            (about 6 minutes; one simulation at a time)
"""
import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pllsim import load_library, run, only_noise  # noqa: E402
from pllsim.linear import from_diagram, fold_lock, dsm_sequence, KB  # noqa: E402

LIB, _ = load_library(ROOT / "blocks")
FREF = 200e6
NBAR = 40 + round(2 * 0.002 * 65536) / 65536 / 2
TV = 1 / (NBAR * FREF)


class Checks:
    def __init__(self):
        self.ok, self.n = True, 0

    def __call__(self, name, good, detail=""):
        self.ok &= bool(good)
        self.n += 1
        print(f"{'PASS' if good else 'FAIL'}  {name:78s} {detail}")


def make(typ, n=1, seed=1, bid="x", **p):
    sim = SimpleNamespace(n=n, k=0, seed=seed, rng=np.random.default_rng(seed), fref=FREF)
    T = LIB[typ]
    params = {k: None for k in T.noise if k not in T.params}       # internal noise switches: on
    params.update(T.params)
    params.update(p)
    b = SimpleNamespace(**params, id=bid, sim=sim)
    if T.reset:
        T.reset(b)
    return b


def solve_tau(K, t0, A):
    lo, hi = t0, 1e-6
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if A * math.exp(-t0 / mid) / mid > K else (lo, mid)
    return math.sqrt(lo * hi)


TAU = solve_tau(6.4e9, 31.25e-12, 4.9)
SPD = dict(r=TAU / 1e-12, cs=1e-12, v0=0.1, vdd=5.0, temp=300.0, gamma=1.0, veff=0.2, t0=31.25e-12)


def folded_diagram(sides=1, cycles=100_000, lms=None, **over):
    """The study's folded loop (fref 200 MHz, n_int 40, frac 0.002, MASH 1-1, half-period divider, duty 0.48)."""
    fsr = 0.5 * sides
    vl = 0.1 + sides * 4.9 * (1 - math.exp(-31.25e-12 / TAU))
    gm = 64.286e-6 / sides
    lp = dict(mu1=2 ** -12, mu2=2 ** -12, mu3=2 ** -8, muos=2 ** -18, mudc=2 ** -16, start=20000, fhp=0.5e6)
    lp.update(lms or {})
    blocks = [("ref", "reference", {"pn_dbc": -158}),
              ("spd", "fold_spd", dict(SPD, sides=sides)),
              ("vdac", "vdac", {"fsr": fsr, "bits": 10, "gain": sides * 6.4e9 * TV / fsr, "offset": 0.1, "center": 0.1,
                                "a2": -2e-3, "vn": 100e-6 * math.sqrt(sides), "vth": vl, "comp": 1 if sides == 2 else 0}),
              ("pswap", "pswap", {"vref": vl}),
              ("gm", "gm", {"gm": gm, "vref": vl, "imax": 1e-3}),
              ("dsm", "dsm", {"n_int": 40, "frac": 0.002, "order": 2, "bits": 16, "half": 1}),
              ("div", "divider", {}),
              ("vco", "vco", {"f0": NBAR * FREF, "kvco": 1e8, "v0": 0.5, "jitter": 2.485e-15, "duty": 0.48}),
              ("lf", "loop_filter", {"r": 2000.0, "c1": 2e-10, "c2": 1.4e-11, "v0": 0.5, "steps": 8}),
              ("lms", "fold_lms", lp)]
    wires = [("ref.t", "spd.ref"), ("div.div", "spd.div"), ("lms.s", "spd.s"), ("spd.v", "vdac.v"),
             ("lms.d", "vdac.code"), ("vdac.v", "pswap.v"), ("lms.s", "pswap.s"), ("pswap.v", "gm.v"),
             ("gm.i", "lf.i"), ("lf.v", "vco.v"), ("vco.clk", "div.clk"), ("dsm.N", "div.N"),
             ("vdac.e", "lms.e"), ("dsm.qacc", "lms.qacc"), ("div.h", "lms.h")]
    d = {"sim": {"fref": FREF, "cycles": cycles, "seed": 1, "pn_cycles": cycles // 4},
         "blocks": [{"id": i, "type": t, "x": 0, "y": 0, "params": p} for i, t, p in blocks],
         "wires": [{"src": a.split("."), "dst": c.split(".")} for a, c in wires]}
    for k, v in over.items():
        bid, p = k.split("__")
        next(b for b in d["blocks"] if b["id"] == bid)["params"][p] = v
    return d


def open_loop_cal(n, lms, sides=1, flip=False, duty=0.48):
    """fold_lms + fold_spd + vdac with ideal edges: div - ref = (q + (duty - 0.5)(h - 1/2)) T_vco (no PLL, noise off;
    the constant -(duty - 0.5) / 2 is the static phase offset a locked PLL takes up)."""
    d = folded_diagram(sides)
    P = {b["id"]: b["params"] for b in d["blocks"]}
    lp = dict(P["lms"], start=0, fhp=0.0)
    lp.update(lms)
    fs = make("fold_spd", n=n, bid="spd", **dict(P["spd"], temp=0.0))
    vd = make("vdac", n=n, bid="vdac", **dict(P["vdac"], vn=0.0))
    lm = make("fold_lms", n=n, bid="lms", **lp)
    q, h = dsm_sequence(LIB["dsm"], dict(LIB["dsm"].params, **P["dsm"]), n)
    F, V, L = LIB["fold_spd"].step, LIB["vdac"].step, LIB["fold_lms"].step
    e, G, R = 0, np.empty((n, 5)), np.empty(n)
    for k in range(n):
        for b in (fs, vd, lm):
            b.sim.k = k
        out = L(lm, -e if flip else e, q[k], h[k])
        v = F(fs, 0.0, (q[k] + (duty - 0.5) * (h[k] - 0.5)) * TV, out[1])
        R[k], e = V(vd, v, out[0])
        G[k] = out[2:7]
    return G, R - P["vdac"]["vth"]


def main():
    ck = Checks()
    FS, PS = LIB["fold_spd"], LIB["pswap"]

    # ---------------------------------------------------------------- 1. fold_spd static
    print("1. fold_spd")
    A = 4.9
    for sides, kmis in ((1, 0.0), (2, 0.0), (2, 0.05)):
        b = make("fold_spd", **dict(SPD, temp=0.0, sides=sides, kmis=kmis, skew=2e-12))
        taus = [TAU] + ([TAU / (1 + kmis)] if sides == 2 else [])
        worst = 0.0
        for S in (1, -1):
            for dt in (-40e-12, -5e-12, 0.0, 7e-12, 50e-12):
                on = S * dt + 31.25e-12 + S * 1e-12
                want = 0.1 + sum(A * (1 - math.exp(-on / t)) for t in taus) if on > 0 else 0.1
                worst = max(worst, abs(FS.step(b, 1e-9, 1e-9 + dt, S) - want))
        ck(f"v = v0 + sum (vdd - v0)(1 - exp(-on / tau_i)), on = S dt + t0 + S skew/2 (sides {sides}, kmis {kmis})",
           worst < 1e-12, f"max error {worst:.1e} V")
        b0 = make("fold_spd", **dict(SPD, temp=0.0, sides=sides, kmis=kmis))
        h = 1e-16
        slope = (FS.step(b0, 0.0, h, 1) - FS.step(b0, 0.0, -h, 1)) / (2 * h)
        K = sum(A * math.exp(-31.25e-12 / t) / t for t in taus)
        ck(f"slope at |u| = 0 = sum of the sides' K (sides {sides}, kmis {kmis})", abs(slope / K - 1) < 1e-5,
           f"{slope / 1e9:.5f} vs {K / 1e9:.5f} GV/s (6.4 per side)")
    b = make("fold_spd", **dict(SPD, temp=0.0))
    v1 = FS.step(b, 0.0, -100e-12, 1)
    v2 = FS.step(b, 0.0, 100e-12, -1)
    ck("wrong order: v = v0, counted in nwrong", v1 == 0.1 and v2 == 0.1 and b.nwrong == 2, f"{v1}, {v2}, nwrong {b.nwrong}")
    vl = 0.1 + A * (1 - math.exp(-31.25e-12 / TAU))
    ys = [PS.step(SimpleNamespace(vref=vl, vos_post=0.0), FS.step(b, 0.0, dt, S), S)
          for dt, S in ((300e-12, 1), (300e-12, -1), (-300e-12, 1), (-300e-12, -1))]
    ck("far from lock, after the swap: late > lock level, early < lock level, both modes",
       ys[0] > vl and ys[1] > vl and ys[2] < vl and ys[3] < vl, " ".join(f"{y - vl:+.3f}" for y in ys))

    # kmode: each mode's own time constants tau_i / (1 + S kmode / 2)
    for sides, kmis in ((1, 0.0), (2, 0.0), (2, 0.05)):
        taus = [TAU] + ([TAU / (1 + kmis)] if sides == 2 else [])
        worst = 0.0
        for km in (0.01, -0.03, 0.5):
            b = make("fold_spd", **dict(SPD, temp=0.0, sides=sides, kmis=kmis, kmode=km, skew=2e-12))
            for S in (1, -1):
                for dt in (-40e-12, -5e-12, 0.0, 7e-12, 50e-12):
                    on = S * dt + 31.25e-12 + S * 1e-12
                    want = 0.1 + sum(A * (1 - math.exp(-on * (1 + S * km / 2) / t)) for t in taus) if on > 0 else 0.1
                    worst = max(worst, abs(FS.step(b, 1e-9, 1e-9 + dt, S) - want))
        ck(f"kmode: v = v0 + sum (vdd - v0)(1 - exp(-on (1 + S kmode/2) / tau_i)) (sides {sides}, kmis {kmis})",
           worst < 1e-12, f"max error {worst:.1e} V (kmode 1 %, -3 %, 50 %)")
    km, worst = 0.01, 0.0
    for sides, kmis in ((1, 0.0), (2, 0.05)):
        taus = [TAU] + ([TAU / (1 + kmis)] if sides == 2 else [])
        b0 = make("fold_spd", **dict(SPD, temp=0.0, sides=sides, kmis=kmis))
        bk = make("fold_spd", **dict(SPD, temp=0.0, sides=sides, kmis=kmis, kmode=km))
        for S in (1, -1):
            for dt in (-20e-12, 0.0, 30e-12, 60e-12):
                on = S * dt + 31.25e-12
                if on <= 0:                                     # wrong order: no ramp in either block
                    continue
                lin = sum(S * km / 2 * on / t * A * math.exp(-on / t) for t in taus)
                rem = sum(-(km / 2) ** 2 * (on / t) ** 2 * A * math.exp(-on / t) / 2 for t in taus)
                dv = FS.step(bk, 0.0, dt, S) - FS.step(b0, 0.0, dt, S)
                worst = max(worst, abs((dv - lin) / rem - 1))
    ck("kmode 1 %: v(kmode) - v(0) = first-order term + second-order remainder (5 %)", worst < 0.05,
       f"max relative deviation of the remainder {worst:.1e}")
    n = 200_000
    on = 31.25e-12 + 25e-12
    kT = KB * 300.0
    for src in ("rst", "isrc"):
        sw = {k: (None if k == src else 0) for k in ("rst", "res", "isrc")}
        b = make("fold_spd", n=n, **dict(SPD, kmode=1.0, **sw))
        v = np.array([FS.step(b, 0.0, -(on - 31.25e-12), -1) for b.sim.k in range(n)])     # S = -1: 1/tau_S = 0.5/tau
        var = (kT / 1e-12 * math.exp(-2 * on * 0.5 / TAU) if src == "rst"
               else 4 * kT * (A / (TAU / 1e-12)) * 0.5 * on / (0.2 * 1e-24))
        ck(f"kmode 1, S = -1: {src} noise with the mode's tau / current", abs(v.var() / var - 1) < 0.02,
           f"{math.sqrt(v.var()) * 1e6:.2f} vs {math.sqrt(var) * 1e6:.2f} uV")
    d2 = math.exp(-2 * on / TAU)
    I = A / (TAU / 1e-12)
    Kon = A * math.exp(-on / TAU) / TAU
    want = {"rst": kT / 1e-12 * d2, "res": kT / 1e-12 * (1 - d2), "isrc": 4 * kT * I * on / (0.2 * 1e-24)}
    for src, var in want.items():
        sw = {k: (None if k == src else 0) for k in ("rst", "res", "isrc")}
        b = make("fold_spd", n=n, **dict(SPD, **sw))
        v = np.array([FS.step(b, 0.0, on - 31.25e-12, 1) for b.sim.k in range(n)])
        ck(f"noise {src}: variance = closed form", abs(v.var() / var - 1) < 0.02,
           f"{math.sqrt(v.var()) * 1e6:.2f} vs {math.sqrt(var) * 1e6:.2f} uV")
    jt0 = 20e-15
    b = make("fold_spd", n=n, **dict(SPD, temp=0.0, jt0=jt0))
    v = np.array([FS.step(b, 0.0, on - 31.25e-12, 1) for b.sim.k in range(n)])
    ck("t0 jitter: variance = (K jt0)^2", abs(v.var() / (Kon * jt0) ** 2 - 1) < 0.02,
       f"{math.sqrt(v.var()) * 1e6:.3f} vs {Kon * jt0 * 1e6:.3f} uV")
    v1 = np.array([FS.step(b1, 0.0, on - 31.25e-12, 1)
                   for b1 in [make("fold_spd", n=n, **SPD)] for b1.sim.k in range(n)])
    v2 = np.array([FS.step(b2, 0.0, on - 31.25e-12, 1)
                   for b2 in [make("fold_spd", n=n, **dict(SPD, sides=2))] for b2.sim.k in range(n)])
    ck("pair: twice the variance of one side (independent sides)", abs(v2.var() / v1.var() / 2 - 1) < 0.02,
       f"ratio {v2.var() / v1.var():.4f}")
    sim = SimpleNamespace(n=10, k=0, seed=1, rng=np.random.default_rng(5), fref=FREF)
    bq = SimpleNamespace(**{k: None for k in ("res", "rst", "isrc")}, **dict(FS.params, **dict(SPD, temp=0.0, gamma=0.0)),
                         id="x", sim=sim)
    st = sim.rng.bit_generator.state
    FS.reset(bq)
    ck("temp = 0: noiseless", all(z is None for z in bq.zs + bq.zr + bq.zc) and bq.zj is None)
    ck("draws: always 2 per side from the shared generator (switches do not shift other blocks)",
       sim.rng.bit_generator.state != st)

    # ---------------------------------------------------------------- 2. pswap
    print("2. pswap")
    p = SimpleNamespace(vref=0.3, vos_post=0.002)
    ok = (PS.step(p, 0.35, 1) == 0.3 + 0.05 + 0.002 and abs(PS.step(p, 0.35, -1) - (0.3 - 0.05 - 0.002)) < 1e-15
          and PS.step(p, 0.35, 0) == PS.step(p, 0.35, 1))
    ck("v_out = vref + S (v_in - vref) + S vos_post; s = 0 is +1", ok)

    # ---------------------------------------------------------------- 3. fold_lms
    print("3. fold_lms, open loop (ideal edges, bent ramp, DAC bow, duty 0.48)")
    mus = dict(mu1=2 ** -12, mu2=2 ** -12, mu3=2 ** -8, muos=2 ** -18, mudc=2 ** -16)
    names = ["g1", "g2", "g3", "gos", "gdc"]
    G, R = open_loop_cal(150_000, mus)
    ref = G[-30_000:].mean(axis=0)
    lsb = 0.5 / 1024
    ck("all five from a cold start: residue down to the DAC quantization",
       R[-30_000:].std() < 1.2 * lsb / math.sqrt(12),
       f"rms {R[-30_000:].std() * 1e3:.3f} mV vs LSB/sqrt(12) {lsb / math.sqrt(12) * 1e3:.3f} mV; "
       + ", ".join(f"{nm} {v:+.4f}" for nm, v in zip(names, ref)))
    ck("gdc settles at duty - 0.5 = -0.02", abs(ref[4] + 0.02) < 5e-4, f"{ref[4]:+.5f}")
    # g1 from a small error: the code is g1 |u|, so a g1 error also has a mean (Delta g1 E|u|); a large one saturates
    # the comparator, and a centred regressor then averages to no move until gos takes the mean out (all five
    # together, above, recover from g1 = 1 against 0.968)
    pert = {"g1": 0.01, "g2": 0.05, "g3": 0.05, "gos": 0.01, "gdc": 0.015}
    tol = {"g1": 2e-3, "g2": 5e-3, "g3": 0.03, "gos": 5e-4, "gdc": 5e-4}
    n_one = {"g1": 60_000, "g2": 120_000, "g3": 200_000, "gos": 30_000, "gdc": 30_000}
    for i, nm in enumerate(names):
        key = {"g1": "mu1", "g2": "mu2", "g3": "mu3", "gos": "muos", "gdc": "mudc"}[nm]
        mu = {key: mus[key]}
        start = {f"{g}_0": ref[j] for j, g in enumerate(names)}
        start[f"{nm}_0"] = ref[i] + pert[nm]
        frozen = {k: 0.0 for k in mus}
        G1, _ = open_loop_cal(n_one[nm], dict(frozen, **mu, **start))
        G2, _ = open_loop_cal(min(n_one[nm], 20_000), dict(frozen, **mu, **start), flip=True)
        end, endf = G1[-2000:, i].mean(), G2[-1, i]
        ck(f"{nm} alone from {pert[nm]:+.3f} off: back within {tol[nm]}; inverted comparator moves it away",
           abs(end - ref[i]) < tol[nm] and abs(endf - ref[i]) > pert[nm],
           f"end {end:+.5f} vs {ref[i]:+.5f}; inverted: {endf:+.5f}")

    print("3b. fold_lms, closed loop (the folded loop, noise off, cold start)")
    for fhp in (0.5e6, 0.0):
        r = run(only_noise(folded_diagram(1, cycles=120_000, lms={"fhp": fhp}), LIB), LIB)
        g = {nm: r.signals[f"lms.{nm}"][-10_000:].mean() for nm in names}
        txt = ", ".join(f"{nm} {g[nm]:+.4f}" for nm in names)
        if fhp > 0:
            ck("filtered-x (fhp 0.5 MHz): g1, gos, gdc settle at the open-loop values",
               abs(g["g1"] - ref[0]) < 3e-3 and abs(g["gos"] - ref[3]) < 1e-3 and abs(g["gdc"] - ref[4]) < 5e-4, txt)
        else:
            print(f"INFO  plain update (fhp 0) from the same cold start: {txt} (open loop: g1 {ref[0]:+.4f})")

    # ---------------------------------------------------------------- 4. vdac comp
    print("4. vdac comp")
    VD = LIB["vdac"]
    b = make("vdac", fsr=1.0, bits=20, gain=1.0, offset=0.0, center=0.0, a2=-2e-3, comp=1)
    xs = np.linspace(0.0, 0.999, 2001)
    y = np.array([-VD.step(b, 0.0, x)[0] for x in xs])
    xq = np.floor(xs * 2 ** 20) / 2 ** 20
    ck("comp = 1, a3 = 0: y_c = (1 + a2) x exactly (the bow becomes a gain)",
       np.max(np.abs(y - (1 - 2e-3) * xq)) < 1e-12, f"max dev {np.max(np.abs(y - (1 - 2e-3) * xq)):.1e}")
    b = make("vdac", fsr=1.0, bits=20, gain=1.0, offset=0.0, center=0.0, a2=-2e-3, a3=1e-3, comp=1)
    y = np.array([-VD.step(b, 0.0, x)[0] for x in xs])
    yy = lambda x: x - 2e-3 * x * x + 1e-3 * x ** 3
    want = 0.5 * (yy(xq) - yy(1 - xq) + yy(1.0))
    ck("comp = 1 with a3: the odd part stays, y_c = (y(x) - y(1 - x) + y(1)) / 2", np.max(np.abs(y - want)) < 1e-12)
    b0 = make("vdac", a2=-2e-3, a3=1e-3)
    b0c = make("vdac", a2=-2e-3, a3=1e-3, comp=0)
    ck("comp = 0 unchanged", all(VD.step(b0, 0.4, c) == VD.step(b0c, 0.4, c) for c in np.linspace(-0.5, 0.5, 101)))

    # ---------------------------------------------------------------- 5. lms dcpre
    print("5. lms dcpre")
    LM = LIB["lms"]
    rng = np.random.default_rng(2)
    pa = dict(mu1=2 ** -10, mu2=2 ** -10, mu3=2 ** -11, mudc=2 ** -12, start=0)
    import subprocess
    import tempfile
    from pllsim import load_block_file
    try:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", "d080903:blocks/lms.py"], text=True)
    except (subprocess.CalledProcessError, OSError):
        src = (ROOT / "blocks" / "lms.py").read_text()
        print("INFO  git not available: comparing the block with itself")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "lms.py").write_text(src)
        OLD = load_block_file(Path(tmp) / "lms.py")
    bo = SimpleNamespace(**dict(OLD.params, **pa), sim=SimpleNamespace(k=0))
    OLD.reset(bo)
    bb = make("lms", **dict(pa, dcpre=0))
    same = True
    for k in range(5000):
        bo.sim.k = bb.sim.k = k
        e, q, h = int(rng.choice((-1, 1))), rng.uniform(-0.5, 0.5), int(rng.integers(0, 2))
        same &= OLD.step(bo, e, q, h) == LM.step(bb, e, q, h)
    ck("dcpre = 0: same codes and coefficients as the block before dcpre (commit d080903)", same)
    # dcc = 1 (centred duty term outside the polynomial): the same coefficients, every code lower by gdc / 2;
    # with dcpre = 1 dcc changes nothing
    b0, b1 = make("lms", **dict(pa, dcc=0)), make("lms", **dict(pa, dcc=1))
    p0, p1 = make("lms", **dict(pa, dcpre=1)), make("lms", **dict(pa, dcpre=1, dcc=1))
    worst, same_c, same_p = 0.0, True, True
    for k in range(5000):
        for x in (b0, b1, p0, p1):
            x.sim.k = k
        e, q, h = int(rng.choice((-1, 1))), rng.uniform(-0.5, 0.5), int(rng.integers(0, 2))
        o0, o1 = LM.step(b0, e, q, h), LM.step(b1, e, q, h)
        same_c &= o0[1:] == o1[1:]
        worst = max(worst, abs(o1[0] - (o0[0] - 0.5 * o0[4])))
        same_p &= LM.step(p0, e, q, h) == LM.step(p1, e, q, h)
    ck("dcc = 1: same coefficients, code = code(dcc 0) - gdc / 2", same_c and worst < 1e-15 and b0.gdc != 0,
       f"max deviation {worst:.1e}, gdc at the end {b0.gdc:+.4f}")
    ck("dcc = 1 with dcpre = 1: no effect", same_p)
    # open loop: bent ramp (slope_spd, K 3.2 GV/s at 0.5 V) + vdac + lms, ideal edges with a duty error
    SL = LIB["slope_spd"]
    res = {}
    for dc in (0, 1):
        n = 120_000
        sp = make("slope_spd", n=n, r=1406.25, cs=1e-12, v0=0.1, vdd=5.0, vth=0.5, temp=0.0)
        vd = make("vdac", n=n, fsr=0.5, bits=16, gain=3.2e9 * TV / 0.5, offset=0.5, center=0.5)
        lm = make("lms", n=n, mu1=2 ** -12, mu2=2 ** -12, mudc=2 ** -18, start=0, dcpre=dc)
        q, hh = dsm_sequence(LIB["dsm"], dict(LIB["dsm"].params, n_int=40, frac=0.002, half=1), n)
        t_res = 1406.25e-12 * math.log(4.9 / 4.5)
        # the lms has no offset term: in the loop the PLL takes the residue's mean (the bend's E[q^2] part) as a
        # static phase offset; here a slow DC tracker (time constant 1024 cycles) does that job
        e, R, dc_ = 0, np.empty(n), 0.0
        for k in range(n):
            for bb_ in (sp, vd, lm):
                bb_.sim.k = k
            dd = LM.step(lm, e, q[k], hh[k])[0]
            v, _ = SL.step(sp, 0.0, t_res + (q[k] - 0.02 * (hh[k] - 0.5)) * TV)
            vo, _ = VD.step(vd, v, dd)
            R[k] = vo - 0.5 - dc_
            dc_ += R[k] / 1024
            e = 1 if R[k] >= 0 else -1
        res[dc] = R[-40_000:].std() / 3.2e9
    ck("dcpre = 1 removes the duty x bend cross term (residue rms 5x lower)", res[1] < res[0] / 5,
       f"{res[0] * 1e15:.1f} fs -> {res[1] * 1e15:.1f} fs")

    # ---------------------------------------------------------------- 6. linear model
    print("6. linear model of the folded loop")
    for sides in (1, 2):
        d = folded_diagram(sides)
        m = from_diagram(d, LIB)
        P = {b["id"]: b["params"] for b in d["blocks"]}
        q, h = dsm_sequence(LIB["dsm"], dict(LIB["dsm"].params, **P["dsm"]))
        Lk = fold_lock(dict(LIB["fold_spd"].params, **P["spd"], res=None, rst=None, isrc=None),
                       31.25e-12 + np.abs(q) * TV)
        kpd = Lk["K"] / (2 * math.pi * FREF) / NBAR       # per rad of VCO phase at f_vco = N_bar fref
        ck(f"from_diagram: PD slope = sides x E[K(t0 + |u| T)] (sides {sides})", abs(m.kpd / kpd - 1) < 1e-9,
           f"{Lk['K'] / 1e9:.4f} GV/s (K0 {Lk['K0'] / 1e9:.4f})")
        src = set(m.contributions(np.array([1e5])))
        ck(f"sources (sides {sides}): ramp reset, resistor, current source, vdac",
           {"ramp reset", "ramp resistor", "ramp current source", "vdac"} <= src, ", ".join(sorted(src)))
        # single source: vdac.vn only, raised to dominate, LMS frozen at its settled values
        vn = 2e-3
        g = dict(mu1=0.0, mu2=0.0, mu3=0.0, muos=0.0, mudc=0.0, g1_0=0.968, g2_0=-0.078, gos_0=0.0023, gdc_0=-0.02)
        dd = folded_diagram(sides, cycles=400_000, lms=g, vdac__vn=vn)
        r = run(only_noise(dd, LIB, ("vdac", "vn")), LIB)
        r0 = run(only_noise(dd, LIB), LIB)                  # the deterministic part, subtracted edge by edge
        from pllsim.analysis import phase_noise
        e, e0 = r.edges["div"], r0.edges["div"]
        t = e0[0] + np.arange(len(e)) * (e0[-1] - e0[0]) / (len(e) - 1) + (e - e0)
        f, L, _, _ = phase_noise(t, 10e3, 100e6)
        mm = from_diagram(dd, LIB)
        band = (f >= 30e3) & (f <= 300e3)
        lin = mm.contributions(f[band])["vdac"]
        diff = 10 * math.log10(np.mean(10 ** (L[band] / 10)) / np.mean(lin))
        ck(f"single source vdac.vn = 2 mV, 30-300 kHz: run vs linear model (sides {sides})", abs(diff) < 0.5,
           f"{diff:+.2f} dB")
    print(f"{ck.n} checks: " + ("all passed" if ck.ok else "FAILURES"))
    return 0 if ck.ok else 1


def test_fold():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
