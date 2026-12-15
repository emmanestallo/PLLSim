"""Checks of the comparator with threshold servo (blocks/cmp.py), the centred code of fold_lms (centred = 1), the
decision after the polarity swap (fold_lms epost = 1), the linear model with a comparator in the diagram and the
per-mode terms of fold_lms (muh1, muh2, h1_0, h2_0).

1. cmp static: e = pol sgn(v - vth - vos - th_0) (+1 at equality) over a grid of inputs and settings; muth = 0 keeps
   th at th_0; with muth > 0 th follows th + muth c cycle by cycle and the output th is the value used that cycle;
   vn gives that rms at the input (decision rate against Phi); vn = 0 makes no draws on the shared generator, and a
   noiseless comparator hanging off pswap.v leaves every other block of a closed-loop run bit-identical.
2. cmp servo, open loop: a Gaussian input of rms sigma = 1 mV, its mean 3 mV above vth, vos = 2 mV: th settles at
   mean - vth - vos = 1 mV within three standard errors (batch means); the ensemble-averaged response to a small
   step has the time constant 1 / (muth sqrt(2/pi) / sigma) within 15 %.
3. fold_lms centred:
   a. every step size 0, the same inputs (q, h of the study's MASH 1-1 in half-period mode, random decisions):
      d(centred 1, gos_0 + D) - d(centred 0, gos_0) = D - g1_0 m1[k] at every cycle to 1e-12, with m1[k] the
      block's running mean of |u| after cycle k and D = g1_0 mean|u| (the two forms span the same codes; they
      differ only while the running mean settles); with the step sizes on, the coefficients are identical (the
      update does not depend on the form of the code);
   b. the open-loop bench of tests/test_fold.py section 3 with noise on (ramp, current-source and DAC noise, plus a
      white time error of 156 fs rms on the divider edge for the loop's phase error), warm start: corr(g1, gos)
      and std(gos) in steady state, centred 0 against 1: clearly negative for 0, |corr| < 0.2 and a lower
      std(gos) for 1.
4. fold_lms epost with cmp after pswap, closed loop (the folded loop of tests/test_fold.py, noise on, fhp 0.5 MHz,
   warm start, 400 k cycles, the last 100 k analysed; jitter 10 kHz to 100 MHz and spurs from pllsim.report.analyze):
   0. epost = 1 with cmp (vth = pswap.vref, vos = 0, muth = 0) gives coefficients bit-identical to epost = 0 with
      vdac.e (S e_p = e_f exactly when there is no offset and no servo);
   a. zero offsets, servo on (muth 0.5 uV per cycle): settled coefficients equal those of epost = 0 within their
      window spread, jitter within 1 fs;
   b. cmp.vos 5 mV, pswap.vos_post 1 mV, gm.vref + 2 mV, servo on: jitter within 1 fs of (a), no spur 10 dB over
      the floor; settled gos and th against the prediction (gos + vos_post / G_D, th + (dgm - vos));
   c. contrast, epost = 0 with vdac.vth + 0.5 mV (the comparator before the swap, as wired by default): printed;
   d. epost = 1, muth = 0, cmp.vos = 2 mV (no servo): printed.
5. Linear model: from_diagram gives the same loop (fc, phase margin, PD gain, per-source L(f), exactly) with a cmp
   wired from pswap.v, vdac.v or fold_spd.v (folded loop), from vdac.v or slope_spd.v (unfolded vdac loop), and from
   slope_spd.v in examples/rspll_frac_slope.json; there a cmp with vth = slope_spd.vth and no servo, wired to
   lms.e, gives coefficients bit-identical to slope_spd.e.
6. fold_lms per-mode terms:
   a. defaults (muh1 = muh2 = 0, h1_0 = h2_0 = 0): d, s and the five coefficients bit-identical to the block before
      the per-mode terms (commit 3ace050), for centred 0 / 1, epost 0 / 1, fhp 0 / 0.5 MHz, step sizes on, the
      same inputs (q, h of the study's MASH 1-1 in half-period mode, random decisions); h1 = h2 = 0 throughout;
   b. static: every step size 0, h1_0 and h2_0 set: d - d(without) = S (h1_0 b1 + h2_0 b2) at every cycle to 1e-12,
      with b1, b2 from the block's own running moments (centred 0 and 1);
   c. update: each cycle h_i moves by muh_i e_f ph_i, with ph_i last cycle's S b_i (fhp = 0) or S HP(b_i) (fhp > 0,
      two first-order sections recomputed here), e_f = e (epost 0) or S e (epost 1), to 1e-18 (h_i about 1e-3);
   d. open loop on the study's RC ramp (vdd 1.2 V, K_0 6.4 GV/s at t0 31.25 ps, kappa = 0.818; ideal edges, ramp
      and DAC noise off, duty 0.48, DAC scaled with the averaged slope K_d, so G_D = K_d T_vco), a static time error
      eps_0 = 5 mV / K_d on the divider edge plus a white 50 fs rms, cmp after pswap with its servo, epost = 1,
      centred = 1, the five coefficients and the running moments of |u| warm (from a 150 k-cycle run without
      eps_0): h1 and h2 (muh1 2^-15, muh2 2^-12, from 0, 300 k cycles, last 200 k) settle at s_i eps_0 / T_vco
      (s_1 = -0.795, s_2 = +0.321 from the triangular |u| density; within 3 % and 10 %); with the settled
      coefficients frozen and the noise off, the residue after the swap is at the DAC quantization (terms off:
      printed); h1 or h2 alone from a perturbed start returns, and with the comparator inverted moves away.
   e. the same bench with no eps_0 and a mode-dependent ramp rate (fold_spd kmode = 1 %), per-mode terms on (muh1
      2^-15, muh2 2^-12, from 0, 500 k cycles, the last 400 k analysed): after the swap the ramp-rate difference
      leaves (kmode / 2) A_L exp(-kappa a)(t0 / tau + kappa a) without S (A_L = vdd exp(-t0 / tau), a = |u|), and
      with the servo taking its mean, h_i settle at its regression coefficients on b_i divided by G_D = K_d T_vco
      (computed here over the bench's own |u| sequence: h1 = +3.10e-3, h2 = -3.19e-3). Tolerances from the
      coefficient noise: h1 5 % (its 100 k-cycle batch means scatter by about 0.6 % around a 1.5 % low offset that
      does not change with a 16-bit DAC or three times the white time error), h2 15 % (b2 is small, rms 0.0145,
      so h2 wanders slowly: 100 k-cycle batch means scatter by about 5 %). With the settled coefficients frozen and
      the noise off, the residue after the swap returns to the level without mismatch (within 5 %); with the
      per-mode terms off it is larger, sqrt(r_off^2 - r_0^2) equal to the rms of that error (within 10 %).
7. fold_lms per-mode terms in closed loop: the folded loop of tests/test_fold.py on the RC ramp of 6d (DAC scaled with
   K_d, gm scaled to keep the loop gain, ramp noise on, current source off), cmp after pswap with its servo, epost = 1,
   centred = 0, fhp 0.5 MHz, the five coefficients warm (open-loop bench of 6d), adaptation from cycle 50 k,
   500 k cycles, the last 125 k analysed, seed 1; three runs: no offset; gm zero 2 mV above the swap centre with the
   per-mode terms off; the same with them on (muh1 2^-14, muh2 2^-13, from 0).
   a. terms off: a line at 2 alpha f_ref = 799.6 kHz (alpha = 0.002, the first accumulator's sawtooth in half mode)
      over -65 dBc (measured -59.7 dBc) and jitter at least 3 fs above the run without offset (72.0 against 65.9 fs);
   b. terms on: no line there, jitter within 1.5 fs of the run without offset (65.9 fs, +0.04 fs);
   c. terms on: h1, averaged over the last 200 k cycles, within 10 % of s_1 V_g / G_D (G_D = K_d T_vco; measured
      -0.8 %; its 50 k-cycle batch means scatter by about 5 %); h2 is printed (its step size is kept small for the
      jitter, so it wanders by tens of percent over this run).

    python3 tests/test_cmp.py             (about 2.5 minutes; one simulation at a time)
"""
import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pllsim import load_library, run  # noqa: E402
from pllsim.linear import from_diagram, dsm_sequence  # noqa: E402
from pllsim.report import analyze  # noqa: E402
from test_fold import Checks, make, folded_diagram, open_loop_cal, solve_tau, TV, FREF  # noqa: E402

LIB, _ = load_library(ROOT / "blocks")
CMP, FL = LIB["cmp"], LIB["fold_lms"]
FL_TERMS = FL.step.__globals__["terms"]     # fold_lms.terms(b, a): the block's orthogonal terms
NAMES = ["g1", "g2", "g3", "gos", "gdc"]
MUS = dict(mu1=2 ** -12, mu2=2 ** -12, mu3=2 ** -8, muos=2 ** -18, mudc=2 ** -16)


def blk(d, bid):
    return next(b for b in d["blocks"] if b["id"] == bid)


def with_cmp(d, src, lms="lms", wire_e=True, **p):
    """d with a cmp block reading src ("block.port"); wire_e: its e replaces the decision wired to <lms>.e."""
    d = copy.deepcopy(d)
    d["blocks"].append({"id": "cmp", "type": "cmp", "x": 0, "y": 0, "params": p})
    if wire_e:
        d["wires"] = [w for w in d["wires"] if w["dst"] != [lms, "e"]]
        d["wires"].append({"src": ["cmp", "e"], "dst": [lms, "e"]})
    d["wires"].append({"src": src.split("."), "dst": ["cmp", "v"]})
    return d


def settled(r, k0):
    return {nm: (float(r.signals[f"lms.{nm}"][k0:].mean()), float(r.signals[f"lms.{nm}"][k0:].std())) for nm in NAMES}


def report(r, d):
    rep = analyze(r, d, LIB, contrib=False, linear=False)
    worst = max(rep["spurs"], key=lambda s: s[1]) if rep["spurs"] else None
    return rep["jit"], worst


def spur_txt(w):
    return f"{w[1]:.1f} dBc @ {w[0] / 1e3:.0f} kHz" if w else "none 10 dB over the floor"


def open_loop_noisy(n, lms, jit=156e-15, duty=0.48):
    """fold_lms + fold_spd + vdac with ideal edges as test_fold.open_loop_cal, noise on: the ramp's and the DAC's
    noise (own seeds per block) and a white time error of rms jit on the divider edge (the loop's phase error)."""
    d = folded_diagram(1)
    P = {b["id"]: b["params"] for b in d["blocks"]}
    lp = dict(P["lms"], start=0, fhp=0.0)
    lp.update(lms)
    fs = make("fold_spd", n=n, seed=11, bid="spd", **P["spd"])
    vd = make("vdac", n=n, seed=12, bid="vdac", **P["vdac"])
    lm = make("fold_lms", n=n, bid="lms", **lp)
    q, h = dsm_sequence(LIB["dsm"], dict(LIB["dsm"].params, **P["dsm"]), n)
    tj = np.random.default_rng(13).standard_normal(n) * jit
    F, V, L = LIB["fold_spd"].step, LIB["vdac"].step, FL.step
    e, G = 0, np.empty((n, 5))
    for k in range(n):
        for b in (fs, vd, lm):
            b.sim.k = k
        out = L(lm, e, q[k], h[k])
        v = F(fs, 0.0, (q[k] + (duty - 0.5) * (h[k] - 0.5)) * TV + tj[k], out[1])
        _, e = V(vd, v, out[0])
        G[k] = out[2:7]
    return G


# the study's RC ramp (derivation of the range-reduction study, folded single-ended): vdd 1.2 V from 0 V, slope
# K_0 = 6.4 GV/s at t0 = 31.25 ps, so kappa = T_vco / tau = 0.818 and the slope varies by 9 % rms over |u|
RC_T0 = 31.25e-12
RC_TAU = solve_tau(6.4e9, RC_T0, 1.2)
RC_KAP = TV / RC_TAU
RC_E = 8 * (1 / (2 * RC_KAP) - (1 - math.exp(-RC_KAP / 2)) / RC_KAP ** 2)     # E[exp(-kappa a)], a triangular
RC_KD = 6.4e9 * RC_E                                                           # averaged slope K_d (V/s)
RC_VL = 1.2 * (1 - math.exp(-RC_T0 / RC_TAU))                                  # lock level


def rc_slopes():
    """Regression slopes s_1, s_2 of x(a) = exp(-kappa a) / E - 1 on the orthogonal terms b1, b2, with the
    triangular density 8 (1/2 - a) of |u| (MASH 1-1, half-period mode)."""
    a = (np.arange(400_000) + 0.5) / 400_000 * 0.5
    w = 8 * (0.5 - a)
    w /= w.sum()
    x = np.exp(-RC_KAP * a) / RC_E - 1
    b1 = a - w @ a
    a2 = a * a - w @ (a * a)
    b2 = a2 - (w @ (a2 * b1)) / (w @ (b1 * b1)) * b1
    return (w @ (x * b1)) / (w @ (b1 * b1)), (w @ (x * b2)) / (w @ (b2 * b2))


def open_loop_rc(n, lms, eps0, jit=0.0, flip=False, duty=0.48, mom=None, kmode=0.0):
    """fold_lms (epost = 1, centred = 1, plain update) + fold_spd on the study's RC ramp + vdac (scaled with K_d) +
    pswap + cmp after the swap with its servo; ideal edges with a static time error eps0 on the divider edge, plus a
    white time error of rms jit (own generator) standing for the loop's phase error; ramp and DAC noise off. flip
    inverts the decision given to fold_lms (not the servo's). mom = (n, m1 .. m5) starts the block's running moments
    of |u| from those of an earlier run (a block that has been running). kmode: fold_spd's mode-dependent ramp
    rate. Returns the seven coefficients per cycle, the voltage after the swap and the block's moments at the end."""
    P = {b["id"]: b["params"] for b in folded_diagram(1)["blocks"]}
    fs = make("fold_spd", n=n, bid="spd", r=RC_TAU / 1e-12, cs=1e-12, v0=0.0, vdd=1.2, temp=0.0, gamma=0.0, t0=RC_T0,
              kmode=kmode)
    vd = make("vdac", n=n, bid="vdac", fsr=0.5, bits=10, gain=RC_KD * TV / 0.5, offset=0.1, center=0.1, a2=-2e-3,
              vn=0.0, vth=RC_VL)
    ps = make("pswap", n=n, bid="pswap", vref=RC_VL)
    cm = make("cmp", n=n, bid="cmp", vth=RC_VL, muth=0.5e-6, th_0=RC_KD * eps0)
    lp = dict(MUS, start=0, fhp=0.0, centred=1, epost=1)
    lp.update(lms)
    lm = make("fold_lms", n=n, bid="lms", **lp)
    if mom is not None:
        lm.n, lm.m1, lm.m2, lm.m3, lm.m4, lm.m5 = mom
    q, h = dsm_sequence(LIB["dsm"], dict(LIB["dsm"].params, **P["dsm"]), n)
    tj = np.random.default_rng(13).standard_normal(n) * jit
    F, V, W, L = LIB["fold_spd"].step, LIB["vdac"].step, LIB["pswap"].step, FL.step
    e, G, Y = 0, np.empty((n, 7)), np.empty(n)
    for k in range(n):
        for b in (fs, vd, ps, cm, lm):
            b.sim.k = k
        out = L(lm, -e if flip else e, q[k], h[k])
        v = F(fs, 0.0, (q[k] + (duty - 0.5) * (h[k] - 0.5)) * TV + eps0 + tj[k], out[1])
        Y[k] = W(ps, V(vd, v, out[0])[0], out[1])
        e = CMP.step(cm, Y[k])[0]
        G[k] = out[2:]
    return G, Y, (lm.n, lm.m1, lm.m2, lm.m3, lm.m4, lm.m5)


def main():
    ck = Checks()

    # ---------------------------------------------------------------- 1. cmp static
    print("1. cmp static")
    worst_e, th_ok = 0, True
    for vth, vos, th0, pol in ((0.5, 0.0, 0.0, 1), (0.3, 2e-3, -1e-3, 1), (0.3, -1e-3, 4e-3, -1), (0.0, 0.0, 0.0, -1)):
        b = make("cmp", vth=vth, vos=vos, th_0=th0, pol=pol)
        for v in vth + vos + th0 + np.array([-1e-2, -1e-6, 0.0, 1e-6, 1e-2]):
            e, th = CMP.step(b, float(v))
            x = float(v) - vth - vos - th0
            want = pol * (1 if x >= 0 else -1)
            worst_e = max(worst_e, abs(e - want))
            th_ok &= th == th0 and b.th == th0
    ck("e = pol sgn(v - vth - vos - th_0), +1 at equality (4 settings x 5 inputs)", worst_e == 0)
    ck("muth = 0: th stays at th_0", th_ok)
    b = make("cmp", vth=0.0, muth=1e-4, th_0=2e-4)
    vs = [1e-3, -1e-3, 0.0, 5e-4, 5e-4, 5e-4, 5e-4, 5e-4, 5e-4]
    th, ok = 2e-4, True
    for v in vs:
        e, tho = CMP.step(b, v)
        c = 1 if v - th >= 0 else -1
        ok &= tho == th and e == c
        th += 1e-4 * c
        ok &= abs(b.th - th) < 1e-18
    ck("muth > 0: th follows th + muth c; the output th is the value used this cycle", ok, f"th at the end {b.th * 1e3:.3f} mV")
    n = 200_000
    b = make("cmp", n=n, vth=0.0, vn=1e-3)
    p = np.mean([CMP.step(b, 1e-3)[0] > 0 for b.sim.k in range(n)])
    want = 0.5 * (1 + math.erf(1 / math.sqrt(2)))
    ck("vn = 1 mV: P(e = +1) at v - vth = 1 mV is Phi(1)", abs(p - want) < 0.005, f"{p:.4f} vs {want:.4f}")
    sim = SimpleNamespace(n=10, k=0, seed=1, rng=np.random.default_rng(5), fref=200e6)
    bq = SimpleNamespace(**CMP.params, id="x", sim=sim)
    st = sim.rng.bit_generator.state
    CMP.reset(bq)
    ck("vn = 0: no draws on the shared generator", sim.rng.bit_generator.state == st and bq.nz is None)
    d0 = folded_diagram(1, cycles=20_000)
    r0 = run(d0, LIB)
    r1 = run(with_cmp(d0, "pswap.v", wire_e=False, vth=0.3, muth=1e-6), LIB)
    same = np.array_equal(r0.edges["div"], r1.edges["div"]) and all(
        np.array_equal(r0.signals[k], r1.signals[k]) for k in r0.signals)
    ck("noiseless cmp hanging off pswap.v: every other block's signals and edges bit-identical", same)

    # ---------------------------------------------------------------- 2. cmp servo, open loop
    print("2. cmp servo, open loop")
    sig, mean, vth, vos = 1e-3, 0.5 + 3e-3, 0.5, 2e-3
    tau = 1000.0
    mu = sig / (tau * math.sqrt(2 / math.pi))                 # tau_th = 1 / (muth K_e), K_e = sqrt(2/pi) / sigma
    target = mean - vth - vos
    n = 400_000
    b = make("cmp", n=n, vth=vth, vos=vos, muth=mu, th_0=0.0)
    v = mean + sig * np.random.default_rng(21).standard_normal(n)
    th = np.array([CMP.step(b, float(v[b.sim.k]))[1] for b.sim.k in range(n)])
    w = th[int(20 * tau):]
    nb = 40                                                   # batch means: batches of about 9.5 k cycles
    bm = w[:len(w) // nb * nb].reshape(nb, -1).mean(axis=1)
    se = bm.std(ddof=1) / math.sqrt(nb)
    ck("servo settles at mean - vth - vos = 1 mV within 3 standard errors", abs(w.mean() - target) < 3 * se,
       f"{w.mean() * 1e3:.4f} mV, SE {se * 1e6:.2f} uV, std {w.std() * 1e6:.1f} uV "
       f"(sqrt(muth / (2 K_e)) = {math.sqrt(mu * sig / (2 * math.sqrt(2 / math.pi))) * 1e6:.1f} uV)")
    M, K = 400, int(5 * tau)
    step0 = 0.3 * sig                                         # small step: the linear range of the comparator
    g = np.random.default_rng(22)
    acc = np.zeros(K)
    for m in range(M):
        b = make("cmp", n=K, vth=vth, vos=vos, muth=mu, th_0=target - step0)
        x = mean + sig * g.standard_normal(K)
        acc += np.array([CMP.step(b, float(x[b.sim.k]))[1] for b.sim.k in range(K)])
    err = target - acc / M                                    # ensemble-mean error, starts at step0
    kk = np.arange(K)
    sel = (kk >= 0.1 * tau) & (kk <= 2 * tau)
    slope = np.polyfit(kk[sel], np.log(err[sel]), 1)[0]
    tfit = -1 / slope
    ck("time constant of the ensemble step response = sigma / (muth sqrt(2/pi)) within 15 %",
       abs(tfit / tau - 1) < 0.15, f"{tfit:.0f} vs {tau:.0f} cycles ({M} runs, step 0.3 sigma)")

    # ---------------------------------------------------------------- 3. fold_lms centred
    print("3. fold_lms centred")
    d = folded_diagram(1)
    P = {bb["id"]: bb["params"] for bb in d["blocks"]}
    n = 50_000
    q, h = dsm_sequence(LIB["dsm"], dict(LIB["dsm"].params, **P["dsm"]), n)
    rng = np.random.default_rng(3)
    es = rng.choice((-1, 1), n)
    g0 = dict(g1_0=0.97, g2_0=-0.08, g3_0=0.01, gos_0=0.002, gdc_0=-0.02, start=0, fhp=0.0)
    u = q + g0["gdc_0"] * (h - 0.5)
    D = g0["g1_0"] * float(np.abs(u).mean())
    for mus, tag in ((dict(mu1=0.0, mu2=0.0, mu3=0.0, muos=0.0, mudc=0.0), "frozen"), (MUS, "adapting")):
        b0 = make("fold_lms", n=n, **dict(g0, **mus))
        b1 = make("fold_lms", n=n, **dict(g0, **mus, centred=1, gos_0=g0["gos_0"] + (D if tag == "frozen" else 0.0)))
        worst, same, dlast = 0.0, True, 0.0
        for k in range(n):
            b0.sim.k = b1.sim.k = k
            o0, o1 = FL.step(b0, int(es[k]), q[k], h[k]), FL.step(b1, int(es[k]), q[k], h[k])
            if tag == "frozen":
                worst = max(worst, abs((o1[0] - o0[0]) - (D - g0["g1_0"] * b1.m1)))
                if k >= n // 2:
                    dlast = max(dlast, abs(o1[0] - o0[0]))
            else:
                same &= o0[1:] == o1[1:]
        if tag == "frozen":
            ck("step sizes 0: d(centred, gos_0 + g1_0 E|u|) - d(default) = g1_0 (E|u| - m1[k]) to 1e-12",
               worst < 1e-12, f"max deviation {worst:.1e}; E|u| = {D / g0['g1_0']:.5f}; "
               f"max |code difference| over the second half {dlast:.1e}")
        else:
            ck("step sizes on, same decisions: coefficients identical (the update does not depend on the code)", same)
    # b. open loop with noise: coupling of g1 and gos
    G, _ = open_loop_cal(150_000, MUS)
    ref = G[-30_000:].mean(axis=0)
    warm = {f"{nm}_0": ref[i] for i, nm in enumerate(NAMES)}
    abar = float(np.abs(u).mean())          # E|u| over the sequence (gdc near its settled value)
    stats = {}
    for c in (0, 1):
        st = dict(warm, **MUS, centred=c)
        if c:
            st["gos_0"] = warm["gos_0"] + warm["g1_0"] * abar
        G = open_loop_noisy(300_000, st)[100_000:]
        cc = float(np.corrcoef(G[:, 0], G[:, 3])[0, 1])
        stats[c] = (cc, float(G[:, 3].std()), float(G[:, 0].std()), float((G[:, 3] + abar * G[:, 0]).std()), G.mean(axis=0))
        print(f"INFO  centred {c}: corr(g1, gos) {cc:+.3f}, std(gos) {stats[c][1]:.3e}, std(g1) {stats[c][2]:.3e}, "
              f"std(gos + E|u| g1) {stats[c][3]:.3e}; means " + ", ".join(f"{nm} {x:+.5f}" for nm, x in zip(NAMES, stats[c][4])))
    ck("open loop with noise, centred 0: g1 and gos clearly anti-correlated", stats[0][0] < -0.4, f"corr {stats[0][0]:+.3f}")
    ck("centred 1: |corr(g1, gos)| < 0.2 and std(gos) lower than with centred 0",
       abs(stats[1][0]) < 0.2 and stats[1][1] < stats[0][1],
       f"corr {stats[1][0]:+.3f}, std(gos) {stats[1][1]:.3e} vs {stats[0][1]:.3e}")
    ck("centred 1: g1, g2, g3, gdc settle where centred 0 does; gos higher by E|u| g1",
       all(abs(stats[1][4][i] - stats[0][4][i]) < 3 * max(stats[0][2], 1e-4) for i in (0, 1, 4))
       and abs(stats[1][4][3] - stats[0][4][3] - abar * stats[0][4][0]) < 3 * stats[0][1],
       f"gos {stats[1][4][3]:+.5f} vs {stats[0][4][3] + abar * stats[0][4][0]:+.5f}")

    # ---------------------------------------------------------------- 4. epost, closed loop
    print("4. fold_lms epost with cmp after pswap, closed loop (400 k cycles, last 100 k analysed)")
    vl = P["pswap"]["vref"]
    GD = P["vdac"]["fsr"] * P["vdac"]["gain"]              # V per VCO period of code
    lw = dict(warm)

    def loop(epost, cmp=None, cycles=400_000, **over):
        dd = folded_diagram(1, cycles=cycles, lms=dict(lw, epost=epost), **over)
        if cmp is not None:
            dd = with_cmp(dd, "pswap.v", **dict(dict(vth=vl), **cmp))
        return dd

    d_ref, d_eq = loop(0, cycles=60_000), loop(1, {"muth": 0.0}, cycles=60_000)
    ra, rb = run(d_ref, LIB), run(d_eq, LIB)
    ck("0. epost = 1, cmp (vth = pswap.vref, no offset, no servo) = epost 0 with vdac.e, bit for bit",
       all(np.array_equal(ra.signals[f"lms.{nm}"], rb.signals[f"lms.{nm}"]) for nm in NAMES)
       and np.array_equal(ra.edges["div"], rb.edges["div"]))
    del ra, rb
    res = {}
    cases = [("ref", loop(0)),
             ("a", loop(1, {"muth": 0.5e-6})),
             ("b", loop(1, {"muth": 0.5e-6, "vos": 5e-3}, pswap__vos_post=1e-3, gm__vref=vl + 2e-3)),
             ("c", loop(0, vdac__vth=vl + 0.5e-3)),
             ("d", loop(1, {"muth": 0.0, "vos": 2e-3}))]
    for tag, dd in cases:
        r = run(dd, LIB)
        k0 = r.sim.n - r.sim.pn_cycles
        jit, worst = report(r, dd)
        th = r.signals["cmp.th"][k0:] if "cmp.th" in r.signals else None
        res[tag] = dict(jit=jit, worst=worst, coef=settled(r, k0),
                        th=(float(th.mean()), float(th.std())) if th is not None else None,
                        se=float((r.signals["pswap.v"][k0:] - vl).std()))
        del r
        x = res[tag]
        print(f"INFO  {tag}: jitter {jit * 1e15:.2f} fs, worst spur {spur_txt(worst)}, "
              + ", ".join(f"{nm} {m:+.5f} ({s:.1e})" for nm, (m, s) in x["coef"].items())
              + (f", th {x['th'][0] * 1e3:+.3f} mV ({x['th'][1] * 1e6:.0f} uV)" if x["th"] else "")
              + f", rms at the gm input {x['se'] * 1e3:.3f} mV")
    a, rf = res["a"], res["ref"]
    ok = all(abs(a["coef"][nm][0] - rf["coef"][nm][0]) < 2 * max(a["coef"][nm][1], rf["coef"][nm][1]) for nm in NAMES)
    ck("a. zero offsets, servo on: coefficients = epost 0 within 2 window std",
       ok, ", ".join(f"{nm} {a['coef'][nm][0] - rf['coef'][nm][0]:+.1e}" for nm in NAMES))
    ck("a. jitter within 1 fs of epost 0 with vdac.e", abs(a["jit"] - rf["jit"]) < 1e-15,
       f"{a['jit'] * 1e15:.2f} vs {rf['jit'] * 1e15:.2f} fs")
    bb = res["b"]
    ck("b. cmp.vos 5 mV, vos_post 1 mV, gm offset 2 mV, servo on: jitter within 1 fs of (a)",
       abs(bb["jit"] - a["jit"]) < 1e-15, f"{bb['jit'] * 1e15:.2f} vs {a['jit'] * 1e15:.2f} fs")
    ck("b. no spur 10 dB over the floor", bb["worst"] is None, spur_txt(bb["worst"]))
    gos_p, th_p = a["coef"]["gos"][0] + 1e-3 / GD, a["th"][0] + (2e-3 - 5e-3)
    print(f"INFO  b. settled gos {bb['coef']['gos'][0]:+.5f} vs predicted {gos_p:+.5f} (a + vos_post / G_D, "
          f"G_D = {GD:.4f} V per period); th {bb['th'][0] * 1e3:+.3f} mV vs predicted {th_p * 1e3:+.3f} mV "
          f"(a + gm offset - cmp.vos)")
    ck("b. gos and th settle at the predicted values (within 3 window std, 0.1 mV)",
       abs(bb["coef"]["gos"][0] - gos_p) < 3 * bb["coef"]["gos"][1] and abs(bb["th"][0] - th_p) < 1e-4)
    for tag, what in (("c", "epost 0, vdac.vth + 0.5 mV (comparator before the swap)"),
                      ("d", "epost 1, no servo, cmp.vos 2 mV")):
        print(f"INFO  {tag}. {what}: jitter {res[tag]['jit'] * 1e15:.2f} fs (a: {a['jit'] * 1e15:.2f}), "
              f"worst spur {spur_txt(res[tag]['worst'])}")

    # ---------------------------------------------------------------- 5. linear model
    print("5. linear model with a comparator in the diagram")
    f = np.geomspace(1e4, 1e8, 50)

    def same_model(d1, d2):
        m1, m2 = from_diagram(d1, LIB), from_diagram(d2, LIB)
        c1, c2 = m1.contributions(f), m2.contributions(f)
        return (m1.metrics() == m2.metrics() and m1.kpd == m2.kpd and set(c1) == set(c2)
                and all(np.array_equal(c1[k], c2[k]) for k in c1)), m1.metrics()

    dfold = folded_diagram(1)
    for src in ("pswap.v", "vdac.v", "spd.v"):
        ok, (fc, pm) = same_model(dfold, with_cmp(dfold, src, muth=0.5e-6, vn=1e-4, vth=vl))
        ck(f"folded loop, cmp from {src} to fold_lms.e: same loop", ok, f"fc {fc / 1e6:.4f} MHz, PM {pm:.2f} deg")
    K = 2e9
    dv = {"sim": {"fref": 250e6},
          "blocks": [{"id": "ref", "type": "reference", "params": {"pn_dbc": -150}},
                     {"id": "spd", "type": "slope_spd", "params": {"r": 4.5 / (K * 1e-12), "cs": 1e-12, "v0": 0.1,
                                                                   "vdd": 5.0, "vth": 0.5}},
                     {"id": "vdac", "type": "vdac", "params": {"vn": 1e-4}},
                     {"id": "gm", "type": "gm", "params": {"gm": 2.5e-4, "vref": 0.5}},
                     {"id": "lf", "type": "loop_filter", "params": {"r": 2000.0, "c1": 2e-10, "c2": 1.4e-11}},
                     {"id": "vco", "type": "vco", "params": {"f0": 1e10, "jitter": 1e-15}},
                     {"id": "dsm", "type": "dsm", "params": {"n_int": 40, "frac": 0.01, "order": 2}},
                     {"id": "div", "type": "divider", "params": {}},
                     {"id": "lms", "type": "lms", "params": {}}],
          "wires": [{"src": s.split("."), "dst": t.split(".")} for s, t in
                    (("ref.t", "spd.ref"), ("div.div", "spd.div"), ("spd.v", "vdac.v"), ("vdac.v", "gm.v"),
                     ("gm.i", "lf.i"), ("lf.v", "vco.v"), ("vco.clk", "div.clk"), ("dsm.N", "div.N"),
                     ("dsm.qacc", "lms.qacc"), ("lms.d", "vdac.code"), ("vdac.e", "lms.e"))]}
    for src in ("vdac.v", "spd.v"):
        ok, (fc, pm) = same_model(dv, with_cmp(dv, src, muth=0.5e-6, vn=1e-4))
        ck(f"unfolded vdac loop, cmp from {src} to lms.e: same loop", ok, f"fc {fc / 1e6:.4f} MHz, PM {pm:.2f} deg")
    ds = json.loads((ROOT / "examples" / "rspll_frac_slope.json").read_text())
    ok, (fc, pm) = same_model(ds, with_cmp(ds, "spd.v", lms="lms1", muth=0.5e-6, vn=1e-4))
    ck("examples/rspll_frac_slope.json, cmp from slope_spd.v to lms.e: same loop", ok,
       f"fc {fc / 1e6:.4f} MHz, PM {pm:.2f} deg")
    ds["sim"].update(cycles=40_000, pn_cycles=10_000)
    ra = run(ds, LIB)
    rb = run(with_cmp(ds, "spd.v", lms="lms1", vth=blk(ds, "spd")["params"]["vth"]), LIB)
    ck("there: cmp (vth = slope_spd.vth, no servo) to lms.e = slope_spd.e, bit for bit",
       all(np.array_equal(ra.signals[f"lms1.{nm}"], rb.signals[f"lms1.{nm}"]) for nm in ("g1", "g2", "g3", "gdc"))
       and np.array_equal(ra.edges["divider1"], rb.edges["divider1"]))

    # ---------------------------------------------------------------- 6. fold_lms per-mode terms
    print("6. fold_lms per-mode terms")
    import subprocess
    import tempfile
    from pllsim import load_block_file
    try:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", "3ace050:blocks/fold_lms.py"], text=True,
                                      stderr=subprocess.DEVNULL)
        nold = 7                                   # the block at 3ace050: d, s and five coefficients
    except (subprocess.CalledProcessError, OSError):
        src = (ROOT / "blocks" / "fold_lms.py").read_text()
        nold = 9                                   # the present block: also h1, h2
        print("INFO  git or commit 3ace050 not available: comparing the block with itself (its first seven outputs; "
              "h1 = h2 = 0)")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "fold_lms.py").write_text(src)
        OLD = load_block_file(Path(tmp) / "fold_lms.py")
    n = 20_000
    q, h = dsm_sequence(LIB["dsm"], dict(LIB["dsm"].params, **P["dsm"]), n)
    es = np.random.default_rng(4).choice((-1, 1), n)
    same, combos = True, 0
    for centred in (0, 1):
        for epost in (0, 1):
            for fhp in (0.0, 0.5e6):
                p = dict(g0, **MUS, centred=centred, epost=epost, fhp=fhp)
                bo = SimpleNamespace(**dict(OLD.params, **p), id="x", sim=SimpleNamespace(n=n, k=0, seed=1, fref=200e6))
                OLD.reset(bo)
                bn = make("fold_lms", n=n, **p)
                for k in range(n):
                    bo.sim.k = bn.sim.k = k
                    o_old = OLD.step(bo, int(es[k]), q[k], h[k])
                    o_new = FL.step(bn, int(es[k]), q[k], h[k])
                    same &= len(o_old) == nold and o_new[:7] == o_old[:7] and o_new[7:] == (0.0, 0.0)
                combos += 1
    ck("a. defaults: d, s, five coefficients bit-identical to the block at 3ace050; h1 = h2 = 0", same,
       f"{combos} option sets x {n} cycles")
    h10, h20 = -3e-3, 1.5e-3
    worst = 0.0
    for centred in (0, 1):
        p = dict(g0, mu1=0.0, mu2=0.0, mu3=0.0, muos=0.0, mudc=0.0, centred=centred)
        b0, b1 = make("fold_lms", n=n, **p), make("fold_lms", n=n, **dict(p, h1_0=h10, h2_0=h20))
        for k in range(n):
            b0.sim.k = b1.sim.k = k
            o0, o1 = FL.step(b0, int(es[k]), q[k], h[k]), FL.step(b1, int(es[k]), q[k], h[k])
            t1, t2, _ = FL_TERMS(b1, abs(q[k] + g0["gdc_0"] * (h[k] - 0.5)))
            worst = max(worst, abs(o1[0] - o0[0] - o1[1] * (h10 * t1 + h20 * t2)))
            if o1[7:] != (h10, h20):
                worst = math.inf
    ck("b. step sizes 0: d - d(without) = S (h1_0 b1 + h2_0 b2) to 1e-12 (centred 0 and 1)", worst < 1e-12,
       f"max deviation {worst:.1e}")
    worst, nchk = 0.0, 0
    for epost in (0, 1):
        for fhp in (0.0, 0.5e6):
            b = make("fold_lms", n=n, **dict(g0, **MUS, muh1=2 ** -10, muh2=2 ** -8, h1_0=h10, h2_0=h20,
                                             epost=epost, fhp=fhp, start=100))
            c = 1.0 / (1.0 + 2 * math.pi * fhp / 200e6)
            hx, hy = np.zeros((2, 2)), np.zeros((2, 2))          # my own high-pass state, per regressor
            ph, sp, hp = np.zeros(2), 1, np.array([h10, h20])
            for k in range(n):
                b.sim.k = k
                o = FL.step(b, int(es[k]), q[k], h[k])
                if k > 100:
                    ef = es[k] * (sp if epost else 1)
                    hp = hp + np.array([2 ** -10, 2 ** -8]) * ef * ph
                worst = max(worst, abs(o[7] - hp[0]), abs(o[8] - hp[1]))
                hp = np.array(o[7:])                             # no drift: compare one step at a time
                s = o[1]
                tb = FL_TERMS(b, abs(q[k] + b.gdc * (h[k] - 0.5)))[:2]
                for i in (0, 1):
                    x = tb[i]
                    if fhp > 0:
                        for j in (0, 1):
                            y = c * (hy[i, j] + x - hx[i, j])
                            hx[i, j], hy[i, j] = x, y
                            x = y
                    ph[i] = s * x
                sp = s
                nchk += 1
    ck("c. h_i += muh_i e_f ph_i, ph_i = S b_i or S HP(b_i) (epost 0 / 1, fhp 0 / 0.5 MHz)", worst < 1e-18,
       f"max deviation {worst:.1e} over {nchk} cycles")

    s1, s2 = rc_slopes()
    eps0 = 5e-3 / RC_KD
    hn = np.array([s1, s2]) * eps0 / TV
    lsb = 0.5 / 1024
    print(f"INFO  RC ramp: tau {RC_TAU * 1e12:.2f} ps, kappa {RC_KAP:.4f}, K_d {RC_KD / 1e9:.4f} GV/s; s_1 {s1:+.4f}, "
          f"s_2 {s2:+.4f}; eps_0 = 5 mV / K_d = {eps0 * 1e15:.1f} fs; nominal h1 {hn[0]:+.4e}, h2 {hn[1]:+.4e}")
    G, _, mom = open_loop_rc(150_000, dict(g1_0=1.0, g2_0=-0.4, g3_0=0.1, gos_0=1 / 6), 0.0)
    warm = {f"{nm}_0": float(x) for nm, x in zip(NAMES, G[-30_000:, :5].mean(axis=0))}
    # every later run continues the warm-up's running moments of |u| (mom): in a fresh block the per-mode update
    # first runs off while the moments settle (h1 to about -7.8e-3 with adaptation from 5 k cycles, back after some
    # 100 k cycles). A white time error of 50 fs rms (the loop's phase error, about 0.3 mV at the comparator) keeps
    # the sign-error update off the DAC's deterministic truncation pattern.
    JIT, W = 50e-15, 200_000
    G1, _, _ = open_loop_rc(300_000, dict(warm, muh1=2 ** -15, muh2=2 ** -12), eps0, jit=JIT, mom=mom)
    hs = G1[-W:, 5:].mean(axis=0)
    ck("d. open loop, eps_0 = 5 mV / K_d, 50 fs white: h1, h2 settle at s_i eps_0 / T_vco (3 %, 10 %)",
       abs(hs[0] / hn[0] - 1) < 0.03 and abs(hs[1] / hn[1] - 1) < 0.10,
       f"h1 {hs[0]:+.4e} ({hs[0] / hn[0] - 1:+.1%}), h2 {hs[1]:+.4e} ({hs[1] / hn[1] - 1:+.1%}); window std "
       f"{G1[-W:, 5].std():.1e}, {G1[-W:, 6].std():.1e}")
    # residue: the settled coefficients frozen, noise off, per-mode terms off and on
    gset = {f"{nm}_0": float(x) for nm, x in zip(NAMES, G1[-W:, :5].mean(axis=0))}
    frozen = {k: 0.0 for k in MUS}
    _, Y0, _ = open_loop_rc(30_000, dict(gset, **frozen), eps0, mom=mom)
    _, Y1, _ = open_loop_rc(30_000, dict(gset, **frozen, h1_0=float(hs[0]), h2_0=float(hs[1])), eps0, mom=mom)
    r0, r1 = Y0.std(), Y1.std()
    ck("d. residue after the swap (noise off, frozen): down to the DAC quantization with the terms on",
       r1 < 1.2 * lsb / math.sqrt(12) and r0 > 2 * r1,
       f"terms off {r0 * 1e3:.4f} mV, on {r1 * 1e3:.4f} mV, LSB/sqrt(12) {lsb / math.sqrt(12) * 1e3:.4f} mV")
    hset = dict(gset, h1_0=float(hs[0]), h2_0=float(hs[1]))
    for i, (nm, mu, pert, tol, nn) in enumerate((("h1", "muh1", 2e-3, 2e-4, 30_000),
                                                 ("h2", "muh2", 1e-3, 3e-4, 80_000))):
        st = dict(hset, **frozen, **{mu: (2 ** -15 if nm == "h1" else 2 ** -12)})
        st[f"{nm}_0"] = float(hs[i]) + pert
        Ga, _, _ = open_loop_rc(nn, st, eps0, jit=JIT, mom=mom)
        Gb, _, _ = open_loop_rc(15_000, st, eps0, jit=JIT, flip=True, mom=mom)
        end, endf = Ga[-10_000:, 5 + i].mean(), Gb[-1, 5 + i]
        ck(f"d. {nm} alone from {pert:+.0e} off: back within {tol:.0e}; inverted comparator moves it away",
           abs(end - hs[i]) < tol and abs(endf - hs[i]) > pert, f"end {end:+.4e} vs {hs[i]:+.4e}; inverted {endf:+.4e}")

    # e. mode-dependent ramp rate (fold_spd kmode), no eps_0: the per-mode terms take the |u|-only error
    KM, n, W = 0.01, 500_000, 400_000
    q, h = dsm_sequence(LIB["dsm"], dict(LIB["dsm"].params, **P["dsm"]), n)
    a = np.abs(q - 0.02 * (h - 0.5))                     # |u| as the block folds it (gdc at duty - 0.5)
    AL = 1.2 * math.exp(-RC_T0 / RC_TAU)
    Ev = KM / 2 * AL * np.exp(-RC_KAP * a) * (RC_T0 / RC_TAU + RC_KAP * a)       # after the swap, no S
    Ev -= Ev.mean()                                      # the servo takes the mean
    t1 = a - a.mean()
    x2 = a * a - np.mean(a * a)
    t2 = x2 - np.mean(x2 * t1) / np.mean(t1 * t1) * t1
    GDk = RC_KD * TV
    hk = np.array([np.mean(Ev * t1) / np.mean(t1 * t1), np.mean(Ev * t2) / np.mean(t2 * t2)]) / GDk
    Gk, _, _ = open_loop_rc(n, dict(warm, muh1=2 ** -15, muh2=2 ** -12), 0.0, jit=JIT, mom=mom, kmode=KM)
    hs = Gk[-W:, 5:].mean(axis=0)
    bm = Gk[-W:, 5:].reshape(4, -1, 2).mean(axis=1)
    ck("e. open loop, kmode 1 %: h1, h2 settle at the regression of the |u|-only error / G_D (5 %, 15 %)",
       abs(hs[0] / hk[0] - 1) < 0.05 and abs(hs[1] / hk[1] - 1) < 0.15,
       f"h1 {hs[0]:+.4e} vs {hk[0]:+.4e} ({hs[0] / hk[0] - 1:+.1%}), h2 {hs[1]:+.4e} vs {hk[1]:+.4e} "
       f"({hs[1] / hk[1] - 1:+.1%}); 100 k batch means h1 " + " ".join(f"{x / hk[0] - 1:+.1%}" for x in bm[:, 0])
       + ", h2 " + " ".join(f"{x / hk[1] - 1:+.1%}" for x in bm[:, 1]))
    gk = {f"{nm}_0": float(x) for nm, x in zip(NAMES, Gk[-W:, :5].mean(axis=0))}
    _, Yb, _ = open_loop_rc(30_000, dict(warm, **frozen), 0.0, mom=mom)
    _, Y0, _ = open_loop_rc(30_000, dict(gk, **frozen), 0.0, mom=mom, kmode=KM)
    _, Y1, _ = open_loop_rc(30_000, dict(gk, **frozen, h1_0=float(hs[0]), h2_0=float(hs[1])), 0.0, mom=mom, kmode=KM)
    rb, r0, r1 = Yb.std(), Y0.std(), Y1.std()
    pred = Ev[:30_000].std()
    xs = math.sqrt(max(r0 ** 2 - rb ** 2, 0.0))
    ck("e. residue (frozen, noise off): terms on = level without mismatch (5 %); off: excess = rms error (10 %)",
       r1 < 1.05 * rb and abs(xs / pred - 1) < 0.10,
       f"no mismatch {rb * 1e3:.4f} mV, kmode on {r1 * 1e3:.4f} mV, off {r0 * 1e3:.4f} mV: excess "
       f"{xs * 1e3:.4f} vs {pred * 1e3:.4f} mV")

    # ---------------------------------------------------------------- 7. per-mode terms in closed loop
    print("7. fold_lms per-mode terms in closed loop (RC ramp, cmp after the swap, gm zero 2 mV above the swap centre)")
    VG, CYC = 2e-3, 500_000
    G, _, _ = open_loop_rc(150_000, dict(g1_0=1.0, g2_0=-0.4, g3_0=0.1, gos_0=0.0, centred=0), 0.0)
    warm0 = {f"{nm}_0": float(x) for nm, x in zip(NAMES, G[-30_000:, :5].mean(axis=0))}
    h1n = s1 * VG / (RC_KD * TV)                          # nominal h1 = s_1 V_g / G_D, G_D = K_d T_vco
    fsp = round(2 * 0.002 * 65536) / 65536 * FREF       # 2 alpha f_ref (half mode: the word of 2 frac), 799.6 kHz

    def rc_loop(voff, permode):
        lms = dict(warm0, epost=1, start=50_000, fhp=0.5e6)
        if permode:
            lms.update(muh1=2 ** -14, muh2=2 ** -13)
        dd = folded_diagram(1, cycles=CYC, lms=lms)
        blk(dd, "spd")["params"] = dict(r=RC_TAU / 1e-12, cs=1e-12, v0=0.0, vdd=1.2, temp=300.0, gamma=0.0,
                                        veff=0.2, t0=RC_T0)
        blk(dd, "vdac")["params"].update(gain=RC_KD * TV / 0.5, vth=RC_VL)
        blk(dd, "pswap")["params"]["vref"] = RC_VL
        blk(dd, "gm")["params"].update(vref=RC_VL + voff, gm=64.286e-6 * 6.4e9 / RC_KD)   # same loop gain
        return with_cmp(dd, "pswap.v", vth=RC_VL, muth=0.5e-6)

    cl = {}
    for tag, voff, pm in (("none", 0.0, False), ("off", VG, False), ("on", VG, True)):
        dd = rc_loop(voff, pm)
        r = run(dd, LIB)
        rep = analyze(r, dd, LIB, contrib=False, linear=False)
        line = [s for s in rep["spurs"] if abs(s[0] - fsp) < 10e3]
        cl[tag] = dict(jit=rep["jit"], line=line[0] if line else None, h1=float(r.signals["lms.h1"][-200_000:].mean()),
                       h2=float(r.signals["lms.h2"][-200_000:].mean()))
        del r
        print(f"INFO  {tag}: jitter {cl[tag]['jit'] * 1e15:.2f} fs, line at 2 alpha f_ref "
              f"{spur_txt(cl[tag]['line'])}, h1 {cl[tag]['h1']:+.4e}, h2 {cl[tag]['h2']:+.4e} (last 200 k)")
    j0 = cl["none"]["jit"]
    ck("off: a line at 2 alpha f_ref over -65 dBc, jitter at least 3 fs above the run without offset",
       cl["off"]["line"] is not None and cl["off"]["line"][1] > -65 and cl["off"]["jit"] > j0 + 3e-15,
       f"{spur_txt(cl['off']['line'])}, {cl['off']['jit'] * 1e15:.2f} vs {j0 * 1e15:.2f} fs")
    ck("on: no line at 2 alpha f_ref, jitter within 1.5 fs of the run without offset",
       cl["on"]["line"] is None and abs(cl["on"]["jit"] - j0) < 1.5e-15,
       f"{spur_txt(cl['on']['line'])}, {cl['on']['jit'] * 1e15:.2f} vs {j0 * 1e15:.2f} fs")
    ck("on: h1 (mean of the last 200 k cycles) within 10 % of s_1 V_g / G_D", abs(cl["on"]["h1"] / h1n - 1) < 0.10,
       f"{cl['on']['h1']:+.4e} vs {h1n:+.4e} ({cl['on']['h1'] / h1n - 1:+.1%}); h2 {cl['on']['h2']:+.4e} "
       f"(nominal {s2 * VG / (RC_KD * TV):+.4e}, not checked)")

    print(f"{ck.n} checks: " + ("all passed" if ck.ok else "FAILURES"))
    return 0 if ck.ok else 1


def test_cmp():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
