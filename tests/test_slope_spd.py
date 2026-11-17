"""Checks of the slope sampling PD (blocks/slope_spd.py) against closed forms, a brute-force noise simulation, the
published equations it is built from, and the linear model.

A. The block alone: the ramp (ideal I/C, I/C with output resistance, RC) against v(t) = vf + (v0 - vf) e^(-t/tau);
   the lock point and slope; the window (gate 1: PFD order, no wrap; gate 0: free-running ramp reset at win T);
   the compliance rail; the comparator sign; charge sharing; that switching a source off leaves the random stream.
B. Noise: the per-cycle variance of each source (Monte Carlo of the block) against the Ornstein-Uhlenbeck closed
   form, and the closed form against an Euler-Maruyama simulation of C dv/dt = I(v) + i_n from the circuit equation
   alone (white i_n of one-sided density S, so var(dQ) = S/2 dt). For an RC with gamma = 1 the variance is kT/C at
   every t (equipartition): this pins the one-sided/two-sided convention. The sampling switch and the charge
   sharing are checked against an Euler-Maruyama simulation of a noisy switch between two floating capacitors
   (unequal ones: 0.8 pF / 0.2 pF, 1 pF / 0.17 pF, 0.2 pF / 1 pF), and an RC sampled onto cs against equilibrium.
C. Published equations:
   - Liao and Dai, JSSC 56(3) 2021: eq. (6), the ramp of a current source with output resistance; eq. (1), the
     gain beta = (I/C) / (2 pi f_vco) = 0.02 and 1 GV/s; eq. (3), the form of the in-band sampler noise. Eq. (2)-(3)
     write the current-source term as 4 k T gamma gm t_res / C^2; one device's white current noise integrates to
     2 k T gamma gm t_res / C^2 (B checks it by simulation). A 1:1 mirror also copies its reference device's noise,
     which would double it, and gamma absorbs either, so (3) is checked in form only (gm is not given there).
   - Liu et al., JSSC 2026 (VS-SPD): eq. (1)-(2), the RC discharge and its delay to a threshold; eq. (24),
     V_n^2 = kT / C_total; eq. (25), sigma_t^2 = kT R^2 C_total / V_SAMP0^2.
   - Wu et al., JSSC 54(5) 2019: eq. (1), K_SPD = K_slope / (2 pi f_ref) = 48/(2 pi) at 104 MHz and 5 GV/s;
     eq. (5), the two-stage sampler IIR lam / (1 - (1 - lam) z^-1) with lam = CS1 / (CS1 + CS2) (without its
     half-cycle delay); "200 fF ... keep the sampler PN floor below -170 dBc/Hz".
D. Linear model: pd_model / slope_lock against the block at lock; the IIR in the loop gain; the in-band levels.
E. Closed loop, every noise source off: the response to a reference phase step against 1 / (1 + L(z)) of the linear
   model (as tests/test_step.py), for ideal I/C, I/C with r_out, RC, the free-running window, and with charge
   sharing (Jin et al.'s 1 pF into 0.17 pF; Wu et al.'s CS1 = CS2).

    python3 tests/test_slope_spd.py           (about 1 minute)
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
from pllsim import run, only_noise, load_block_file, block_params  # noqa: E402
from pllsim.engine import Sim  # noqa: E402
from pllsim.linear import from_diagram, pd_model, slope_lock, SamplingPLL, KB  # noqa: E402
from test_step import linear_step, K0, AFTER  # noqa: E402

TYP = load_block_file(ROOT / "blocks" / "slope_spd.py")
FREF = 150e6
T = 1 / FREF
kT = KB * 300.0
QUIET = dict(gamma=0.0, rst=0, ktc=0)


def make(n=1, seed=1, **p):
    b = SimpleNamespace(**block_params(TYP, p))
    b.sim = Sim(fref=FREF, cycles=n, seed=seed, pn_cycles=1)
    TYP.reset(b)
    return b


def sample(b, dt, k=0):
    """(v, e) for a divider edge dt after the reference edge."""
    b.sim.k = k
    ref = 1000 * T
    return TYP.step(b, ref, ref + dt)


def closed_ramp(p, t):
    """v(t) from the circuit, written out independently of the block."""
    if p["shape"] == "rc":
        tau, vf = p["r"] * p["c"], p["vtop"]
    elif p.get("ro", 0) > 0:
        tau, vf = p["ro"] * p["c"], p["v0"] + p["i"] * p["ro"]
    else:
        return p["v0"] + p["i"] / p["c"] * t
    return vf + (p["v0"] - vf) * np.exp(-t / tau)


def euler_maruyama(p, times, trials=100_000, steps=600, seed=7):
    """var of v(t) at `times` from C dv = I(v) dt + dQ, dQ white with var (S/2) dt, the reset kT/C at t = 0."""
    rng = np.random.default_rng(seed)
    c, g = p["c"], (1 / p["r"] if p["shape"] == "rc" else p["gsrc"])
    S = 4 * kT * p["gamma"] * g                                   # one-sided current-noise density (A^2/Hz)
    v = p["v0"] + rng.standard_normal(trials) * math.sqrt(kT / c) * (1 if p["rst"] else 0)
    tmax = max(times)
    h = tmax / steps
    out, t, j = [], 0.0, 0
    targets = sorted(times)
    for s in range(steps + 1):
        while j < len(targets) and t >= targets[j] - 1e-6 * h:
            out.append(v.var())
            j += 1
        if p["shape"] == "rc":
            I = (p["vtop"] - v) / p["r"]
        else:
            I = p["i"] - ((v - p["v0"]) / p["ro"] if p.get("ro", 0) > 0 else 0.0)
        v = v + I * h / c + rng.standard_normal(trials) * math.sqrt(S / 2 * h) / c
        t += h
    return np.array(out)


class Checks:
    def __init__(self):
        self.ok = True

    def __call__(self, name, good, detail=""):
        self.ok &= bool(good)
        print(f"{'PASS' if good else 'FAIL'}  {name:70s} {detail}")


def slope_params(kind, K, vref=0.5, c=1e-12, **extra):
    """slope_spd parameters with slope K (V/s) where the sample is vref."""
    v0, vtop = 0.25, 1.0
    if kind == "ic":
        p = dict(shape="ic", i=K * c, ro=0.0)
    elif kind == "ic_ro":
        ro = 3e3                                                   # vf - vref = K ro c
        p = dict(shape="ic", ro=ro, i=(K * ro * c + vref - v0) / ro)
    else:
        p = dict(shape="rc", r=(vtop - vref) / (K * c))
    p.update(c=c, v0=v0, vtop=vtop, vth=vref, gsrc=2 * p.get("i", 5e-4) / 0.2)
    p.update(extra)
    return block_params(TYP, p)


def main():
    ck = Checks()

    # ---------------------------------------------------------------- A. the block alone
    print("A. block alone")
    K = 2 * math.pi * FREF * 0.5                                    # the sine PD's gain at 0.5 V: 0.471 V/ns
    for kind in ("ic", "ic_ro", "rc"):
        p = slope_params(kind, K, **QUIET)
        b = make(**p)
        ts = np.array([0.0, 0.1e-9, 0.4e-9, 1.0e-9, 2.0e-9])
        got = np.array([sample(b, t)[0] for t in ts])
        want = np.minimum(closed_ramp(p, ts), p["vtop"])
        ck(f"{kind:5s}: ramp = vf + (v0 - vf) exp(-t/tau) (ideal: v0 + I t / C)", np.max(np.abs(got - want)) < 1e-9,
           f"max err {np.max(np.abs(got - want)):.1e} V")
        L = slope_lock(p, 0.5, FREF)
        h = 1e-13
        kn = (sample(b, L["t_res"] + h)[0] - sample(b, L["t_res"] - h)[0]) / (2 * h)
        ck(f"{kind:5s}: sample at t_res is vref, slope there is K", abs(sample(b, L["t_res"])[0] - 0.5) < 1e-6
           and abs(kn / K - 1) < 1e-4, f"t_res {L['t_res'] * 1e9:.4f} ns, slope {kn / 1e9:.5f} V/ns")
        ck(f"{kind:5s}: comparator +1 late, -1 early", sample(b, L["t_res"] + 1e-12)[1] == 1
           and sample(b, L["t_res"] - 1e-12)[1] == -1)
    p = slope_params("ic", K, **QUIET)
    b = make(**p)
    ck("ic: divider edge first (gate 1) reads the reset level v0", sample(b, -0.3e-9)[0] == p["v0"])
    ck("ic: stops at the compliance limit vtop", sample(b, 4e-9)[0] == p["vtop"],
       f"(vtop - v0) C / I = {(p['vtop'] - p['v0']) / K * 1e9:.2f} ns")
    ck("gate 1: an edge a period late reads the end of its ramp (the PFD then slips)", sample(b, 0.3e-9 + T)[0] == p["vtop"])
    b0 = make(**dict(p, gate=0, win=0.5))
    ck("gate 0: (div - ref) mod T, so dt and dt + T read the same", abs(sample(b0, 0.3e-9)[0] - sample(b0, 0.3e-9 + T)[0]) < 1e-6)
    ck("gate 0: past win T the ramp is in reset (v0); just before, on the ramp",
       sample(b0, 0.5 * T + 1e-12)[0] == p["v0"] and sample(b0, 0.5 * T - 1e-12)[0] == p["vtop"]
       and sample(b0, -0.3e-9)[0] == p["v0"])
    # gate 1 slips like a 3-state PFD: the divider falls behind by 0.37 T per cycle (a VCO too slow)
    bs = make(**p)
    ks = np.arange(40)
    errs, vs = [], []
    for k in ks:
        errs.append(0.37 * T * k - bs.nslip * T)                       # the error the PFD measures this cycle
        vs.append(sample(bs, 0.37 * T * k, k)[0])
    errs, vs = np.array(errs), np.array(vs)
    ck("gate 1, divider falling behind: the PFD slips one period at a time, the error stays in 0 .. 1.37 T",
       errs.min() >= 0 and errs.max() < 1.37 * T + 1e-15,
       f"{bs.nslip} slips in 40 cycles, {np.mean(vs >= p['vth']) * 100:.0f} % of samples above the lock level")
    # against an independent event-driven 3-state PFD: a reference edge sets UP and starts the ramp (ignored if UP
    # is set already); a divider edge in UP samples ramp(t - t_up) and resets; a divider edge with no UP pending
    # reads v0 and sets DN; a reference edge in DN resets. One output per divider edge, compared cycle by cycle.
    # The drifts are not round fractions of T, so no divider edge coincides with a reference edge (which edge of a
    # tie counts as first is arbitrary in both models).
    def pfd_events(ref_t, div_t):
        state, t_up, out = 0, 0.0, []
        for t, is_div in sorted([(x, 0) for x in ref_t] + [(x, 1) for x in div_t]):
            if not is_div:
                if state == 0:
                    state, t_up = 1, t
                elif state == -1:
                    state = 0
            elif state == 1:
                out.append(min(float(closed_ramp(p, t - t_up)), p["vtop"]))
                state = 0
            else:
                out.append(p["v0"])
                state = -1
        return np.array(out)
    worst, nk = 0.0, 400
    kk = np.arange(nk)
    phases = [0.1234 * T + d * T * kk for d in (0.00213, -0.00213, 0.0213, -0.0213, 0.3711, -0.3711, 0.9037,
                                                 -0.6023, -0.9037)]
    phases += [0.1234 * T + a * T * np.sin(2 * np.pi * kk / 200.3) for a in (0.6, 1.2, 3.0)]
    for ph in phases:
        ref_t, div_t = kk * T, kk * T + ph
        bp = make(**p)
        got = []
        for k in kk:
            bp.sim.k = int(k)
            got.append(TYP.step(bp, ref_t[k], div_t[k])[0])
        ref_all = np.arange(nk + int(np.ceil(max(ph.max(), 0) / T)) + 2) * T     # the event model needs every
        worst = max(worst, float(np.max(np.abs(np.array(got) - pfd_events(ref_all, div_t)))))   # edge up to the last divider edge
    ck("gate 1 vs an event-driven 3-state PFD: 9 constant drifts and 3 phase swings, 400 cycles each",
       worst < 1e-9, f"max difference {worst:.1e} V over {len(phases) * nk} cycles")
    bs = make(**p)
    vd = np.array([sample(bs, -0.37 * T * k, k)[0] for k in ks])
    ck("gate 1, divider running ahead: every sample reads v0 (push down), slips the other way",
       np.all(vd[1:] == p["v0"]) and bs.nslip < 0, f"{bs.nslip} slips")
    pf = dict(p, i=-p["i"], v0=0.75, vtop=0.0, vth=0.5)              # a discharge
    bf = make(**pf)
    tl = slope_lock(pf, 0.5, FREF)["t_res"]
    ck("falling ramp: negative slope, comparator still +1 when late", sample(bf, tl + 1e-12)[1] == 1
       and sample(bf, tl - 1e-12)[1] == -1 and sample(bf, tl + 1e-12)[0] < 0.5)
    # charge sharing: step response of the held voltage is 1 - (1 - lam)^(k+1)  (Wu eq. 5 without z^-0.5)
    for cq, ch in ((1e-12, 0.17e-12), (0.2e-12, 0.2e-12)):
        pc = dict(p, ch=ch, cs=0.0 if cq == 1e-12 else cq)
        bc = make(**pc)
        lam = cq / (cq + ch)
        L = slope_lock(pc, 0.5, FREF)
        dv = 1e-3
        y = np.array([sample(bc, L["t_res"] + dv / K, k)[0] - 0.5 for k in range(12)]) / dv
        want = 1 - (1 - lam) ** (np.arange(12) + 1)
        ck(f"charge sharing cq = {cq * 1e15:.0f} fF into ch = {ch * 1e15:.0f} fF: step = 1 - (1 - lam)^(k+1)",
           np.max(np.abs(y - want)) < 1e-6, f"lam = {lam:.4f} (Jin: 1 pF / 0.17 pF; Wu: CS1 = CS2)")
    s1, s2 = Sim(fref=FREF, cycles=1000, seed=5), Sim(fref=FREF, cycles=1000, seed=5)
    for s_, q in ((s1, QUIET), (s2, dict(gamma=1.0, rst=1, ktc=1, cs=0.2e-12, ch=0.2e-12))):
        bb = SimpleNamespace(**block_params(TYP, q))
        bb.sim = s_
        TYP.reset(bb)
    ck("random stream left for other blocks is the same with noise on or off",
       s1.rng.standard_normal() == s2.rng.standard_normal())

    # ---------------------------------------------------------------- B. noise
    print("B. noise: block (Monte Carlo) vs the OU closed form vs Euler-Maruyama of the circuit")
    n = 200_000
    tol = 4 * math.sqrt(2 / n)
    for kind in ("ic", "ic_ro", "rc"):
        for src in ("gamma", "rst"):
            q = dict(gamma=1.0 if src == "gamma" else 0.0, rst=1 if src == "rst" else 0, ktc=0)
            p = slope_params(kind, K, **q)
            L = slope_lock(p, 0.5, FREF)
            b = make(n=n, **p)
            x = np.array([sample(b, L["t_res"], k)[0] for k in range(n)]) - 0.5
            want = L["noise"]["ramp source" if src == "gamma" else "ramp reset"]
            err = x.var() / want - 1
            ck(f"{kind:5s} {'source' if src == 'gamma' else 'reset ':6s} at t_res: block var vs closed form",
               abs(err) < tol, f"{x.var():.4e} vs {want:.4e} V^2 ({err * 100:+.2f} %, tol {tol * 100:.1f} %)")
    for kind in ("ic", "ic_ro", "rc"):
        p = slope_params(kind, K, gamma=1.0, rst=1, ktc=0)
        times = [0.2e-9, 0.6e-9, 1.5e-9]
        em = euler_maruyama(p, times)
        cf = []
        for t in times:
            pr = dict(p)
            b = make(**dict(p, gamma=0.0, rst=0, ktc=0))
            vt = sample(b, t)[0]                                       # the lock level that puts t_res at t
            L = slope_lock(pr, vt, FREF)
            cf.append(L["noise"]["ramp source"] + L["noise"]["ramp reset"])
        cf = np.array(cf)
        err = np.max(np.abs(em / cf - 1))
        ck(f"{kind:5s}: closed form vs Euler-Maruyama at 0.2, 0.6, 1.5 ns", err < 0.03,
           f"max dev {err * 100:.2f} % (100k trials, 600 steps)  var {cf[1]:.3e} V^2 at 0.6 ns")
    p = slope_params("rc", K, gamma=1.0, rst=1, ktc=0)
    tot = [sum(slope_lock(p, v, FREF)["noise"].values()) for v in (0.3, 0.5, 0.9)]
    ck("rc, gamma = 1: reset + resistor = kT/C at every sample level (equipartition)",
       max(abs(t / (kT / p["c"]) - 1) for t in tot) < 1e-12, f"{tot[0]:.4e} V^2 = kT/C")
    # sampling and charge sharing, from the circuit: a switch between two capacitors that are otherwise floating
    # (the ramp node's source is a current source, i.e. open for noise), its thermal current between them
    def em_switch(ca, cb, rsw=300.0, trials=100_000, seed=11):
        """Variance left on cb after a switch rsw between ca and cb, both starting noiseless, has settled."""
        rng = np.random.default_rng(seed)
        tau = rsw * ca * cb / (ca + cb)
        h = tau / 100
        va, vb = np.zeros(trials), np.zeros(trials)
        for _ in range(1200):                                       # 12 tau
            i = (va - vb) / rsw + rng.standard_normal(trials) * math.sqrt(2 * kT / rsw / h)   # (S/2)/h, S = 4kT/R
            va -= i * h / ca
            vb += i * h / cb
        return vb.var()

    def held_var(p, n=200_000):
        L = slope_lock(p, 0.5, FREF)
        b = make(n=n, **p)
        x = np.array([sample(b, L["t_res"], k)[0] for k in range(n)]) - 0.5
        return x[2000:].var(), L
    c_, cs_, ch1, ch2 = 1e-12, 0.2e-12, 0.17e-12, 1e-12
    em_tap = em_switch(c_ - cs_, cs_)                               # cs tapped off the ramp node (c includes cs)
    p = slope_params("ic", K, c=c_, gamma=0.0, rst=0, ktc=1, cs=cs_)
    v, _ = held_var(p)
    ck("sampling switch: block's kT on cs vs the circuit (Euler-Maruyama)", abs(v / em_tap - 1) < 0.03,
       f"{v:.4e} vs {em_tap:.4e} V^2 (kT/cs = {kT / cs_:.3e}, kT/cs - kT/c = {kT / cs_ - kT / c_:.3e})")
    em_sh = em_switch(c_, ch1)                                      # Jin: 1 pF ramp capacitor into 0.17 pF
    p = slope_params("ic", K, c=c_, gamma=0.0, rst=0, ktc=1, ch=ch1)
    v, L = held_var(p)
    lam = L["lam"]
    got = v * (1 - (1 - lam) ** 2)                                  # the held voltage is AR(1): undo it
    ck("charge sharing 1 pF into 0.17 pF: block's per-cycle noise on ch vs the circuit", abs(got / em_sh - 1) < 0.04,
       f"{got:.4e} vs {em_sh:.4e} V^2 (lam kT/ch = {lam * kT / ch1:.3e}; kT/(cq+ch) would be {kT / (c_ + ch1):.3e})")
    em_sh2 = em_switch(cs_, ch2)                                    # 0.2 pF sample into a 1 pF hold
    p = slope_params("rc", K, c=c_, gamma=0.0, rst=0, ktc=1, cs=cs_, ch=ch2)
    v, L = held_var(p)
    lam = L["lam"]
    want = (lam ** 2 * em_tap + em_sh2) / (1 - (1 - lam) ** 2)
    ck("sampling 0.2 pF + sharing into 1 pF: held variance vs the circuit values through the AR(1)",
       abs(v / want - 1) < 4 * math.sqrt(2 / (200_000 * lam / (2 - lam))), f"{v:.4e} vs {want:.4e} V^2, lam = {lam:.3f}")
    ck("linear model's sampler term = sampling + sharing referred through lam (circuit values)",
       abs(L["noise"]["sampler"] / (em_tap + em_sh2 / lam ** 2) - 1) < 0.03,
       f"{L['noise']['sampler']:.4e} vs {em_tap + em_sh2 / lam ** 2:.4e} V^2")
    p = slope_params("rc", K, c=c_, gamma=1.0, rst=1, ktc=1, cs=cs_)
    v, _ = held_var(p)
    ck("RC ramp sampled onto cs: total = kT/cs (equilibrium on the sampled node)", abs(v / (kT / cs_) - 1) < 4 * math.sqrt(2 / 198_000),
       f"{v:.4e} vs {kT / cs_:.4e} V^2")

    # ---------------------------------------------------------------- C. published equations
    print("C. published equations")
    # Liao and Dai eq. (6): discharge through a source with output resistance Rs: V(t) = (V0 + Is Rs) e^(-t/tau) - Is Rs.
    # Their Is is the current at V = 0; the block's i is the current at the start, Is + V0 / Rs.
    Is, Cs, Rs, V0 = 0.5e-3, 500e-15, 20e3, 0.9
    pl = block_params(TYP, dict(shape="ic", i=-(Is + V0 / Rs), ro=Rs, c=Cs, v0=V0, vtop=0.1, vth=0.5, **QUIET))
    bl = make(**pl)
    ts = np.array([10e-12, 100e-12, 300e-12, 600e-12])
    got = np.array([sample(bl, t)[0] for t in ts])
    want = (V0 + Is * Rs) * np.exp(-ts / (Rs * Cs)) - Is * Rs
    ck("Liao & Dai eq. (6): ramp of a current source with output resistance", np.max(np.abs(got - want)) < 1e-9,
       f"max err {np.max(np.abs(got - want)):.1e} V")
    # eq. (1): beta = (Is / Cs) / (2 pi f_vco): 0.5 mA, 500 fF, 8 GHz -> 1 GV/s and 0.02
    pi_ = block_params(TYP, dict(shape="ic", i=0.5e-3, c=500e-15, v0=0.2, vtop=1.0, vth=0.5))
    amp, _, _, noise, lam = pd_model("slope_spd", pi_, 100e6, 0.5)
    m = SamplingPLL(100e6, 80, "rs", amp, 1e-3, 0.0, dict(r=1e3, c1=1e-9, c2=1e-11), 1e8, pd_noise=noise)
    ck("Liao & Dai eq. (1): S = 1 GV/s, beta = Is / Cs / (2 pi f_vco) = 0.0199 V/rad",
       abs(amp * 2 * math.pi * 100e6 / 1e9 - 1) < 1e-12 and abs(m.kpd - 0.5e-3 / 500e-15 / (2 * math.pi * 8e9)) < 1e-15,
       f"beta = {m.kpd:.5f}")
    # eq. (3): in-band level of the sampler = kT C w^2 / (I^2 fref) (1 + X gamma gm t_res / C): X = 2 here, 4 printed
    for gm_s, tres in ((5e-3, 62.5e-12), (5e-3, 0.3e-9)):
        pq = block_params(TYP, dict(shape="ic", i=0.5e-3, c=500e-15, v0=0.5 - 1e9 * tres, vtop=1.0, vth=0.5,
                                    gsrc=gm_s, gamma=1.0, rst=1, ktc=0))
        amp, _, _, noise, _ = pd_model("slope_spd", pq, 100e6, 0.5)
        m = SamplingPLL(100e6, 80, "rs", amp, 1e-3, 0.0, dict(r=1e3, c1=1e-9, c2=1e-11), 1e8, pd_noise=noise)
        c_ = m.contributions(np.array([1e2]))
        Lm = c_["ramp source"][0] + c_["ramp reset"][0]
        w = 2 * math.pi * 8e9
        base = kT * 500e-15 * w ** 2 / (0.5e-3 ** 2 * 100e6)
        L2, L4 = base * (1 + 2 * gm_s * tres / 500e-15), base * (1 + 4 * gm_s * tres / 500e-15)
        ck(f"Liao & Dai eq. (3), t_res = {tres * 1e12:.1f} ps: in band = kT C w^2/(I^2 fref)(1 + 2 g gm t/C)",
           abs(Lm / L2 - 1) < 1e-3, f"{10 * math.log10(Lm):.2f} dBc/Hz; with the printed 4: "
           f"{10 * math.log10(L4):.2f} (+{10 * math.log10(L4 / L2):.2f} dB)")
    # Liu et al. eq. (1)-(2), (24)-(25): RC discharge from VDD toward 0, sampled at V_SAMP0
    VDD, R, Ct, Vs = 0.9, 2e3, 400e-15, 0.45
    pr = block_params(TYP, dict(shape="rc", r=R, c=Ct, v0=VDD, vtop=0.0, vth=Vs, gamma=1.0, rst=1, ktc=0))
    br = make(**dict(pr, **QUIET))
    ts = np.array([50e-12, 300e-12, 900e-12])
    ck("Liu eq. (1): V_RC(t) = VDD exp(-t / RC)", np.max(np.abs(np.array([sample(br, t)[0] for t in ts])
                                                               - VDD * np.exp(-ts / (R * Ct)))) < 1e-9)
    L = slope_lock(pr, Vs, FREF)
    ck("Liu eq. (2): delay to the threshold = R C ln(VDD / Vth)", abs(L["t_res"] / (R * Ct * math.log(VDD / Vs)) - 1) < 1e-12,
       f"{L['t_res'] * 1e12:.2f} ps")
    v2 = L["noise"]["ramp source"] + L["noise"]["ramp reset"]
    ck("Liu eq. (24): V_n^2 = kT / C_total", abs(v2 / (kT / Ct) - 1) < 1e-12, f"{math.sqrt(v2) * 1e6:.1f} uV rms")
    ck("Liu eq. (25): sigma_t^2 = kT R^2 C_total / V_SAMP0^2", abs(v2 / L["K"] ** 2 / (kT * R ** 2 * Ct / Vs ** 2) - 1) < 1e-12,
       f"{math.sqrt(v2) / abs(L['K']) * 1e15:.1f} fs rms")
    # Wu et al. eq. (1): K_SPD = K_slope / (2 pi fref) = 48 / (2 pi) for 104 MHz and 5 GV/s (RC ramp)
    fw = 104e6
    pw = block_params(TYP, dict(shape="rc", r=(1.0 - 0.5) / (5e9 * 1e-12), c=1e-12, v0=0.1, vtop=1.0, vth=0.5))
    amp_w, _, _, _, _ = pd_model("slope_spd", pw, fw, 0.5)
    ck("Wu eq. (1): K_SPD = K_slope / (2 pi fref) = 48 / (2 pi) V/rad", abs(amp_w / (5e9 / (2 * math.pi * fw)) - 1) < 1e-12
       and abs(amp_w / (48 / (2 * math.pi)) - 1) < 3e-3, f"{amp_w:.3f} V/rad (48 / 2 pi = {48 / (2 * math.pi):.3f})")
    # Wu: 200 fF keeps the sampler floor below -170 dBc/Hz (reference phase): kT/CS1, and with the CS2 sharing
    pw2 = dict(pw, cs=200e-15, ch=200e-15, gamma=0.0, rst=0, ktc=1)
    Lw = slope_lock(pw2, 0.5, fw)
    first = kT / 200e-15 / amp_w ** 2 / fw
    both = Lw["noise"]["sampler"] / amp_w ** 2 / fw
    ck("Wu: kT/CS1 with CS1 = 200 fF is below -170 dBc/Hz (reference phase)", 10 * math.log10(first) < -170,
       f"{10 * math.log10(first):.1f} dBc/Hz; with the CS2 sharing term {10 * math.log10(both):.1f} dBc/Hz")

    # ---------------------------------------------------------------- D. linear model
    print("D. linear model")
    lib = cases.library()
    d = cases.diagram("rs", False, False)
    pd_p = slope_params("ic", K, gamma=1.0, rst=1, ktc=1, ch=0.17e-12)
    for bk in d["blocks"]:
        if bk["id"] == "pd":
            bk["type"], bk["params"] = "slope_spd", pd_p
    m = from_diagram(d, lib)
    ck("from_diagram knows slope_spd: ramp source, ramp reset, sampler",
       set(m.contributions(np.array([1e5]))) >= {"ramp source", "ramp reset", "sampler"})
    d2 = cases.diagram("rs", False, False)
    m2 = from_diagram(d2, lib)
    f = np.geomspace(1e5, 7e7, 30)
    lam = 1e-12 / 1.17e-12
    D = lam / (1 - (1 - lam) * np.exp(-2j * np.pi * f / FREF))
    ck("loop gain = the sine PD's (same slope) times lam / (1 - (1 - lam) z^-1)",
       np.allclose(m.loop_sd(f), m2.loop_sd(f) * D, rtol=1e-10),
       f"fc {m.metrics()[0] / 1e6:.3f} vs {m2.metrics()[0] / 1e6:.3f} MHz, PM {m.metrics()[1]:.1f} vs {m2.metrics()[1]:.1f} deg")
    Lr = m.contributions(np.array([1e3]))
    sig_t2 = 2 * kT * pd_p["gsrc"] * (0.25 / K) / pd_p["i"] ** 2
    hand = (2 * math.pi * m.fvco) ** 2 * sig_t2 / FREF
    ck("in-band 'ramp source' = (2 pi f_vco)^2 2 k T gamma gsrc t_res / I^2 / fref", abs(Lr["ramp source"][0] / hand - 1) < 1e-3,
       f"{10 * math.log10(Lr['ramp source'][0]):.2f} vs {10 * math.log10(hand):.2f} dBc/Hz")
    hand_r = (2 * math.pi * m.fvco) ** 2 * kT / (pd_p["i"] * K) / FREF
    ck("in-band 'ramp reset' = (2 pi f_vco)^2 kT / (I SR) / fref", abs(Lr["ramp reset"][0] / hand_r - 1) < 1e-3,
       f"{10 * math.log10(Lr['ramp reset'][0]):.2f} vs {10 * math.log10(hand_r):.2f} dBc/Hz")
    try:
        pd_model("slope_spd", slope_params("ic", K), FREF, vref=1.2)
        ck("a lock level the ramp never reaches is refused", False)
    except ValueError as e:
        ck("a lock level the ramp never reaches is refused", True, str(e)[:60])

    # ---------------------------------------------------------------- E. closed loop, deterministic
    print("E. closed loop, noise off: reference phase step vs 1 / (1 + L(z))")
    print(f"   {'case':44s} {'fc (MHz)':>9s} {'PM':>6s}   max |measured - linear|")
    worst = 0.0
    todo = [("ideal I/C", "ic", False, False, {}),
            ("I/C, r_out = 3 kohm", "ic_ro", True, True, {}),
            ("RC", "rc", False, True, {}),
            ("I/C, free-running window (gate 0)", "ic", True, False, {"gate": 0, "win": 0.5}),
            ("I/C, 1 pF into 0.17 pF (Jin)", "ic", True, True, {"ch": 0.17e-12}),
            ("RC, CS1 = CS2 = 200 fF (Wu)", "rc", False, False, {"cs": 0.2e-12, "ch": 0.2e-12})]
    for label, kind, wide, pulsed, extra in todo:
        delta = 1e-4 / cases.F0
        dd = cases.diagram("rs", wide, pulsed, cycles=K0 + AFTER, pn_cycles=K0 + AFTER,
                           ref_type="ref_step", ref_params={"delta": delta, "k0": K0})
        a = cases.design("rs", wide, pulsed)["amp"]
        for bk in dd["blocks"]:
            if bk["id"] == "pd":
                bk["type"], bk["params"] = "slope_spd", slope_params(kind, 2 * math.pi * FREF * a, **extra)
        dd = only_noise(dd, lib)
        r = run(dd, lib)
        # the slope PD locks with the divider edge t_res after the reference edge: measure from the settled offset
        e = r.times["ref.t"] - r.times["core.t"]
        x = (e[K0:] - e[K0 - 1]) / delta
        mm = from_diagram(dd, lib)
        y = linear_step(mm, len(x))
        fc, pm = mm.metrics()
        err = np.max(np.abs(x - y))
        worst = max(worst, err)
        print(f"   {label:44s} {fc / 1e6:9.3f} {pm:6.1f}   {err:.2e}")
    ck("step response within 1e-4 of the linear model (every case)", worst < 1e-4, f"worst {worst:.2e}")

    print("all passed" if ck.ok else "FAILURES")
    return 0 if ck.ok else 1


if __name__ == "__main__":
    sys.exit(main())
