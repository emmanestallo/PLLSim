"""Checks of the slope sampling PD (blocks/slope_spd.py: an RC ramp, v = vdd + (v0 - vdd) exp(-(div - ref) / (r cs)),
v0 for an early divider edge, sampled on cs and optionally shared into ch) against closed forms, a brute-force noise
simulation of the circuit, the published equations it is built from, and the linear model.

A. The block alone: the ramp; the lock point t_res = tau ln((vdd - v0)/(vdd - vref)) and the slope there,
   (vdd - vref)/tau, by a numerical derivative; the on-time is div - ref (an early divider edge reads v0, a late one
   creeps toward vdd and never passes it); the comparator sign; a falling ramp; charge sharing; that switching a
   source off leaves the random stream.
B. Noise: the per-cycle variance of each source (Monte Carlo of the block) against the closed form, and the closed
   form against an Euler-Maruyama simulation of cs dv/dt = (vdd - v)/r + i_n from the circuit equation alone
   (white i_n of one-sided density 4kT/r, so var(dQ) = (2kT/r) dt): the total is kT/cs at any on-time, the reset's
   share decays as exp(-2t/tau) and the resistor's builds up as its complement. The charge sharing of cs into ch
   against an Euler-Maruyama simulation of a noisy switch between two floating capacitors, with either one the
   smaller (1 pF into 0.17 pF, 0.2 pF into 1 pF), and the hold of the RC ramp settling to kT/ch (equipartition).
   The optional current-source term (gamma > 0): 4 kT gamma I dt / (veff cs^2) at two on-times, the total
   kT/cs (1 + 4 gamma K t_res / veff) (Jin et al., eq. 1), the linear model's term, and that gamma = 0 changes
   nothing (samples and random stream).
C. Published equations:
   - Wu et al., JSSC 54(5) 2019: eq. (1), K_SPD = K_slope / (2 pi f_ref) at 104 MHz and 5 GV/s (the slope at the
     sampling point); eq. (5), the two-stage sampler IIR lam / (1 - (1 - lam) z^-1) with lam = CS1 / (CS1 + CS2)
     (without its half-cycle delay); "200 fF ... keep the sampler PN floor below -170 dBc/Hz"; Sec. IV-B, the RC
     ramp's curvature is negligible next to the DTC once the phase error moves by only a few ps.
   - Liu et al., JSSC 2026, eq. (24): the RC sampler's noise is kT/C whatever the on-time.
   - Mercandelli et al., JSSC 2022, eq. (2), K_pd = I_spd / C1 (their pMOS switch near lock, saturated, analysed as a
     current generator): a constant-current ramp is the RC's limit tau >> t_res at fixed (vdd - v0)/r, slope I/C
     and noise 2 kT t / (r cs^2), a source of noise conductance 1/r.
D. Linear model: pd_model / slope_lock against the block at lock; the IIR in the loop gain; the in-band levels.
E. Closed loop, every noise source off: the response to a reference phase step against 1 / (1 + L(z)) of the linear
   model (as tests/test_step.py), with and without a hold capacitor (Jin et al.'s 1 pF into 0.17 pF; Wu et al.'s
   CS1 = CS2 = 200 fF).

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
QUIET = dict(res=0, rst=0, ktc=0)        # the internal noise switches, all off


def make(n=1, seed=1, **p):
    b = SimpleNamespace(**block_params(TYP, p, switches=True))
    b.sim = Sim(fref=FREF, cycles=n, seed=seed, pn_cycles=1)
    TYP.reset(b)
    return b


def sample(b, dt, k=0):
    """(v, e) for a divider edge dt after the reference edge."""
    b.sim.k = k
    ref = 1000 * T
    return TYP.step(b, ref, ref + dt)


def euler_maruyama(p, times, reset=True, resistor=True, trials=100_000, per_tau=400, seed=7):
    """var of v(t) at `times` from the circuit alone: cs dv = (vdd - v) / r dt + dQ, dQ the resistor's white noise
    (one-sided 4kT/r, so var(dQ) = (2kT/r) dt), the reset's kT/cs at t = 0. Either part can be left out. The steps
    (at most tau / per_tau) land on each of `times`."""
    rng = np.random.default_rng(seed)
    c, r, vdd = p["cs"], p["r"], p["vdd"]
    v = p["v0"] + (rng.standard_normal(trials) * math.sqrt(kT / c) if reset else 0.0)
    out, t = [], 0.0
    for target in sorted(times):
        m = max(1, math.ceil((target - t) * per_tau / (r * c)))
        h = (target - t) / m
        for _ in range(m):
            dq = rng.standard_normal(trials) * math.sqrt(2 * kT / r * h) if resistor else 0.0
            v = v + ((vdd - v) / r * h + dq) / c
        t = target
        out.append(v.var())
    return np.array(out)


class Checks:
    def __init__(self):
        self.ok = True
        self.n = 0

    def __call__(self, name, good, detail=""):
        self.ok &= bool(good)
        self.n += 1
        print(f"{'PASS' if good else 'FAIL'}  {name:72s} {detail}")


def slope_params(K, vref=0.5, cs=1e-12, v0=0.25, vdd=1.0, **extra):
    """slope_spd parameters with slope K (V/s) at the lock level vref on the sampling capacitor cs: r is
    (vdd - vref) / (K cs), the ramp starts at v0 = 0.25 V and charges toward vdd = 1 V."""
    p = dict(r=(vdd - vref) / (K * cs), cs=cs, v0=v0, vdd=vdd, vth=vref)
    p.update(extra)
    return block_params(TYP, p, switches=True)


def main():
    ck = Checks()

    # ---------------------------------------------------------------- A. the block alone
    print("A. block alone")
    K = 2 * math.pi * FREF * 0.5                                    # the sine PD's gain at 0.5 V: 0.471 V/ns
    p = slope_params(K, **QUIET)
    tau = p["r"] * p["cs"]
    b = make(**p)
    ts = np.array([1e-12, 0.1e-9, 0.4e-9, 1.0e-9, 3.0e-9])
    got = np.array([sample(b, t)[0] for t in ts])
    want = p["vdd"] + (p["v0"] - p["vdd"]) * np.exp(-ts / tau)
    ck("ramp = vdd + (v0 - vdd) exp(-dt / (r cs))", np.max(np.abs(got - want)) < 1e-12,
       f"max err {np.max(np.abs(got - want)):.1e} V (tau = {tau * 1e9:.4f} ns)")
    L = slope_lock(p, 0.5)
    h = 1e-14
    kn = (sample(b, L["t_res"] + h)[0] - sample(b, L["t_res"] - h)[0]) / (2 * h)
    ck("sample at t_res = tau ln((vdd - v0)/(vdd - vref)) is vref; slope there (vdd - vref)/tau",
       abs(sample(b, L["t_res"])[0] - 0.5) < 1e-12 and abs(kn / K - 1) < 1e-6 and abs(L["K"] / K - 1) < 1e-12,
       f"t_res {L['t_res'] * 1e9:.4f} ns, slope {kn / 1e9:.5f} V/ns (start slope {(p['vdd'] - p['v0']) / tau / 1e9:.3f})")
    ck("comparator +1 late, -1 early", sample(b, L["t_res"] + 1e-12)[1] == 1 and sample(b, L["t_res"] - 1e-12)[1] == -1)
    ck("divider edge before the reference edge: no charge, the sample is v0",
       sample(b, -0.3e-9)[0] == p["v0"] and sample(b, 0.0)[0] == p["v0"])
    late = [sample(b, t)[0] for t in (2e-9, 0.7 * T, 3.4 * T, 40 * T)]
    ck("a late edge creeps toward vdd and never passes it (no wrap)",
       all(np.diff(late) >= 0) and max(late) <= p["vdd"] and late[-1] > p["vdd"] - 1e-9, f"{late[0]:.4f} ... {late[-1]:.6f} V")
    pf = dict(p, v0=0.75, vdd=0.0, vth=0.5)                         # a discharge toward ground (Liu et al.)
    bf = make(**pf)
    Lf = slope_lock(pf, 0.5)
    ck("falling ramp: negative slope, comparator still +1 when late", sample(bf, Lf["t_res"] + 1e-12)[1] == 1
       and sample(bf, Lf["t_res"] - 1e-12)[1] == -1 and sample(bf, Lf["t_res"] + 1e-12)[0] < 0.5 and Lf["K"] < 0,
       f"K = {Lf['K'] / 1e9:.4f} V/ns")
    # charge sharing: step response of the held voltage is 1 - (1 - lam)^(k+1)  (Wu eq. 5 without z^-0.5)
    for cs_, ch in ((1e-12, 0.17e-12), (0.2e-12, 0.2e-12)):
        pc = slope_params(K, cs=cs_, ch=ch, **QUIET)
        bc = make(**pc)
        lam = cs_ / (cs_ + ch)
        Lc = slope_lock(pc, 0.5)
        dv = 1e-4
        y = np.array([sample(bc, Lc["t_res"] + dv / K, k)[0] - 0.5 for k in range(12)]) / dv
        want = 1 - (1 - lam) ** (np.arange(12) + 1)
        ck(f"charge sharing cs = {cs_ * 1e15:.0f} fF into ch = {ch * 1e15:.0f} fF: step = 1 - (1 - lam)^(k+1)",
           np.max(np.abs(y - want)) < 1e-3, f"lam = {lam:.4f} (Jin: 1 pF / 0.17 pF; Wu: CS1 = CS2)")
    s1, s2 = Sim(fref=FREF, cycles=1000, seed=5), Sim(fref=FREF, cycles=1000, seed=5)
    for s_, q in ((s1, QUIET), (s2, dict(ch=0.2e-12))):
        bb = SimpleNamespace(**block_params(TYP, q, switches=True))
        bb.sim = s_
        TYP.reset(bb)
    ck("random stream left for other blocks is the same with noise on or off",
       s1.rng.standard_normal() == s2.rng.standard_normal())

    # ---------------------------------------------------------------- B. noise
    print("B. noise: block (Monte Carlo) vs closed form vs Euler-Maruyama of the circuit")
    n = 200_000
    tol = 4 * math.sqrt(2 / n)
    for src, name in (("res", "ramp resistor"), ("rst", "ramp reset")):
        q = dict(QUIET, **{src: None})
        p = slope_params(K, **q)
        L = slope_lock(p, 0.5)
        b = make(n=n, **p)
        x = np.array([sample(b, L["t_res"], k)[0] for k in range(n)]) - 0.5
        want = L["noise"][name]
        err = x.var() / want - 1
        ck(f"{name:13s} at t_res: block var vs closed form",
           abs(err) < tol, f"{x.var():.4e} vs {want:.4e} V^2 ({err * 100:+.2f} %, tol {tol * 100:.1f} %)")
    p = slope_params(K)
    tau = p["r"] * p["cs"]
    b = make(n=n, **p)
    for dt in (-0.2e-9, 0.1e-9, 3e-9):
        x = np.array([sample(b, dt, k)[0] for k in range(n)])
        err = x.var() / (kT / p["cs"]) - 1
        ck(f"block total at dt = {dt * 1e9:+.1f} ns is kT/cs (Liu et al., eq. 24)", abs(err) < tol,
           f"{x.var():.4e} vs {kT / p['cs']:.4e} V^2 ({err * 100:+.2f} %)")
    times = [0.1e-9, slope_lock(p, 0.5)["t_res"], 1.5e-9, 4e-9]
    d = np.exp(-2 * np.array(times) / tau)
    for reset, resistor, label, cf in ((True, True, "total", np.full(len(times), kT / p["cs"])),
                                       (True, False, "reset only", kT / p["cs"] * d),
                                       (False, True, "resistor only", kT / p["cs"] * (1 - d))):
        em = euler_maruyama(p, times, reset=reset, resistor=resistor)
        err = np.max(np.abs(em / cf - 1))
        ck(f"circuit (Euler-Maruyama) vs closed form, {label}, at 0.1, t_res, 1.5, 4 ns", err < 0.03,
           f"max dev {err * 100:.2f} % (100k trials, tau/400 steps)  var {em[1]:.3e} V^2 at t_res")
    blk = np.array([sum(slope_lock(p, p["vdd"] + (p["v0"] - p["vdd"]) * math.exp(-t / tau))["noise"].values())
                    for t in times])
    ck("slope_lock's ramp noise is kT/cs at every lock level", np.allclose(blk, kT / p["cs"], rtol=1e-12))

    # current-source ramp (gamma > 0): a far rail (vdd = 5 V from v0 = 0.1 V, nearly a current source) plus the
    # source's channel noise var_cs = 4 kT gamma I dt / (veff cs^2), I = |vdd - v0| / r (Jin et al., eq. 1)
    gam, veff = 1.0, 0.2
    pg = slope_params(4e9, v0=0.1, vdd=5.0, gamma=gam, veff=veff)
    Lg = slope_lock(pg, 0.5)
    I = (pg["vdd"] - pg["v0"]) / pg["r"]
    for dt, label in ((Lg["t_res"], "t_res"), (37e-12, "37 ps")):
        want = 4 * kT * gam * I * dt / (veff * pg["cs"] ** 2)
        b = make(n=n, **dict(pg, **QUIET))                          # the current source alone
        x = np.array([sample(b, dt, k)[0] for k in range(n)])
        err = x.var() / want - 1
        ck(f"current source alone at dt = {label}: var = 4 kT gamma I dt / (veff cs^2)", abs(err) < tol,
           f"{x.var():.4e} vs {want:.4e} V^2 ({err * 100:+.2f} %, tol {tol * 100:.1f} %)")
    want = 4 * kT * gam * I * Lg["t_res"] / (veff * pg["cs"] ** 2)
    jin = kT / pg["cs"] * 4 * gam * (I / pg["cs"]) * Lg["t_res"] / veff
    b = make(n=n, **pg)
    x = np.array([sample(b, Lg["t_res"], k)[0] for k in range(n)]) - 0.5
    err = x.var() / (kT / pg["cs"] + want) - 1
    ck("all sources at t_res: kT/cs (1 + 4 gamma K t_res / veff), K = I / cs", abs(err) < tol and abs(jin / want - 1) < 1e-12,
       f"{x.var():.4e} vs {kT / pg['cs'] + want:.4e} V^2 ({err * 100:+.2f} %), x {1 + want / (kT / pg['cs']):.3f} of kT/cs")
    ck("slope_lock: 'ramp current source' = the same closed form at t_res",
       abs(Lg["noise"]["ramp current source"] / want - 1) < 1e-12, f"{Lg['noise']['ramp current source']:.4e} V^2")
    # gamma = 0 is the block without the term: the same samples and the same shared random stream; gamma > 0 draws
    # from the block's own generator, so the shared stream is the same with it on; the isrc switch off is gamma = 0
    ps = slope_params(K)
    sims = [Sim(fref=FREF, cycles=2000, seed=9) for _ in range(4)]
    outs = []
    for s_, q in zip(sims, (dict(), dict(gamma=0.0, veff=0.3), dict(gamma=1.0), dict(gamma=1.0, isrc=0))):
        bb = SimpleNamespace(**block_params(TYP, dict(ps, **q), switches=True))
        bb.sim = s_
        TYP.reset(bb)
        outs.append(np.array([sample(bb, 0.2e-9, k)[0] for k in range(2000)]))
    nxt = [s_.rng.standard_normal() for s_ in sims]
    ck("gamma = 0: the same samples and random stream as the block without the parameter",
       np.array_equal(outs[0], outs[1]) and nxt[0] == nxt[1])
    ck("gamma > 0: the shared random stream is unchanged; isrc off gives the gamma = 0 samples",
       len(set(nxt)) == 1 and not np.array_equal(outs[0], outs[2]) and np.array_equal(outs[0], outs[3]))

    # charge sharing, from the circuit: a switch between cs and ch, which are otherwise floating (the charging has
    # stopped at the divider edge), its thermal current between them
    def em_switch(ca, cb, rsw=300.0, trials=100_000, seed=11):
        """Variance left on cb after a switch rsw between ca and cb, both starting noiseless, has settled."""
        rng = np.random.default_rng(seed)
        tau_s = rsw * ca * cb / (ca + cb)
        hh = tau_s / 100
        va, vb = np.zeros(trials), np.zeros(trials)
        for _ in range(1200):                                       # 12 tau
            i = (va - vb) / rsw + rng.standard_normal(trials) * math.sqrt(2 * kT / rsw / hh)   # (S/2)/h, S = 4kT/R
            va -= i * hh / ca
            vb += i * hh / cb
        return vb.var()

    def held_var(p, n=200_000):
        L = slope_lock(p, 0.5)
        b = make(n=n, **p)
        x = np.array([sample(b, L["t_res"], k)[0] for k in range(n)]) - 0.5
        return x[2000:].var(), L

    def ar1_tol(lam, n=198_000):
        """4 sigma of a variance estimated from n samples of an AR(1) with pole 1 - lam."""
        r = 1 - lam
        return 4 * math.sqrt(2 * (1 + r * r) / ((1 - r * r) * n))
    # the switch noise is kT over cs and ch in series, so the smaller capacitor sets it: test either one smaller
    for cs_, ch_, who in ((1e-12, 0.17e-12, "Jin: ch the smaller"), (0.2e-12, 1e-12, "cs the smaller")):
        em_sh = em_switch(cs_, ch_)
        p = slope_params(K, cs=cs_, res=0, rst=0, ch=ch_)
        v, L = held_var(p)
        lam = L["lam"]
        got = v * (1 - (1 - lam) ** 2)                              # the held voltage is AR(1): undo it
        ck(f"sharing {cs_ * 1e12:g} pF into {ch_ * 1e12:g} pF: per-cycle noise on ch vs the circuit ({who})",
           abs(got / em_sh - 1) < 0.04, f"{got:.4e} vs {em_sh:.4e} V^2 (lam kT/ch = {lam * kT / ch_:.3e}; "
           f"kT/(cs+ch) would be {kT / (cs_ + ch_):.3e})")
        ck(f"  linear model's sampler term = circuit / lam^2 = kT/C_series ({cs_ * 1e12:g} pF, {ch_ * 1e12:g} pF)",
           abs(L["noise"]["sampler"] / (em_sh / lam ** 2) - 1) < 0.04,
           f"{L['noise']['sampler']:.4e} vs {em_sh / lam ** 2:.4e} V^2 (kT/min = {kT / min(cs_, ch_):.3e})")
    for cs_, ch_ in ((0.2e-12, 1e-12), (1e-12, 0.17e-12)):
        p = slope_params(K, cs=cs_, ch=ch_)
        v, L = held_var(p)
        ck(f"RC ramp (kT/cs) on {cs_ * 1e12:g} pF shared into {ch_ * 1e12:g} pF: the hold settles to kT/ch",
           abs(v / (kT / ch_) - 1) < ar1_tol(L["lam"]), f"{v:.4e} vs {kT / ch_:.4e} V^2 (tol {ar1_tol(L['lam']) * 100:.1f} %)")

    # ---------------------------------------------------------------- C. published equations
    print("C. published equations")
    # Wu et al. eq. (1): K_SPD = K_slope / (2 pi fref) = 48 / (2 pi) for 104 MHz and 5 GV/s at the sampling point
    fw = 104e6
    pw = slope_params(5e9, cs=200e-15, ch=200e-15, v0=0.0, vdd=1.0)
    amp_w, _, _, nw, lam_w = pd_model("slope_spd", pw, fw, 0.5)
    ck("Wu eq. (1): K_SPD = K_slope / (2 pi fref) = 48 / (2 pi) V/rad, K_slope the slope at lock",
       abs(amp_w / (5e9 / (2 * math.pi * fw)) - 1) < 1e-12 and abs(amp_w / (48 / (2 * math.pi)) - 1) < 3e-3,
       f"{amp_w:.3f} V/rad (48 / 2 pi = {48 / (2 * math.pi):.3f}); r = {pw['r']:.0f} ohm, tau = {pw['r'] * 200e-15 * 1e12:.0f} ps")
    # Wu: 200 fF keeps the sampler floor below -170 dBc/Hz (reference phase): the ramp's kT/CS1, and with CS2 sharing
    first = (nw["ramp reset"] + nw["ramp resistor"]) / amp_w ** 2 / fw
    both = sum(nw.values()) / amp_w ** 2 / fw
    ck("Wu: the ramp's kT/CS1 (200 fF) is below -170 dBc/Hz (reference phase); with CS2 sharing 3kT/CS1",
       10 * math.log10(first) < -170 and abs(both / first - 3) < 1e-12 and abs(lam_w - 0.5) < 1e-12,
       f"{10 * math.log10(first):.1f} dBc/Hz; with the CS2 sharing {10 * math.log10(both):.1f} dBc/Hz")
    # Wu Sec. IV-B: the curvature is negligible next to the DTC once the error moves by a few ps: the time error of
    # reading the bent ramp with the lock slope, over +-3 ps around lock, against their 642 fs DTC LSB
    Lw = slope_lock(pw, 0.5)
    bw = make(**dict(pw, **QUIET, ch=0.0))
    dts = np.linspace(-3e-12, 3e-12, 61)
    inl = max(abs((sample(bw, Lw["t_res"] + x)[0] - 0.5) / Lw["K"] - x) for x in dts)
    ck("Wu Sec. IV-B: curvature over +-3 ps around lock is far below a DTC LSB (642 fs)", inl < 0.1 * 642e-15,
       f"{inl * 1e15:.1f} fs = dt^2/(2 tau) ({(3e-12) ** 2 / (2 * pw['r'] * 200e-15) * 1e15:.1f} fs)")
    # a constant-current ramp is the RC's limit tau >> t_res with (vdd - v0)/r = I: Mercandelli eq. (2), 15.1 V/ns
    # with 3.775 mA into C1 = 250 fF; the resistor's noise is then 2 kT t / (r cs^2), a source with gn = 1/r
    I, c1 = 15.1e9 * 250e-15, 250e-15
    pm_ = block_params(TYP, dict(r=1000.0 / I, cs=c1, v0=0.0, vdd=1000.0, vth=0.38, **QUIET), switches=True)
    bm = make(**pm_)
    km = (sample(bm, 30e-12)[0] - sample(bm, 20e-12)[0]) / 10e-12
    pq = dict(pm_, res=None)
    vlock = sample(bm, 25e-12)[0]
    res = slope_lock(pq, vlock)["noise"]["ramp resistor"]
    want = 2 * kT * 25e-12 / (pm_["r"] * c1 ** 2)
    ck("constant current is the RC's limit: Mercandelli eq. (2) K_pd = I/C1 = 15.1 V/ns, noise of gn = 1/r",
       abs(km / 15.1e9 - 1) < 1e-3 and abs(res / want - 1) < 1e-3, f"{km / 1e9:.3f} V/ns, {res:.3e} vs {want:.3e} V^2")

    # ---------------------------------------------------------------- D. linear model
    print("D. linear model")
    lib = cases.library()
    d = cases.diagram("rs", False, False)
    pd_p = slope_params(K, ch=0.17e-12)
    for bk in d["blocks"]:
        if bk["id"] == "pd":
            bk["type"], bk["params"] = "slope_spd", pd_p
    m = from_diagram(d, lib)
    ck("from_diagram knows slope_spd: ramp resistor, ramp reset, sampler",
       set(m.contributions(np.array([1e5]))) >= {"ramp resistor", "ramp reset", "sampler"})
    d2 = cases.diagram("rs", False, False)
    m2 = from_diagram(d2, lib)
    f = np.geomspace(1e5, 7e7, 30)
    lam = 1e-12 / 1.17e-12
    D = lam / (1 - (1 - lam) * np.exp(-2j * np.pi * f / FREF))
    ck("loop gain = the sine PD's (same slope at lock) times lam / (1 - (1 - lam) z^-1)",
       np.allclose(m.loop_sd(f), m2.loop_sd(f) * D, rtol=1e-10),
       f"fc {m.metrics()[0] / 1e6:.3f} vs {m2.metrics()[0] / 1e6:.3f} MHz, PM {m.metrics()[1]:.1f} vs {m2.metrics()[1]:.1f} deg")
    Lr = m.contributions(np.array([1e3]))
    dd_ = ((pd_p["vdd"] - 0.5) / (pd_p["vdd"] - pd_p["v0"])) ** 2
    tot = (2 * math.pi * m.fvco) ** 2 * kT / (pd_p["cs"] * K ** 2) / FREF
    ck("in-band ramp total = (2 pi f_vco)^2 kT / (cs K^2) / fref",
       abs((Lr["ramp resistor"][0] + Lr["ramp reset"][0]) / tot - 1) < 1e-3,
       f"{10 * math.log10(Lr['ramp resistor'][0] + Lr['ramp reset'][0]):.2f} vs {10 * math.log10(tot):.2f} dBc/Hz")
    ck("in-band split: reset ((vdd - vref)/(vdd - v0))^2 of it, the resistor the rest",
       abs(Lr["ramp reset"][0] / (tot * dd_) - 1) < 1e-3 and abs(Lr["ramp resistor"][0] / (tot * (1 - dd_)) - 1) < 1e-3,
       f"reset {10 * math.log10(Lr['ramp reset'][0]):.2f}, resistor {10 * math.log10(Lr['ramp resistor'][0]):.2f} dBc/Hz "
       f"(share {dd_:.3f} / {1 - dd_:.3f})")
    try:
        pd_model("slope_spd", slope_params(K), FREF, vref=1.2)
        ck("a lock level the ramp never reaches is refused", False)
    except ValueError as e:
        ck("a lock level the ramp never reaches is refused", True, str(e)[:60])

    # ---------------------------------------------------------------- E. closed loop, deterministic
    print("E. closed loop, noise off: reference phase step vs 1 / (1 + L(z))")
    print(f"   {'case':44s} {'fc (MHz)':>9s} {'PM':>6s}   max |measured - linear|")
    worst = 0.0
    todo = [("RC, narrow loop", False, False, {}),
            ("RC, wide loop, pulsed current", True, True, {}),
            ("RC, 1 pF into 0.17 pF (Jin)", True, True, {"ch": 0.17e-12}),
            ("RC, CS1 = CS2 = 200 fF (Wu)", False, False, {"cs": 0.2e-12, "ch": 0.2e-12})]
    for label, wide, pulsed, extra in todo:
        delta = 1e-4 / cases.F0
        dd = cases.diagram("rs", wide, pulsed, cycles=K0 + AFTER, pn_cycles=K0 + AFTER,
                           ref_type="ref_step", ref_params={"delta": delta, "k0": K0})
        a = cases.design("rs", wide, pulsed)["amp"]
        for bk in dd["blocks"]:
            if bk["id"] == "pd":
                bk["type"], bk["params"] = "slope_spd", slope_params(2 * math.pi * FREF * a, **extra)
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

    print(f"{ck.n} checks: " + ("all passed" if ck.ok else "FAILURES"))
    return 0 if ck.ok else 1


if __name__ == "__main__":
    sys.exit(main())
