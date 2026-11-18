"""Checks of the slope sampling PD (blocks/slope_spd.py: v = v0 + (i/cs)(div - ref), clipped to v0 and vtop, sampled
on cs and optionally shared into ch) against closed forms, a brute-force noise simulation, the published equations it
is built from, and the linear model.

A. The block alone: the ramp v0 + (i/cs) dt; the lock point and slope; the on-time is div - ref (an early divider
   edge reads v0, a late one past the ramp reads vtop, however late); the comparator sign; a falling ramp; charge
   sharing; that switching a source off leaves the random stream.
B. Noise: the per-cycle variance of each source (Monte Carlo of the block) against the closed form, and the closed
   form against an Euler-Maruyama simulation of C dv/dt = I + i_n from the circuit equation alone (white i_n of
   one-sided density S, so var(dQ) = S/2 dt). The charge sharing of cs into ch against an Euler-Maruyama simulation
   of a noisy switch between two floating capacitors, with either one the smaller (1 pF into 0.17 pF, 0.2 pF into
   1 pF), and the hold of a noiseless-source ramp settling to kT/ch (equipartition).
C. Published equations:
   - Mercandelli et al., JSSC 57(2) 2022: eq. (2), K_pd = I_spd / C1 (15.1 V/ns); eq. (3), the source term
     S_I dt / C1^2 with S_I = 4 k T gamma gm, which is twice one device's integrated noise (as Liao and Dai's).
   - Liao and Dai, JSSC 56(3) 2021: eq. (1), beta = (I/C) / (2 pi f_vco) = 0.02 and 1 GV/s; eq. (3), the form of the
     in-band sampler noise (with X = 2 in place of the printed 4, see above).
   - Wu et al., JSSC 54(5) 2019: eq. (1), K_SPD = K_slope / (2 pi f_ref) at 104 MHz and 5 GV/s; eq. (5), the
     two-stage sampler IIR lam / (1 - (1 - lam) z^-1) with lam = CS1 / (CS1 + CS2) (without its half-cycle
     delay); "200 fF ... keep the sampler PN floor below -170 dBc/Hz".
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
QUIET = dict(src=0, rst=0, ktc=0)        # the internal noise switches, all off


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


def euler_maruyama(p, times, trials=100_000, steps=600, seed=7):
    """var of v(t) at `times` from C dv = I dt + dQ, dQ white with var (S/2) dt, the reset kT/C at t = 0."""
    rng = np.random.default_rng(seed)
    c = p["cs"]
    S = 4 * kT * p["gn"]                                          # one-sided current-noise density (A^2/Hz)
    v = p["v0"] + rng.standard_normal(trials) * math.sqrt(kT / c)
    h = max(times) / steps
    out, t, j = [], 0.0, 0
    targets = sorted(times)
    for _ in range(steps + 1):
        while j < len(targets) and t >= targets[j] - 1e-6 * h:
            out.append(v.var())
            j += 1
        v = v + p["i"] * h / c + rng.standard_normal(trials) * math.sqrt(S / 2 * h) / c
        t += h
    return np.array(out)


class Checks:
    def __init__(self):
        self.ok = True
        self.n = 0

    def __call__(self, name, good, detail=""):
        self.ok &= bool(good)
        self.n += 1
        print(f"{'PASS' if good else 'FAIL'}  {name:72s} {detail}")


def slope_params(K, vref=0.5, cs=1e-12, **extra):
    """slope_spd parameters with slope K (V/s) on the sampling capacitor cs, locking at vref from v0 = 0.25 V."""
    p = dict(i=K * cs, cs=cs, v0=0.25, vtop=1.0, vth=vref, gn=2 * K * cs / 0.2)
    p.update(extra)
    return block_params(TYP, p, switches=True)


def main():
    ck = Checks()

    # ---------------------------------------------------------------- A. the block alone
    print("A. block alone")
    K = 2 * math.pi * FREF * 0.5                                    # the sine PD's gain at 0.5 V: 0.471 V/ns
    p = slope_params(K, **QUIET)
    b = make(**p)
    ts = np.array([1e-12, 0.1e-9, 0.4e-9, 1.0e-9, 1.5e-9])
    got = np.array([sample(b, t)[0] for t in ts])
    ck("ramp = v0 + (i / cs) dt", np.max(np.abs(got - (p["v0"] + K * ts))) < 1e-9,
       f"max err {np.max(np.abs(got - (p['v0'] + K * ts))):.1e} V")
    L = slope_lock(p, 0.5)
    h = 1e-13
    kn = (sample(b, L["t_res"] + h)[0] - sample(b, L["t_res"] - h)[0]) / (2 * h)
    ck("sample at t_res = (vref - v0) cs / i is vref, slope there is i / cs",
       abs(sample(b, L["t_res"])[0] - 0.5) < 1e-9 and abs(kn / K - 1) < 1e-6,
       f"t_res {L['t_res'] * 1e9:.4f} ns, slope {kn / 1e9:.5f} V/ns")
    ck("comparator +1 late, -1 early", sample(b, L["t_res"] + 1e-12)[1] == 1 and sample(b, L["t_res"] - 1e-12)[1] == -1)
    ck("divider edge before the reference edge: no charge, the sample is v0",
       sample(b, -0.3e-9)[0] == p["v0"] and sample(b, 0.0)[0] == p["v0"])
    ck("past the ramp the sample stays at vtop, however late (no wrap)",
       all(sample(b, t)[0] == p["vtop"] for t in (2e-9, 0.7 * T, 3.4 * T)), f"(vtop - v0) cs / i = {(p['vtop'] - p['v0']) / K * 1e9:.2f} ns")
    pf = dict(p, i=-p["i"], v0=0.75, vtop=0.0, vth=0.5)              # a discharge
    bf = make(**pf)
    tl = slope_lock(pf, 0.5)["t_res"]
    ck("falling ramp: negative slope, comparator still +1 when late", sample(bf, tl + 1e-12)[1] == 1
       and sample(bf, tl - 1e-12)[1] == -1 and sample(bf, tl + 1e-12)[0] < 0.5)
    # charge sharing: step response of the held voltage is 1 - (1 - lam)^(k+1)  (Wu eq. 5 without z^-0.5)
    for cs_, ch in ((1e-12, 0.17e-12), (0.2e-12, 0.2e-12)):
        pc = slope_params(K, cs=cs_, ch=ch, **QUIET)
        bc = make(**pc)
        lam = cs_ / (cs_ + ch)
        Lc = slope_lock(pc, 0.5)
        dv = 1e-3
        y = np.array([sample(bc, Lc["t_res"] + dv / K, k)[0] - 0.5 for k in range(12)]) / dv
        want = 1 - (1 - lam) ** (np.arange(12) + 1)
        ck(f"charge sharing cs = {cs_ * 1e15:.0f} fF into ch = {ch * 1e15:.0f} fF: step = 1 - (1 - lam)^(k+1)",
           np.max(np.abs(y - want)) < 1e-6, f"lam = {lam:.4f} (Jin: 1 pF / 0.17 pF; Wu: CS1 = CS2)")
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
    for src in ("src", "rst"):
        q = dict(QUIET, **{src: None})
        p = slope_params(K, **q)
        L = slope_lock(p, 0.5)
        b = make(n=n, **p)
        x = np.array([sample(b, L["t_res"], k)[0] for k in range(n)]) - 0.5
        want = L["noise"]["ramp source" if src == "src" else "ramp reset"]
        err = x.var() / want - 1
        ck(f"{'source' if src == 'src' else 'reset '} at t_res: block var vs closed form",
           abs(err) < tol, f"{x.var():.4e} vs {want:.4e} V^2 ({err * 100:+.2f} %, tol {tol * 100:.1f} %)")
    p = slope_params(K)
    times = [0.2e-9, 0.6e-9, 1.5e-9]
    em = euler_maruyama(p, times)
    cf = np.array([kT / p["cs"] + 2 * kT * p["gn"] * t / p["cs"] ** 2 for t in times])
    blk = np.array([sum(slope_lock(p, p["v0"] + K * t)["noise"].values()) for t in times])
    err = np.max(np.abs(em / cf - 1))
    ck("closed form (= slope_lock's) vs Euler-Maruyama at 0.2, 0.6, 1.5 ns", err < 0.03 and np.allclose(blk, cf, rtol=1e-12),
       f"max dev {err * 100:.2f} % (100k trials, 600 steps)  var {cf[1]:.3e} V^2 at 0.6 ns")

    # charge sharing, from the circuit: a switch between cs and ch, which are otherwise floating (the charging has
    # stopped at the divider edge), its thermal current between them
    def em_switch(ca, cb, rsw=300.0, trials=100_000, seed=11):
        """Variance left on cb after a switch rsw between ca and cb, both starting noiseless, has settled."""
        rng = np.random.default_rng(seed)
        tau = rsw * ca * cb / (ca + cb)
        hh = tau / 100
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
        p = slope_params(K, cs=cs_, src=0, rst=0, ch=ch_)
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
        p = slope_params(K, cs=cs_, src=0, ch=ch_)
        v, L = held_var(p)
        ck(f"reset kT/cs on {cs_ * 1e12:g} pF shared into {ch_ * 1e12:g} pF: the hold settles to kT/ch (equipartition)",
           abs(v / (kT / ch_) - 1) < ar1_tol(L["lam"]), f"{v:.4e} vs {kT / ch_:.4e} V^2 (tol {ar1_tol(L['lam']) * 100:.1f} %)")

    # ---------------------------------------------------------------- C. published equations
    print("C. published equations")
    # Mercandelli et al. eq. (2): K_pd = I_spd / C1; their 15.1 V/ns over 51 ps with C1 = 250 fF
    pm_ = block_params(TYP, dict(i=15.1e9 * 250e-15, cs=250e-15, v0=0.0, vtop=15.1e9 * 51e-12, vth=0.38, **QUIET), switches=True)
    bm = make(**pm_)
    km = (sample(bm, 30e-12)[0] - sample(bm, 20e-12)[0]) / 10e-12
    ck("Mercandelli eq. (2): K_pd = I_spd / C1 = 15.1 V/ns (3.775 mA into 250 fF), linear over 51 ps",
       abs(km / 15.1e9 - 1) < 1e-9 and sample(bm, 52e-12)[0] == pm_["vtop"], f"{km / 1e9:.3f} V/ns")
    gm_s, dtos = 10e-3, 25e-12
    pq = dict(pm_, gn=gm_s, src=None)
    src = slope_lock(pq, pq["v0"] + 15.1e9 * dtos)["noise"]["ramp source"]
    SI = 4 * kT * gm_s
    ck("Mercandelli eq. (3): source term S_I dt / C1^2 (S_I = 4kT gamma gm = 4kT gn) is 2x one device's integral",
       abs(src / (SI * dtos / 250e-15 ** 2) - 0.5) < 1e-12, f"{src:.3e} V^2 = 0.5 x {SI * dtos / 250e-15 ** 2:.3e}")
    # Liao and Dai eq. (1): beta = (Is / Cs) / (2 pi f_vco): 0.5 mA, 500 fF, 8 GHz -> 1 GV/s and 0.02
    pi_ = block_params(TYP, dict(i=0.5e-3, cs=500e-15, v0=0.2, vtop=1.0, vth=0.5), switches=True)
    amp, _, _, noise, lam = pd_model("slope_spd", pi_, 100e6, 0.5)
    m = SamplingPLL(100e6, 80, "rs", amp, 1e-3, 0.0, dict(r=1e3, c1=1e-9, c2=1e-11), 1e8, pd_noise=noise)
    ck("Liao & Dai eq. (1): S = 1 GV/s, beta = Is / Cs / (2 pi f_vco) = 0.0199 V/rad",
       abs(amp * 2 * math.pi * 100e6 / 1e9 - 1) < 1e-12 and abs(m.kpd - 0.5e-3 / 500e-15 / (2 * math.pi * 8e9)) < 1e-15,
       f"beta = {m.kpd:.5f}")
    # eq. (3): in-band level of the sampler = kT C w^2 / (I^2 fref) (1 + X gamma gm t_res / C): X = 2 here, 4 printed
    for gm_s, tres in ((5e-3, 62.5e-12), (5e-3, 0.3e-9)):
        pq = block_params(TYP, dict(i=0.5e-3, cs=500e-15, v0=0.5 - 1e9 * tres, vtop=1.0, vth=0.5, gn=gm_s),
                          switches=True)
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
    # Wu et al. eq. (1): K_SPD = K_slope / (2 pi fref) = 48 / (2 pi) for 104 MHz and 5 GV/s
    fw = 104e6
    pw = block_params(TYP, dict(i=5e9 * 200e-15, cs=200e-15, ch=200e-15, v0=0.1, vtop=1.0, vth=0.5, gn=0.0),
                      switches=True)
    amp_w, _, _, nw, lam_w = pd_model("slope_spd", pw, fw, 0.5)
    ck("Wu eq. (1): K_SPD = K_slope / (2 pi fref) = 48 / (2 pi) V/rad", abs(amp_w / (5e9 / (2 * math.pi * fw)) - 1) < 1e-12
       and abs(amp_w / (48 / (2 * math.pi)) - 1) < 3e-3, f"{amp_w:.3f} V/rad (48 / 2 pi = {48 / (2 * math.pi):.3f})")
    # Wu: 200 fF keeps the sampler floor below -170 dBc/Hz (reference phase): kT/CS1, and with the CS2 sharing
    first = nw["ramp reset"] / amp_w ** 2 / fw
    both = sum(nw.values()) / amp_w ** 2 / fw
    ck("Wu: kT/CS1 with CS1 = 200 fF is below -170 dBc/Hz (reference phase); with CS2 sharing 3kT/CS1",
       10 * math.log10(first) < -170 and abs(both / first - 3) < 1e-12 and abs(lam_w - 0.5) < 1e-12,
       f"{10 * math.log10(first):.1f} dBc/Hz; with the CS2 sharing {10 * math.log10(both):.1f} dBc/Hz")

    # ---------------------------------------------------------------- D. linear model
    print("D. linear model")
    lib = cases.library()
    d = cases.diagram("rs", False, False)
    pd_p = slope_params(K, ch=0.17e-12)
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
    sig_t2 = 2 * kT * pd_p["gn"] * (0.25 / K) / pd_p["i"] ** 2
    hand = (2 * math.pi * m.fvco) ** 2 * sig_t2 / FREF
    ck("in-band 'ramp source' = (2 pi f_vco)^2 2 k T gn t_res / I^2 / fref", abs(Lr["ramp source"][0] / hand - 1) < 1e-3,
       f"{10 * math.log10(Lr['ramp source'][0]):.2f} vs {10 * math.log10(hand):.2f} dBc/Hz")
    hand_r = (2 * math.pi * m.fvco) ** 2 * kT / (pd_p["i"] * K) / FREF
    ck("in-band 'ramp reset' = (2 pi f_vco)^2 kT / (I K) / fref", abs(Lr["ramp reset"][0] / hand_r - 1) < 1e-3,
       f"{10 * math.log10(Lr['ramp reset'][0]):.2f} vs {10 * math.log10(hand_r):.2f} dBc/Hz")
    try:
        pd_model("slope_spd", slope_params(K), FREF, vref=1.2)
        ck("a lock level the ramp never reaches is refused", False)
    except ValueError as e:
        ck("a lock level the ramp never reaches is refused", True, str(e)[:60])

    # ---------------------------------------------------------------- E. closed loop, deterministic
    print("E. closed loop, noise off: reference phase step vs 1 / (1 + L(z))")
    print(f"   {'case':44s} {'fc (MHz)':>9s} {'PM':>6s}   max |measured - linear|")
    worst = 0.0
    todo = [("I/C, narrow loop", False, False, {}),
            ("I/C, wide loop, pulsed current", True, True, {}),
            ("I/C, 1 pF into 0.17 pF (Jin)", True, True, {"ch": 0.17e-12}),
            ("I/C, CS1 = CS2 = 200 fF (Wu)", False, False, {"cs": 0.2e-12, "ch": 0.2e-12})]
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
