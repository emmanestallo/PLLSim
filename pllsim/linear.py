"""Phase-domain linear model of a sampling analog PLL (sub-sampling or reference-sampling).

Conventions (same as PLLDesigner/MODEL.md):
- phases are referred to the VCO output, in rad of VCO phase;
- the phase-noise density is L(f) = S_phi one-sided / 2 = S_phi two-sided, in 1/Hz (dBc/Hz);
- rms jitter = sqrt(2 * integral of L df) / (2 pi f_vco).

The loop. Once per reference period T the phase detector takes a sample v_k = kpd * e_k
(e_k in rad of VCO phase; kpd = amp for sub-sampling, amp / N for reference sampling).
gm turns it into a current pulse gm * v_k of width tau that starts at the sampling instant.
The pulse drives the loop filter Z(f), and the VCO integrates: 2 pi kvco / (j 2 pi f).
The continuous response to the sample sequence, scaled by 1/T, is

    G(f) = kpd * gm * (tau / T) * exp(-j pi f tau) * sinc(f tau) * Z(f) * kvco / (j f)

tau = T is the zero-order hold (1 - exp(-j 2 pi f T)) / (j 2 pi f T).

The sampled-data model is exact for a loop that is linear and time-invariant between samples:

    L(f) = sum_n G(f + n fref)             loop gain seen by the sampler
    H    = G / (1 + L)
    sampled inputs (reference, sampler noise):  S_out = |H|^2 * S_in      (S_in folded, two-sided)
    VCO noise:  S_out = |1 - H|^2 * S_vco(f) + |H|^2 * sum_{n != 0} S_vco(f - n fref)

The continuous-time approximation uses H = G / (1 + G) and 1 / (1 + G) instead.
"""
import math

import numpy as np

KB = 1.380649e-23


def rc_impedance(f, r, c1, c2, r3=0.0, c3=0.0, rp=0.0):
    """Transimpedance (V/A) of the current-driven loop filter, from the input current to the VCO node.

    C2 from the input node to ground, R + C1 in series to ground, an optional shunt rp, and an
    optional R3-C3 low-pass section in front of the VCO (r3 = 0: none). c1 = 0 removes the R-C1 branch.
    """
    s = 2j * np.pi * np.asarray(f, float)
    y = s * c2 + (1.0 / rp if rp > 0 else 0.0)
    if c1 > 0:
        y = y + s * c1 / (1 + s * r * c1)
    h3 = 1.0
    if r3 > 0:
        y = y + s * c3 / (1 + s * r3 * c3)
        h3 = 1.0 / (1 + s * r3 * c3)
    return h3 / y


class SamplingPLL:
    """Linear model of a sampling PLL. All frequencies in Hz, times in s.

    mode   "ss" (the reference samples the VCO; kpd = amp) or "rs" (the divider edge samples the
           reference sine; kpd = amp / N)
    tau    current-pulse width; tau <= 0 or >= T means the current flows for the whole period
    lf     dict of loop-filter values for rc_impedance (r, c1, c2, r3, c3, rp)
    noise  ref_dbc: white reference phase-noise floor (dBc/Hz at fref; None = off)
           vco_jitter: rms period jitter per VCO cycle (white FM, L = f0^3 sigma^2 / f^2)
           cs, temp: sampling capacitor (kT/C on each sample; 0 = off)
           pd_noise: {name: V^2 per sample} of further white noise on the sample, referred to the PD input
                     (the slope PD's ramp source, ramp reset and sampling stages; see pd_model)
    lam    charge sharing into a hold capacitor after the sampler: the held voltage follows
           v[k] = lam * sample[k] + (1 - lam) * v[k-1], so the loop gain carries lam / (1 - (1 - lam) z^-1).
           It is periodic in fref, so it factors out of the alias sum. 1 = none.

    A slope PD (slope_spd) enters as amp = K / (2 pi fref): the small-signal gain of a ramp of slope K V/s at the
    lock point equals that of a sine of amplitude amp, so kpd = K / (2 pi f_vco) V per rad of VCO phase.
    """

    def __init__(self, fref, N, mode, amp, gm, tau, lf, kvco,
                 ref_dbc=None, vco_jitter=0.0, cs=0.0, temp=300.0, nalias=500, pd_noise=None, lam=1.0):
        self.fref, self.T, self.N = float(fref), 1.0 / float(fref), float(N)
        self.fvco = self.N * self.fref
        self.mode = mode
        self.amp, self.gm, self.kvco = float(amp), float(gm), float(kvco)
        self.kpd = self.amp if mode == "ss" else self.amp / self.N          # V per rad of VCO phase
        self.tau = self.T if (tau <= 0 or tau >= self.T) else float(tau)
        self.lf = dict(lf)
        self.ref_dbc, self.vco_jitter = ref_dbc, float(vco_jitter)
        self.cs, self.temp = float(cs), float(temp)
        self.pd_noise = {k: float(v) for k, v in (pd_noise or {}).items() if v > 0}
        self.lam = float(lam)
        self.nalias = int(nalias)

    # ------------------------------------------------------------------ loop
    def G(self, f):
        f = np.asarray(f, float)
        D = self.tau / self.T
        pulse = D * np.exp(-1j * np.pi * f * self.tau) * np.sinc(f * self.tau)
        g = self.kpd * self.gm * pulse * rc_impedance(f, **self.lf) * self.kvco / (1j * f)
        if self.lam < 1.0:                                   # charge-sharing IIR (periodic in fref)
            g = g * self.lam / (1 - (1 - self.lam) * np.exp(-2j * np.pi * f * self.T))
        return g

    def loop_sd(self, f):
        """L(f) = sum over n of G(f + n fref).

        Summed to |n| <= M and to 2M (M = nalias) and extrapolated as 2 L_2M - L_M. Without C2,
        G falls only as 1/f^2 and the truncation error is about 1/M; the extrapolation removes
        that term. With C2 the tail is about 1/M^2, so it is negligible either way.
        """
        f = np.atleast_1d(np.asarray(f, float))
        M = self.nalias

        def part(n):
            tot = np.zeros(f.shape, complex)
            for chunk in np.array_split(n, max(1, len(n) // 64)):
                tot += self.G(f[:, None] + chunk[None, :] * self.fref).sum(axis=1)
            return tot

        inner = part(np.arange(-M, M + 1))
        outer = part(np.concatenate((np.arange(-2 * M, -M), np.arange(M + 1, 2 * M + 1))))
        return inner + 2 * outer

    def transfer(self, f, model="sd"):
        """(G, H, 1 - H) at f. model 'sd' = sampled-data, 'ct' = continuous-time."""
        G = self.G(f)
        Lg = self.loop_sd(f) if model == "sd" else G
        H = G / (1 + Lg)
        return G, H, 1 - H

    def metrics(self, model="sd"):
        """Crossover frequency fc (|loop gain| = 1) and phase margin (deg) on (0, fref/2)."""
        f = np.geomspace(self.fref * 1e-6, self.fref * 0.4999, 4000)
        Lg = self.loop_sd(f) if model == "sd" else self.G(f)
        a = np.abs(Lg)
        i = np.nonzero((a[:-1] >= 1) & (a[1:] < 1))[0]
        if not len(i):
            return float("nan"), float("nan")
        i = i[0]
        lo, hi = f[i], f[i + 1]
        for _ in range(60):                                  # bisection in log f
            mid = math.sqrt(lo * hi)
            am = abs((self.loop_sd(mid) if model == "sd" else self.G(np.array([mid])))[0])
            lo, hi = (mid, hi) if am >= 1 else (lo, mid)
        fc = math.sqrt(lo * hi)
        Lc = (self.loop_sd(fc) if model == "sd" else self.G(np.array([fc])))[0]
        return fc, 180.0 + math.degrees(math.atan2(Lc.imag, Lc.real))

    # ------------------------------------------------------------------ noise
    def vco_level(self):
        """c in L_vco(f) = c / f^2 (white FM): c = f0^3 * sigma^2."""
        return self.fvco ** 3 * self.vco_jitter ** 2

    def contributions(self, f, model="sd"):
        """{source: L(f)} (two-sided S_phi in rad^2/Hz of VCO phase) for every source that is on."""
        f = np.asarray(f, float)
        G, H, S = self.transfer(f, model)
        h2, out = np.abs(H) ** 2, {}
        if self.ref_dbc is not None and self.ref_dbc > -300:
            out["reference"] = h2 * self.N ** 2 * 10 ** (self.ref_dbc / 10)
        if self.vco_jitter > 0:
            c, F = self.vco_level(), self.fref
            direct = np.abs(S) ** 2 * c / f ** 2
            if model == "sd":                                # sum_{n != 0} 1/(f - nF)^2 in closed form
                fold = c * ((np.pi / F) ** 2 / np.sin(np.pi * f / F) ** 2 - 1 / f ** 2)
                out["vco"] = direct + h2 * fold
            else:
                out["vco"] = direct
        if self.cs > 0:
            out["sampler"] = h2 * KB * self.temp / (self.cs * self.kpd ** 2 * self.fref)
        for name, v2 in self.pd_noise.items():
            out[name] = out.get(name, 0.0) + h2 * v2 / (self.kpd ** 2 * self.fref)
        return out

    def sampled_contributions(self, f):
        """{source: two-sided density} of the VCO phase sampled once per reference period (at kT).

        Every alias image of a sampled input is driven by the same sample, so the images add
        coherently: the sampled output is L/(1+L) times the input. The VCO noise is continuous,
        so its images are independent and add in power: |1/(1+L)|^2 times sum_n S_vco(f - n fref).
        Valid for 0 < f < fref/2.
        """
        f = np.asarray(f, float)
        Lg = self.loop_sd(f)
        t2, s2, out = np.abs(Lg / (1 + Lg)) ** 2, np.abs(1 / (1 + Lg)) ** 2, {}
        if self.ref_dbc is not None and self.ref_dbc > -300:
            out["reference"] = t2 * self.N ** 2 * 10 ** (self.ref_dbc / 10)
        if self.vco_jitter > 0:
            F = self.fref
            out["vco"] = s2 * self.vco_level() * (np.pi / F) ** 2 / np.sin(np.pi * f / F) ** 2
        if self.cs > 0:
            out["sampler"] = t2 * KB * self.temp / (self.cs * self.kpd ** 2 * self.fref)
        for name, v2 in self.pd_noise.items():
            out[name] = out.get(name, 0.0) + t2 * v2 / (self.kpd ** 2 * self.fref)
        return out

    def total(self, f, model="sd"):
        c = self.contributions(f, model)
        return sum(c.values()) if c else np.zeros(np.shape(f))

    def jitter(self, S, f):
        """rms jitter (s) of a two-sided density S(f) over the grid f."""
        return math.sqrt(2 * np.trapezoid(S, f)) / (2 * math.pi * self.fvco)


# ---------------------------------------------------------------------- from a PLLSim diagram
def slope_lock(p, vref, fref=None):
    """Lock point of a slope_spd block with parameters p, where its sample equals vref (the gm stage's reference).

    Returns {t_res, K, lam, noise}: the ramp's running time at the sample (s), the slope there (V/s), the
    charge-sharing factor, and the white noise per sample referred to the sampled voltage (V^2):
      "ramp source"  charging element, S tau / (4 c^2) (1 - exp(-2 t / tau))  (ideal source: 2 k T gamma gsrc t / c^2)
      "ramp reset"   kT/c exp(-2 t / tau)                                     (ideal source: kT/c)
      "sampler"      kT/cs - kT/c for tapping cs off the ramp node, plus kT (1/cq + 1/ch) for the charge sharing
                     (lam kT/ch on ch, entering after the factor lam)
    The ramp is v(t) = vf + (v0 - vf) exp(-t / tau): see blocks/slope_spd.py. fref is needed only to check that
    the lock point is inside the ramp's window (before its reset at win / fref).
    """
    kT = KB * p["temp"]
    c, v0, vtop = p["c"], p["v0"], p["vtop"]
    if str(p["shape"]).strip().lower() == "ic":
        i, ro, g = p["i"], p["ro"], p["gsrc"]
        if ro > 0:
            tau, vf = ro * c, v0 + i * ro
        else:
            tau, vf = 0.0, None
    else:
        tau, vf, g = p["r"] * c, vtop, 1.0 / p["r"]
    if tau == 0:
        t = (vref - v0) * c / p["i"]
        K = p["i"] / c
        beyond = (vref - vtop) * (vtop - v0) >= 0               # at or past the compliance limit
    else:
        ratio = (vf - v0) / (vf - vref) if vf != vref else -1.0
        t = tau * math.log(ratio) if ratio > 0 else -1.0
        K = (vf - vref) / tau
        beyond = (vref - vtop) * (vtop - v0) >= 0 and str(p["shape"]).strip().lower() == "ic"
    if not t > 0 or beyond:
        raise ValueError(f"slope_spd: the ramp never reaches the lock level vref = {vref} V "
                         f"(v0 = {v0} V, vtop = {vtop} V)")
    if fref and t >= p["win"] / fref:
        raise ValueError(f"slope_spd: the lock point ({t * 1e9:.3f} ns) is after the ramp's reset (win / fref)")
    d = 1.0 if tau == 0 else math.exp(-2 * t / tau)
    src = 0.0
    if p["gamma"] > 0:
        src = 2 * kT * p["gamma"] * g * t / c ** 2 if tau == 0 else kT * p["gamma"] * g * tau * (1 - d) / c ** 2
    rst = kT / c * d if p["rst"] else 0.0
    cq = p["cs"] if p["cs"] > 0 else c
    lam = cq / (cq + p["ch"]) if p["ch"] > 0 else 1.0
    smp = 0.0
    if p["ktc"]:
        smp = (kT * (1 / p["cs"] - 1 / c) if p["cs"] > 0 else 0.0) + (kT * (1 / cq + 1 / p["ch"]) if p["ch"] > 0 else 0.0)
    return {"t_res": t, "K": K, "lam": lam, "noise": {"ramp source": src, "ramp reset": rst, "sampler": smp}}


def pd_model(ptype, p, fref, vref=0.0):
    """(amp, cs, temp, pd_noise, lam) of a phase-detector block for SamplingPLL.

    spd / sspd: the sine amplitude and kT/C of cs. slope_spd: the amplitude of the sine with the same small-signal
    gain, K / (2 pi fref), with K the ramp's slope where its sample equals vref (the gm stage's reference), its
    noise at that point (slope_lock) and the charge-sharing factor.
    """
    if ptype != "slope_spd":
        return p["amp"], p["cs"], p["temp"], {}, 1.0
    L = slope_lock(p, vref, fref)
    return L["K"] / (2 * math.pi * fref), 0.0, p["temp"], L["noise"], L["lam"]


def from_diagram(diagram, lib):
    """Build the SamplingPLL that a PLLSim diagram describes.

    New style: lf_vco + sspd (sub-sampling; lf_vco.stop wired to the reference) or
               lf_vco + spd or slope_spd (reference sampling; lf_vco.stop unconnected), with gm and reference.
    Old style: spd or slope_spd -> gm -> loop_filter -> vco -> divider (examples/spd_pll.json).
    """
    from .engine import block_params
    blocks = {b["id"]: b for b in diagram["blocks"]}
    P = {bid: block_params(lib[b["type"]], b.get("params")) for bid, b in blocks.items()}
    by_type = {}
    for bid, b in blocks.items():
        by_type.setdefault(b["type"], []).append(bid)
    one = lambda t: by_type[t][0] if t in by_type else None
    wired = {tuple(w["dst"]): tuple(w["src"]) for w in diagram["wires"]}
    fref = float(diagram.get("sim", {}).get("fref", 150e6))
    T = 1 / fref

    core = one("lf_vco")
    rs_pd = next((t for t in ("slope_spd", "spd") if t in by_type), "spd")      # reference-sampling PD
    need = ["gm"] + ((["sspd"] if (core, "stop") in wired else [rs_pd]) if core else [rs_pd, "loop_filter", "vco"])
    missing = [t for t in need if t not in by_type]
    if missing:
        raise ValueError(f"not a sampling PLL the linear model knows: no {', '.join(missing)} block")
    gm = P[one("gm")]
    ref = P[one("reference")] if one("reference") else {"pn_dbc": -400}
    if core:
        c = P[core]
        mode = "ss" if (core, "stop") in wired else "rs"
        if mode == "ss":
            pd, ptype = P[one("sspd")], "sspd"
            N = round(c["f0"] / fref)
        else:
            pd, ptype = P[one(rs_pd)], rs_pd
            src = wired.get((core, "N"))
            if src and blocks[src[0]]["type"] == "dsm":          # mean ratio, fraction as the DSM rounds it
                q = P[src[0]]
                M = 2 ** int(q["bits"])
                N = q["n_int"] + (round(q["frac"] * M) / M if int(q["order"]) > 0 else 0.0)
            else:
                N = next(p.default for p in lib["lf_vco"].inputs if p.name == "N")
        lf = {k: c[k] for k in ("r", "c1", "c2", "r3", "c3")}
        tau, kvco, jit = c["tp"], c["kvco"], c["jitter"]
    else:
        mode = "rs"
        pd, ptype, lfp, vco = P[one(rs_pd)], rs_pd, P[one("loop_filter")], P[one("vco")]
        div = one("divider")
        src = wired.get((div, "N"))
        N = P[src[0]]["n_int"] if src and blocks[src[0]]["type"] == "dsm" else 43
        lf = {k: lfp[k] for k in ("r", "c1", "c2")}
        tau, kvco, jit = lfp["duty"] * T, vco["kvco"], vco["jitter"]
    amp, cs, temp, pd_noise, lam = pd_model(ptype, pd, fref, gm.get("vref", 0.0))
    return SamplingPLL(fref, N, mode, amp, gm["gm"], tau, lf, kvco,
                       ref_dbc=ref["pn_dbc"] if ref["pn_dbc"] > -300 else None,
                       vco_jitter=jit, cs=cs, temp=temp, pd_noise=pd_noise, lam=lam)
