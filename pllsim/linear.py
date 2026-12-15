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
    sampled inputs (reference, sampler, DTC):   S_out = |H|^2 * S_in      (S_in folded, two-sided)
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
                     (the slope PD's ramp resistor, ramp reset and sampling stages; see pd_model)
           dtc_jitter: rms white time noise (s) of the DTCs on the sampled edges (blocks/dtc.py jitter; several
                     DTCs add in power). A sampled input like the reference: |H|^2 (2 pi f_vco sigma)^2 / fref.
           dtc_qvar: variance (s^2) per sample of the dithered DTC quantization error (blocks/dtc.py dither):
                     m Delta^2 / 12 with Delta = fsr / 2^bits, m = 2 (rectangular, an average over the code's
                     residue) or 3 (triangular, exact for any code). Undithered truncation is tonal, so it is
                     not a noise source here.
    lam    charge sharing into a hold capacitor after the sampler: the held voltage follows
           v[k] = lam * sample[k] + (1 - lam) * v[k-1], so the loop gain carries lam / (1 - (1 - lam) z^-1).
           It is periodic in fref, so it factors out of the alias sum. 1 = none.

    A slope PD (slope_spd) enters as amp = K / (2 pi fref): the small-signal gain of a ramp of slope K V/s at the
    lock point equals that of a sine of amplitude amp, so kpd = K / (2 pi f_vco) V per rad of VCO phase.
    """

    def __init__(self, fref, N, mode, amp, gm, tau, lf, kvco,
                 ref_dbc=None, vco_jitter=0.0, cs=0.0, temp=300.0, nalias=500, pd_noise=None, lam=1.0,
                 dtc_jitter=0.0, dtc_qvar=0.0):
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
        self.dtc_jitter, self.dtc_qvar = float(dtc_jitter), float(dtc_qvar)
        self.nalias = int(nalias)
        self.eps = self.fref * 1e-9          # alias terms closer than this to 0 Hz are evaluated at +-eps

    # ------------------------------------------------------------------ loop
    def _off_zero(self, f):
        """f with |f| < eps moved to +-eps (sign kept, 0 -> +eps). An alias term f + n fref is exactly 0 Hz
        when f is a multiple of fref, where Z and the VCO's 1/f are infinite; L there is huge but finite,
        so H and every source take their limit (np.sign is not used: np.sign(0) = 0)."""
        return np.where(np.abs(f) < self.eps, np.where(f >= 0, self.eps, -self.eps), f)

    def G(self, f):
        f = self._off_zero(np.asarray(f, float))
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

    def _near(self, f):
        """f - (nearest multiple of fref), kept off 0: sin(pi f / fref)^2 = sin(pi delta / fref)^2, accurate
        next to the multiples and finite on them."""
        f = np.asarray(f, float)
        return self._off_zero(f - np.round(f / self.fref) * self.fref)

    def dtc_levels(self):
        """{source: two-sided density at the PD (rad^2/Hz of VCO phase)} of the DTC noise: a white time error of
        variance s2 on every sampled edge is (2 pi f_vco)^2 s2 / fref (the reference's N^2 (2 pi fref s)^2 / fref)."""
        w2, out = (2 * math.pi * self.fvco) ** 2, {}
        if self.dtc_jitter > 0:
            out["dtc"] = w2 * self.dtc_jitter ** 2 / self.fref
        if self.dtc_qvar > 0:
            out["dtc quantization"] = w2 * self.dtc_qvar / self.fref
        return out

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
                fold = c * ((np.pi / F) ** 2 / np.sin(np.pi * self._near(f) / F) ** 2 - 1 / f ** 2)
                out["vco"] = direct + h2 * fold
            else:
                out["vco"] = direct
        if self.cs > 0:
            out["sampler"] = h2 * KB * self.temp / (self.cs * self.kpd ** 2 * self.fref)
        for name, v2 in self.pd_noise.items():
            out[name] = out.get(name, 0.0) + h2 * v2 / (self.kpd ** 2 * self.fref)
        out.update({k: h2 * v for k, v in self.dtc_levels().items()})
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
            out["vco"] = s2 * self.vco_level() * (np.pi / F) ** 2 / np.sin(np.pi * self._near(f) / F) ** 2
        if self.cs > 0:
            out["sampler"] = t2 * KB * self.temp / (self.cs * self.kpd ** 2 * self.fref)
        for name, v2 in self.pd_noise.items():
            out[name] = out.get(name, 0.0) + t2 * v2 / (self.kpd ** 2 * self.fref)
        out.update({k: t2 * v for k, v in self.dtc_levels().items()})
        return out

    def total(self, f, model="sd"):
        c = self.contributions(f, model)
        return sum(c.values()) if c else np.zeros(np.shape(f))

    def jitter(self, S, f):
        """rms jitter (s) of a two-sided density S(f) over the grid f."""
        return math.sqrt(2 * np.trapezoid(S, f)) / (2 * math.pi * self.fvco)


# ---------------------------------------------------------------------- from a PLLSim diagram
def slope_lock(p, vref):
    """Lock point of a slope_spd block with parameters p, where its sample equals vref (the gm stage's reference).

    The sample is vdd + (v0 - vdd) exp(-dt / tau), tau = r cs, for an on-time dt = div - ref (blocks/slope_spd.py).
    Returns {t_res, K, lam, noise}: the on-time at lock, tau ln((vdd - v0) / (vdd - vref)) (s); the slope there,
    (vdd - vref) / tau (V/s); the charge-sharing factor; and the white noise per sample referred to the sampled
    voltage (V^2):
      "ramp resistor"  the resistor's noise built up over t_res, kT/cs (1 - d), d = exp(-2 t_res / tau)
      "ramp reset"     the reset's kT/cs, decayed through r: kT/cs d (the two add to kT/cs)
      "sampler"        kT (1/cs + 1/ch), the charge sharing of cs into the hold capacitor ch (lam kT/ch on ch,
                       entering after the factor lam); 0 without a hold capacitor
      "ramp current source"  with gamma > 0, a current source's channel noise over t_res,
                       4 kT gamma I t_res / (veff cs^2), I = |vdd - v0| / r (only present when gamma > 0)
    """
    kT = KB * p["temp"]
    cs, v0, vdd = p["cs"], p["v0"], p["vdd"]
    tau = p["r"] * cs
    if not min(v0, vdd) < vref < max(v0, vdd):
        raise ValueError(f"slope_spd: the ramp never reaches the lock level vref = {vref} V "
                         f"(v0 = {v0} V, vdd = {vdd} V)")
    t = tau * math.log((vdd - v0) / (vdd - vref))
    K = (vdd - vref) / tau
    d = ((vdd - vref) / (vdd - v0)) ** 2                # exp(-2 t / tau): the share of the reset left at the sample
    on = lambda k: p.get(k) != 0                       # internal noise switches: on unless a contribution run cleared them
    res = kT / cs * (1 - d) if on("res") else 0.0
    rst = kT / cs * d if on("rst") else 0.0
    lam = cs / (cs + p["ch"]) if p["ch"] > 0 else 1.0
    smp = kT * (1 / cs + 1 / p["ch"]) if (on("ktc") and p["ch"] > 0) else 0.0
    noise = {"ramp resistor": res, "ramp reset": rst, "sampler": smp}
    gamma = float(p.get("gamma", 0.0))
    if gamma > 0:                                      # current-source ramp (blocks/slope_spd.py, gamma)
        I = abs(vdd - v0) / p["r"]
        noise["ramp current source"] = 4 * kT * gamma * I * t / (p["veff"] * cs * cs) if on("isrc") else 0.0
    return {"t_res": t, "K": K, "lam": lam, "noise": noise}


def fold_lock(p, on):
    """Gain and noise of a fold_spd block with parameters p over the on-times `on` (s, an array: one per cycle of
    the |u| distribution, t0 + |u| T_vco; see fold_on_times).

    Each side i ramps as (vdd - v0) (1 - exp(-on / tau_i)), tau_1 = r cs, tau_2 = r cs / (1 + kmis) (blocks/fold_spd.py).
    The loop sees the slope summed over the sides and averaged over the on-times (the loop is slow against the
    cycle-to-cycle change of |u|, so it integrates the time-varying gain): K = E[sum_i K_i(on)], K_i(on) =
    (vdd - v0) exp(-on / tau_i) / tau_i. K0 is the same sum at on = t0 (|u| = 0). An on-time <= 0 (wrong order)
    has slope 0 and only the reset noise. Noise per sample (V^2), averaged the same way, summed over the sides:
      "ramp reset"           kT/cs E[exp(-2 on / tau_i)]
      "ramp resistor"        kT/cs (1 - E[exp(-2 on / tau_i)])
      "ramp current source"  4 kT gamma I_i E[on] / (veff cs^2), I_i = (vdd - v0) / r_i   (gamma > 0)
      "t0 jitter"            E[K(on)^2] jt0^2: the delay jitter on the on-time, a time-domain source
    Returns {K, K0, t_on (mean on-time), noise}.
    """
    on = np.atleast_1d(np.asarray(on, float))
    kT = KB * p["temp"]
    cs, A = p["cs"], p["vdd"] - p["v0"]
    sides = int(p.get("sides", 1))
    kmis = float(p.get("kmis", 0.0))
    taus = [p["r"] * cs] + ([p["r"] * cs / (1 + kmis)] if sides == 2 else [])
    sw = lambda k: p.get(k) != 0                       # internal noise switches (None = on)
    pos = on > 0
    onp = np.where(pos, on, 0.0)
    Kk = np.zeros_like(on)
    rst = res = isrc = 0.0
    gamma = float(p.get("gamma", 0.0))
    for tau in taus:
        Kk += np.where(pos, A * np.exp(-onp / tau) / tau, 0.0)
        d = float(np.mean(np.where(pos, np.exp(-2 * onp / tau), 1.0)))
        rst += kT / cs * d
        res += kT / cs * (1 - d)
        if gamma > 0:
            isrc += 4 * kT * gamma * (A * cs / tau) * float(np.mean(onp)) / (p["veff"] * cs * cs)
    noise = {"ramp resistor": res if sw("res") else 0.0, "ramp reset": rst if sw("rst") else 0.0}
    if gamma > 0:
        noise["ramp current source"] = isrc if sw("isrc") else 0.0
    jt0 = float(p.get("jt0", 0.0))
    if jt0 > 0:
        noise["t0 jitter"] = float(np.mean(Kk ** 2)) * jt0 ** 2
    t0 = float(p.get("t0", 0.0))
    K0 = sum(A * math.exp(-t0 / tau) / tau for tau in taus)
    return {"K": float(np.mean(Kk)), "K0": K0, "t_on": float(np.mean(onp)), "noise": noise}


_DSM_CACHE = {}


def dsm_sequence(dsm_type, q, n=1 << 16):
    """(q, h) of a dsm block with parameters q over n cycles, as the registered divider hands them to the PD:
    qacc of cycle k and h = 1 when the edge made with the previous cycle's N stops on a falling edge (half mode).
    Deterministic; cached per parameter set."""
    from types import SimpleNamespace
    key = tuple(sorted((k, float(v)) for k, v in q.items() if k in dsm_type.params)) + (n,)
    if key not in _DSM_CACHE:
        b = SimpleNamespace(**{k: q[k] for k in dsm_type.params})
        dsm_type.reset(b)
        qs, hs, hprev = np.empty(n), np.empty(n), 0.0
        for k in range(n):
            N, qa, _ = dsm_type.step(b)
            qs[k], hs[k] = qa, hprev
            hprev = 1.0 if (N - math.floor(N)) > 0.25 else 0.0
        _DSM_CACHE[key] = (qs, hs)
    return _DSM_CACHE[key]


def dsm_mean_ratio(q):
    """Mean division ratio N_bar of a dsm block with parameters q, with the fraction as the DSM rounds it to its
    bits-bit word (blocks/dsm.py): n_int + round(frac 2^bits) / 2^bits; in half mode the word is taken from 2 frac,
    so N_bar = (2 n_int + floor(2 frac) + round(frac(2 frac) 2^bits) / 2^bits) / 2; order 0: n_int."""
    M = 2 ** int(q["bits"])
    if int(q["order"]) == 0:
        return float(q["n_int"])
    if q.get("half"):
        two = 2 * q["frac"]
        return (2 * int(q["n_int"]) + math.floor(two) + round((two - math.floor(two)) * M) / M) / 2
    return q["n_int"] + round(q["frac"] * M) / M


def fold_on_times(blocks, P, wired, lib, pd_id, T_vco, vref):
    """On-times (s) of a fold_spd block over the |u| distribution: t0 + |u| T_vco, u = q - qc + gdc_0 (h - 1/2)
    from the dsm that drives the fold_lms wired to its s input. With s unconnected the block is an ordinary slope
    sampler: the single on-time where its sample equals vref (the gm stage's reference)."""
    p = P[pd_id]
    src = wired.get((pd_id, "s"))
    if not src:
        A, taus = p["vdd"] - p["v0"], [p["r"] * p["cs"]]
        if int(p.get("sides", 1)) == 2:
            taus.append(p["r"] * p["cs"] / (1 + float(p.get("kmis", 0.0))))
        f = lambda t: p["v0"] + sum(A * (1 - math.exp(-t / tau)) for tau in taus) - vref
        if not f(0.0) < 0 < f(1e3 * max(taus)):
            raise ValueError(f"fold_spd: the ramp never reaches the lock level vref = {vref} V")
        lo, hi = 0.0, 1e3 * max(taus)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return np.array([0.5 * (lo + hi)])
    t0 = float(p.get("t0", 0.0))
    if blocks[src[0]]["type"] != "fold_lms":
        return np.array([t0])
    lp = P[src[0]]
    qsrc = wired.get((src[0], "qacc"))
    if not qsrc or blocks[qsrc[0]]["type"] != "dsm":
        return np.array([t0])
    qs, hs = dsm_sequence(lib["dsm"], P[qsrc[0]])
    if not wired.get((src[0], "h")):
        hs = np.zeros_like(hs)
    u = qs - float(lp.get("qc", 0.0)) + float(lp.get("gdc_0", 0.0)) * (hs - 0.5)
    return t0 + np.abs(u) * T_vco


def pd_model(ptype, p, fref, vref=0.0, on=None):
    """(amp, cs, temp, pd_noise, lam) of a phase-detector block for SamplingPLL.

    spd / sspd: the sine amplitude and kT/C of cs. slope_spd: the amplitude of the sine with the same small-signal
    gain, K / (2 pi fref), with K the ramp's slope where its sample equals vref (the gm stage's reference), its
    noise at that point (slope_lock) and the charge-sharing factor. fold_spd: the same with the slope and noise
    of fold_lock over the on-times `on`.
    """
    if ptype == "fold_spd":
        L = fold_lock(p, on)
        return L["K"] / (2 * math.pi * fref), 0.0, p["temp"], L["noise"], 1.0
    if ptype != "slope_spd":
        return p["amp"], p["cs"], p["temp"], {}, 1.0
    L = slope_lock(p, vref)
    return L["K"] / (2 * math.pi * fref), 0.0, p["temp"], L["noise"], L["lam"]


DITHER_M = {1: 2.0, 2: 3.0}   # dithered DTC quantization variance in units of Delta^2/12 (rectangular, triangular)


def dtc_noise(blocks, P, wired, pins):
    """(rms jitter in s, dithered quantization variance in s^2) of the dtc blocks on the sampled edges.

    Walks upstream from each sampling-time input pin (bid, port) through chains of dtc blocks (their t input):
    a DTC on the reference path, on the divider path, or several in series. Each one's white jitter and, when
    dithered, its quantization error are independent white time errors on the sampled edge, so they add in power.
    """
    seen, j2, qv = set(), 0.0, 0.0
    stack = [wired.get(pin) for pin in pins]
    while stack:
        src = stack.pop()
        if not src or src[0] in seen or blocks[src[0]]["type"] != "dtc":
            continue
        seen.add(src[0])
        p = P[src[0]]
        j2 += float(p.get("jitter", 0.0)) ** 2
        m = DITHER_M.get(int(p.get("dither", 0)), 0.0)
        qv += m * (float(p["fsr"]) / 2 ** int(p["bits"])) ** 2 / 12
        stack.append(wired.get((src[0], "t")))
    return math.sqrt(j2), qv


def from_diagram(diagram, lib):
    """Build the SamplingPLL that a PLLSim diagram describes.

    New style: lf_vco + sspd (sub-sampling; lf_vco.stop wired to the reference) or
               lf_vco + spd or slope_spd (reference sampling; lf_vco.stop unconnected), with gm and reference.
    Old style: spd or slope_spd -> gm -> loop_filter -> vco -> divider (examples/spd_pll.json).
    A vdac between the sampler and gm (voltage-domain QE cancellation) adds its vn as a white source on the sample.
    The sign-folded sampler (fold_spd + vdac + pswap + fold_lms) is a reference-sampling PD whose slope is summed
    over its sides and averaged over the |u| distribution of the DSM (fold_lock, fold_on_times); the polarity swap
    makes the loop see that slope with one sign in both modes, so it is a plain gain here.
    Reference sampling runs at f_vco = N_bar fref, with N_bar the mean ratio of the dsm on lf_vco.N or divider.N
    (dsm_mean_ratio; for lf_vco the plain form, also in half mode); without a dsm, the N input's default.
    Sub-sampling: N = round(f0 / fref).
    """
    from .engine import block_params
    blocks = {b["id"]: b for b in diagram["blocks"]}
    P = {bid: block_params(lib[b["type"]], b.get("params"), switches=True) for bid, b in blocks.items()}
    by_type = {}
    for bid, b in blocks.items():
        by_type.setdefault(b["type"], []).append(bid)
    one = lambda t: by_type[t][0] if t in by_type else None
    wired = {tuple(w["dst"]): tuple(w["src"]) for w in diagram["wires"]}
    fref = float(diagram.get("sim", {}).get("fref", 150e6))
    T = 1 / fref

    core = one("lf_vco")
    pd_id = None
    rs_pd = next((t for t in ("fold_spd", "slope_spd", "spd") if t in by_type), "spd")   # reference-sampling PD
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
            pins = [(core, "stop")]                       # the reference edge sets the sampling instant
        else:
            pd_id = one(rs_pd)
            pd, ptype = P[pd_id], rs_pd
            pins = [(pd_id, "ref"), (pd_id, "div")]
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
        pd_id = one(rs_pd)
        pd, ptype, lfp, vco = P[pd_id], rs_pd, P[one("loop_filter")], P[one("vco")]
        pins = [(pd_id, "ref"), (pd_id, "div")]
        div = one("divider")
        src = wired.get((div, "N"))
        if src and blocks[src[0]]["type"] == "dsm":             # mean ratio, fraction as the DSM rounds it
            N = dsm_mean_ratio(P[src[0]])
        else:
            N = next(p.default for p in lib["divider"].inputs if p.name == "N")
        lf = {k: lfp[k] for k in ("r", "c1", "c2")}
        tau, kvco, jit = lfp["duty"] * T, vco["kvco"], vco["jitter"]
    on = None
    if ptype == "fold_spd":
        nbar = N
        dsrc = next((wired.get((c, "N")) for c in ([core] if core else by_type.get("divider", []))
                     if wired.get((c, "N"))), None)
        if dsrc and blocks[dsrc[0]]["type"] == "dsm":      # mean ratio as the DSM rounds it (half mode: 2 N_bar)
            nbar = dsm_mean_ratio(P[dsrc[0]])
        on = fold_on_times(blocks, P, wired, lib, pd_id, 1 / (nbar * fref), gm.get("vref", 0.0))
    amp, cs, temp, pd_noise, lam = pd_model(ptype, pd, fref, gm.get("vref", 0.0), on)
    vn2 = sum(float(P[v].get("vn", 0.0)) ** 2 for v in by_type.get("vdac", []))
    if vn2 > 0:            # vdac: white voltage noise on the sample (referred to the PD input; exact with ch = 0,
        pd_noise = dict(pd_noise, vdac=vn2)       # in band otherwise, since the hold IIR has unity gain at DC)
    dtc_jit, dtc_qv = dtc_noise(blocks, P, wired, pins)
    return SamplingPLL(fref, N, mode, amp, gm["gm"], tau, lf, kvco,
                       ref_dbc=ref["pn_dbc"] if ref["pn_dbc"] > -300 else None,
                       vco_jitter=jit, cs=cs, temp=temp, pd_noise=pd_noise, lam=lam,
                       dtc_jitter=dtc_jit, dtc_qvar=dtc_qv)
