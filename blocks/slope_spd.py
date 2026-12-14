"""Slope sampling phase detector with an RC ramp (Wu et al., JSSC 2019; PoliMi, Mercandelli et al., JSSC 2022): the
reference edge closes a switch whose resistance charges cs toward a supply rail, the divider edge opens it, so cs
holds a voltage set by the time between the two edges.

What it does in the PLL
    Drop-in for the sinusoidal `spd` (same `ref`, `div` inputs and `v` output). The ramp is an RC charging, as in
    Wu et al., JSSC 2019, Sec. IV-B ("an RC charging for ramp generation, similar to the DTC delay stage"; K_slope
    sampled by the divider edge), the switched pMOS transistors of Mercandelli et al., JSSC 2022 (Sec. IV-A: they
    charge C1 from Vdd = 0.9 V, asymptotically to Vdd for a large error; near lock the pMOS is saturated, which they
    analyse as a current generator, K_pd = I_spd / C1) and the RC sampler of Liu et al., JSSC 2026 (eq. 1, a
    discharge). The on-time is the phase difference, dt = div - ref:

        v = vdd + (v0 - vdd) exp(-dt / tau),   tau = r cs     for dt > 0
        v = v0                                               for dt <= 0 (the divider edge came first: no charge)

    The output is that sampled voltage. The loop locks where it equals the gm stage's reference gm.vref, so at
    lock the ramp has run

        t_res = tau ln((vdd - v0) / (vdd - vref))

    and the gain is the slope there, K = (vdd - vref) / tau volts per second of time error (Wu et al.'s
    K_SPD = K_slope / (2 pi f_ref) per rad, eq. 1, with K_slope = K). The ramp bends: K falls as the sample
    approaches vdd. With a DTC in front the sample only moves by the DTC's residual (Wu et al.: "negligible"), so
    the loop sees K; without one the bend is a nonlinearity on the phase error. A falling ramp (vdd < v0, a
    discharge toward ground as in Liu et al.) is allowed: its gain is negative, so give the gm stage a negative gm.

    Each reference edge is paired with the divider edge of the same cycle. Far from lock a late divider edge
    reads close to vdd and an early one reads v0, both with the right sign, so this model acquires from any
    frequency offset; a real detector of this kind relies on a separate frequency-acquisition loop.

Noise (always on; white from cycle to cycle, because the capacitor is reset before every ramp)
    The ramp node is the resistor's thermal noise (one-sided 4kT/r) into cs, discharged through r: an
    Ornstein-Uhlenbeck process that starts from the reset's kT/cs. At the sample, dt after the start,

        reset     kT/cs exp(-2 dt / tau)           the reset switch's kT/cs, decaying through r
        resistor  kT/cs (1 - exp(-2 dt / tau))     the resistor's noise, building up

    which add to exactly kT/cs at any dt (equipartition; Liu et al., eq. 24): the ramp costs no noise beyond the
    reset's kT/cs, however long it runs. Opening the resistor's switch at the divider edge freezes the node, adding
    nothing.
    current source (gamma > 0, off by default) a current-source ramp adds the source's channel noise, one-sided
              4kT gamma g_m with g_m = 2 I / veff, integrated on cs over the on-time:

                  var_cs = 4 kT gamma I dt / (veff cs^2),   I = |vdd - v0| / r,   0 for dt <= 0

              = kT/cs * 4 gamma K dt / veff with K = I / cs (Jin et al., JSSC 2024, eq. 1), so the ramp's total is
              kT/cs (1 + 4 gamma K t_res / V_eff) at lock. Use it to model a current-source ramp as an RC toward a
              far rail: vdd = I r_o (the source's current times its output resistance), r = r_o, so the ramp is
              nearly linear and the RC's kT/cs is the reset plus the output resistance's noise. The current is
              taken at the start of the ramp and the channel noise is not filtered by r, which is right to first
              order in dt / tau (a few % for the far rails this is meant for).
    sharing   kT/C of the cs -> ch sharing switch (with ch > 0), below.
    The time-domain jitter per sample is var / K^2. The noise components of a run show the sources apart (`rst`,
    `res`, `isrc`, `ktc`: internal switches, not parameters); temp = 0 makes the block noiseless.
    Not modelled: flicker noise, charge injection and clock feedthrough (a constant offset), the switch's
    turn-on delay, hold droop and leakage, comparator noise.

Sampling and hold (two capacitors)
    cs      the sampling capacitor (Wu et al.'s CS1): charged through r, holds the sample.
    ch      the hold capacitor (CS2). 0: none, the gm stage reads cs. > 0: once per cycle cs shares its charge
            with ch, which drives the gm stage:
                v[k] = lam * sample[k] + (1 - lam) * v[k-1],    lam = cs / (cs + ch)
            a first-order IIR in the loop (Wu et al., eq. 5, without its half-cycle delay; Wu et al.: 200 fF and
            200 fF). The sharing switch opens between two otherwise floating capacitors, so its noise drives only
            their difference, kT over the two in series: lam kT/ch on ch, kT (1/cs + 1/ch) referred to the
            sample, set by the smaller capacitor.

Comparator
    e is the sign of this cycle's sample against vth (before the charge sharing): +1 when the divider edge is late,
    -1 when early. It is the phase-error sign the LMS calibration needs (Wu et al.'s comparator); a BBPD on the
    DTC and divider edges does not work here, because at lock the divider edge is t_res late.

Parameters
    r       charging resistor (ohm), the switch's on-resistance included.
    cs      sampling capacitor (F).
    ch      hold capacitor (F); 0 = none.
    v0      reset (start) level of the ramp (V).
    vdd     the rail the resistor charges toward (V); below v0 for a discharge.
    vth     comparator threshold for e (V): set it to gm.vref.
    temp    temperature (K).
    gamma   channel-noise factor of a current-source ramp; 0 (default) = an RC ramp, no extra noise.
    veff    the current source's overdrive V_eff (V), g_m = 2 I / V_eff (used only with gamma > 0).

Inputs
    ref     reference edge time, after the DTC if there is one (s): starts the ramp.
    div     divider edge time (s): stops it.

Outputs
    v       sampled voltage, held until the next sample (V).
    e       comparator sign, +1 late / -1 early.

State kept between cycles
    vh      the hold capacitor's voltage (with ch > 0).
    zs, zr, zh   one standard-normal draw per cycle for the resistor, reset and sharing noise, or None when that
            source is off. All three are always drawn, in this order, so switching one off leaves every other
            block's random numbers unchanged.
    zc      the current-source noise per cycle (standard normal), or None when gamma = 0 or the `isrc` switch
            is off. It comes from the block's own generator (seeded by the run's seed and the block id, as the dtc
            dither), drawn only when gamma > 0: gamma = 0 is bit-identical to the block without it, and turning
            gamma on changes no other block's random numbers, so two runs that differ only in gamma differ only by
            this term.
    ccs     4 kT gamma I / (veff cs^2): var_cs per second of on-time (V^2/s).
"""
import math
import zlib

import numpy as np

inputs = {"ref": "time", "div": "time"}
outputs = {"v": "voltage", "e": "digital"}
params = {"r": 1e3, "cs": 1e-12, "ch": 0.0, "v0": 0.2, "vdd": 1.0, "vth": 0.5, "temp": 300.0,
          "gamma": 0.0, "veff": 0.2}
noise = {"res": 0, "rst": 0, "ktc": 0, "isrc": 0}  # internal switches: always on, cleared one by one for the components

KB = 1.380649e-23


def reset(b):
    if not (b.r > 0 and b.cs > 0):
        raise ValueError("slope_spd: need r > 0 and cs > 0")
    if b.vdd == b.v0:
        raise ValueError("slope_spd: vdd must differ from v0 (above it for a rising ramp, below for a falling one)")
    if b.ch < 0 or b.temp < 0:
        raise ValueError("slope_spd: need ch, temp >= 0")
    if b.gamma < 0 or (b.gamma > 0 and not b.veff > 0):
        raise ValueError("slope_spd: need gamma >= 0, and veff > 0 with gamma > 0")
    b.tau = b.r * b.cs                                      # time constant (s)
    b.s = 1.0 if b.vdd > b.v0 else -1.0                     # rising or falling ramp

    kT = KB * b.temp
    on = lambda k: getattr(b, k, None) != 0                 # internal noise switches (engine: None = on)
    b.var_c = kT / b.cs                                     # kT/cs: the reset's, and the ramp's at equilibrium
    b.lam = b.cs / (b.cs + b.ch) if b.ch > 0 else 1.0
    sig_h = math.sqrt(b.lam * kT / b.ch) if (b.ch > 0 and on("ktc")) else 0.0     # kT over cs, ch in series: on ch
    b.vh = b.vth

    # all three are drawn, so the random stream of every other block is the same with a source on or off
    rng, n = b.sim.rng, b.sim.n
    zs, zr, zh = (rng.standard_normal(n) for _ in range(3))
    b.zs = zs.tolist() if (b.var_c > 0 and on("res")) else None
    b.zr = zr.tolist() if (b.var_c > 0 and on("rst")) else None
    b.zh = (zh * sig_h).tolist() if sig_h > 0 else None

    # current-source ramp: own generator, drawn only when gamma > 0 (gamma = 0 leaves everything as it was)
    b.zc, b.ccs = None, 0.0
    if b.gamma > 0:
        g = np.random.default_rng([int(getattr(b.sim, "seed", 1)), zlib.crc32(f"{getattr(b, 'id', '')}.cs".encode())])
        zc = g.standard_normal(n)
        b.ccs = 4 * kT * b.gamma * (abs(b.vdd - b.v0) / b.r) / (b.veff * b.cs * b.cs)
        if b.ccs > 0 and on("isrc"):
            b.zc = zc.tolist()


def step(b, ref, div):
    k = b.sim.k
    dt = div - ref                                         # on-time: the phase difference
    if dt > 0:
        d = math.exp(-dt / b.tau)                          # what is left of the start: (vdd - v) / (vdd - v0)
        v = b.vdd + (b.v0 - b.vdd) * d
        if b.zr is not None:                               # reset kT/cs, decayed through r
            v += math.sqrt(b.var_c) * d * b.zr[k]
        if b.zs is not None:                               # the resistor's noise over the on-time
            v += math.sqrt(-b.var_c * math.expm1(-2 * dt / b.tau)) * b.zs[k]
        if b.zc is not None:                               # a current source's channel noise over the on-time
            v += math.sqrt(b.ccs * dt) * b.zc[k]
    else:
        v = b.v0
        if b.zr is not None:
            v += math.sqrt(b.var_c) * b.zr[k]
    e = 1 if (v - b.vth) * b.s >= 0 else -1
    if b.lam < 1.0:
        b.vh = b.lam * v + (1.0 - b.lam) * b.vh + (b.zh[k] if b.zh is not None else 0.0)
        return b.vh, e
    return v, e
