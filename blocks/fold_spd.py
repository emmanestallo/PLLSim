"""Sign-folded slope sampling phase detector: the edge that comes first starts the ramp, the edge that comes second,
delayed by a fixed t0, samples it. Single-ended (sides = 1) or a complementary pair of ramps (sides = 2).

What it does in the PLL
    In a fractional-N sampling PLL the divider edge is early or late by the delta-sigma quantization error (QE)
    u T_vco. An ordinary slope sampler must cover the whole QE span with its ramp, so its slope is the usable
    voltage window over the span. The delta-sigma knows the sign of the QE in advance, S = sgn(u) (from
    `fold_lms.s`). With S = +1 the reference edge starts the ramp and the divider edge, delayed by t0, stops it;
    with S = -1 the roles swap. The on-time is

        on = S (div - ref) + t0 + S skew / 2 + jitter draw (rms jt0)
           = |u| T_vco + S eps + t0          (eps: the loop's time error of the divider edge against the reference)

    so the ramp only covers |u| T_vco, half the span: twice the slope in the same window. A unipolar DAC
    (`vdac`) subtracts a voltage proportional to |u| and a polarity swap (`pswap`) multiplies the residue by S
    before the gm stage, so the loop sees K_d eps with the same sign in both modes. With s unconnected (or 0)
    S = +1: an ordinary slope sampler whose stop edge is delayed by t0.

    Ramp per side, as `slope_spd` (an RC toward a far rail vdd; a current-source ramp with vdd = I r_o, r = r_o):

        dv(on) = (vdd - v0) (1 - exp(-on / tau)),   tau = r cs       for on > 0
        dv     = 0                                                  for on <= 0 (wrong edge order: the ramp
                                                                    never started; counted in nwrong)
        sides = 1:  v = v0 + dv + noise
        sides = 2:  v = v0 + dv_P + dv_N + noise of both sides, dv_N with tau / (1 + kmis): two complementary
                    ramps (one rising, one falling) with the same on-time, read differentially; v is the
                    single-ended equivalent of the pair. kmis is the relative slope mismatch of the second side.

    Slope where the stop edge comes t0 after the start (|u| = 0): K = (vdd - v0) exp(-t0 / tau) / tau per side;
    the loop sees about sides * K (pllsim.linear averages the slope over the |u| distribution of the DSM).

Noise (per side, independent; white from cycle to cycle, the capacitor is reset before every ramp)
    rst     the reset's kT/cs, decaying through r:            kT/cs exp(-2 on / tau)
    res     the resistor's noise, building up:                kT/cs (1 - exp(-2 on / tau))    (the two add to kT/cs)
    isrc    current-source channel noise (gamma > 0):         4 kT gamma I on / (veff cs^2),  I = |vdd - v0| / r
    jt0     rms jitter of the t0 delay (s), on the on-time: a time-domain source, K_d jt0 in voltage.
    rst, res, isrc are internal switches (as in `slope_spd`); jt0 is a parameter. temp = 0 makes the ramps
    noiseless. The noise of the second side uses its own draws, so the pair has sqrt(2) the noise of one side
    for twice the slope.

Mode-dependent ramp rate (kmode)
    The two modes may charge the capacitor through different paths (a different switch resistance), so the ramp
    rate differs between them. With kmode the cycle's time constant of every side depends on the mode S:

        1 / tau_{i,S} = (1 + S kmode / 2) / tau_i        (S = +1 has the faster ramp for kmode > 0;
                                                          on top of kmis for sides = 2)

    and everything in that cycle uses tau_{i,S}: the ramp, the decay of the reset noise and the build-up of the
    resistor noise; the current-source noise (gamma > 0) scales with the mode's current, I (1 + S kmode / 2).
    To first order the sample in mode S moves by S (kmode / 2) (on / tau) (vdd - v0) exp(-on / tau) per side.
    After the polarity swap that term has no S in front: it is an error of |u| alone, which no code of |u|
    can cancel (the code reaches the gm input as S G_D d). The PLL removes its mean with a static phase error,
    and the rest, (kmode / 2) A_L kappa exp(-kappa a) (a - a~) per side (A_L = (vdd - v0) exp(-t0 / tau),
    kappa = T_vco / tau, a = |u|, a~ = E[a exp(-kappa a)] / E[exp(-kappa a)]), appears near an integer channel
    as a spur at the first accumulator's sawtooth frequency. The per-mode terms of `fold_lms` (muh1, muh2)
    cancel it. pllsim.linear ignores kmode: the slope averaged over both modes changes only in the second order
    of kmode. kmode = 0 (default) is bit-identical to the block without it.

Parameters
    r, cs   resistor (ohm) and sampling capacitor (F) of each side.
    v0      reset (start) level (V).
    vdd     the rail the ramp charges toward (V), above v0.
    temp    temperature (K).
    gamma   channel-noise factor of a current-source ramp; 0 = an RC ramp, no extra noise.
    veff    the current source's overdrive (V), used with gamma > 0.
    t0      fixed delay of the stop edge (s): the margin against wrong-order events near u = 0.
    jt0     rms jitter of that delay (s).
    skew    timing skew between the two modes (s): adds S skew / 2 to the on-time.
    sides   1 (single-ended) or 2 (complementary pair).
    kmis    relative slope mismatch of the second side (sides = 2).
    kmode   relative difference of the ramp rate between the two modes (below); 0 = none. |kmode| < 2.

Inputs
    ref     reference edge time (s).
    div     divider edge time (s).
    s       mode bit S, +1 or -1 (fold_lms.s); unconnected or 0 means +1.

Output
    v       sampled voltage (V), single-ended equivalent of the pair.

State kept between cycles
    zs, zr  per side, one standard-normal draw per cycle for the resistor and reset noise (shared generator,
            always drawn, so a source switched off leaves every other block's numbers unchanged), or None when off.
    zc      per side, the current-source draws (own generator, only with gamma > 0), or None.
    zj      the t0-jitter draws times jt0 (own generator, only with jt0 > 0), or None.
    tmode, cmode  per mode S (+1, -1), the sides' time constants tau_i / (1 + S kmode / 2) and current-source
            noise coefficients times (1 + S kmode / 2).
    nwrong  number of cycles with on <= 0 (wrong edge order).

Not modelled: the switch turn-on time and any non-ideality of the ramp start near on = 0 (the model is exact down
to on = 0+), charge injection, comparator noise, flicker noise.
"""
import math
import zlib

import numpy as np

inputs = {"ref": "time", "div": "time", "s": "digital"}
outputs = {"v": "voltage"}
params = {"r": 1e3, "cs": 1e-12, "v0": 0.1, "vdd": 5.0, "temp": 300.0, "gamma": 0.0, "veff": 0.2,
          "t0": 30e-12, "jt0": 0.0, "skew": 0.0, "sides": 1, "kmis": 0.0, "kmode": 0.0}
defaults = {"s": 1}
noise = {"res": 0, "rst": 0, "isrc": 0, "jt0": 0.0}   # res, rst, isrc: internal switches; jt0: a parameter

KB = 1.380649e-23


def _gen(b, tag):
    """The block's own generator for one optional source (seeded by the run's seed and the block id)."""
    return np.random.default_rng([int(getattr(b.sim, "seed", 1)), zlib.crc32(f"{getattr(b, 'id', '')}.{tag}".encode())])


def reset(b):
    if not (b.r > 0 and b.cs > 0):
        raise ValueError("fold_spd: need r > 0 and cs > 0")
    if not b.vdd > b.v0:
        raise ValueError("fold_spd: need vdd > v0 (a rising ramp)")
    if int(b.sides) not in (1, 2):
        raise ValueError(f"fold_spd: sides = {b.sides}: use 1 or 2")
    if b.temp < 0 or b.jt0 < 0 or b.t0 < 0:
        raise ValueError("fold_spd: need temp, t0, jt0 >= 0")
    if b.gamma < 0 or (b.gamma > 0 and not b.veff > 0):
        raise ValueError("fold_spd: need gamma >= 0, and veff > 0 with gamma > 0")
    if int(b.sides) == 2 and not b.kmis > -1:
        raise ValueError("fold_spd: need kmis > -1")
    if not abs(b.kmode) < 2:
        raise ValueError("fold_spd: need |kmode| < 2")
    m = int(b.sides)
    b.taus = [b.r * b.cs] + ([b.r * b.cs / (1.0 + b.kmis)] if m == 2 else [])
    kT = KB * b.temp
    on = lambda k: getattr(b, k, None) != 0              # internal noise switches (engine: None = on)
    b.var_c = kT / b.cs
    rng, n = b.sim.rng, b.sim.n
    b.zs, b.zr, b.zc, b.ccs = [], [], [], []
    for i, tau in enumerate(b.taus):
        zs, zr = rng.standard_normal(n), rng.standard_normal(n)       # always drawn (see slope_spd)
        b.zs.append(zs.tolist() if (b.var_c > 0 and on("res")) else None)
        b.zr.append(zr.tolist() if (b.var_c > 0 and on("rst")) else None)
        ccs = 4 * kT * b.gamma * (b.vdd - b.v0) / (b.r if i == 0 else b.r / (1.0 + b.kmis)) / (b.veff * b.cs * b.cs) \
            if b.gamma > 0 else 0.0
        b.ccs.append(ccs)
        zc = None
        if b.gamma > 0:
            g = _gen(b, "cs" if i == 0 else "cs2")
            zc = g.standard_normal(n)
        b.zc.append(zc.tolist() if (zc is not None and ccs > 0 and on("isrc")) else None)
    b.zj = (_gen(b, "jt0").standard_normal(n) * b.jt0).tolist() if b.jt0 > 0 else None
    # per mode S = +1 / -1: tau_i / (1 + S kmode / 2) and the current-source coefficient times (1 + S kmode / 2);
    # with kmode = 0 both are the values above exactly (x / 1.0 and x * 1.0)
    b.tmode = {S: [tau / (1.0 + S * b.kmode / 2) for tau in b.taus] for S in (1, -1)}
    b.cmode = {S: [c * (1.0 + S * b.kmode / 2) for c in b.ccs] for S in (1, -1)}
    b.dvr = b.vdd - b.v0
    b.nwrong = 0


def step(b, ref, div, s):
    k = b.sim.k
    S = -1.0 if s < 0 else 1.0
    on = S * (div - ref) + b.t0 + S * b.skew * 0.5
    if b.zj is not None:
        on += b.zj[k]
    v = b.v0
    if on > 0:
        ccs = b.cmode[S]
        for i, tau in enumerate(b.tmode[S]):               # this mode's time constants (kmode)
            d = math.exp(-on / tau)                        # (vdd - v) / (vdd - v0) of this side
            v += b.dvr * (1.0 - d)
            if b.zr[i] is not None:                        # reset kT/cs, decayed through r
                v += math.sqrt(b.var_c) * d * b.zr[i][k]
            if b.zs[i] is not None:                        # the resistor's noise over the on-time
                v += math.sqrt(-b.var_c * math.expm1(-2 * on / tau)) * b.zs[i][k]
            if b.zc[i] is not None:                        # current-source channel noise over the on-time
                v += math.sqrt(ccs[i] * on) * b.zc[i][k]
    else:
        b.nwrong += 1                                      # the ramp never started: reset level and its kT/cs
        for i in range(len(b.taus)):
            if b.zr[i] is not None:
                v += math.sqrt(b.var_c) * b.zr[i][k]
    return v
