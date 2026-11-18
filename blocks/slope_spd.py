"""Slope sampling phase detector (PoliMi / Wu): the reference edge starts a current charging cs, the divider edge
stops it, so cs holds a voltage proportional to the time between the two edges.

What it does in the PLL
    Drop-in for the sinusoidal `spd` (same `ref`, `div` inputs and `v` output), as in Mercandelli et al., JSSC
    2022 (the "slope-control circuit": I_spd charges C1 from the reference edge until the divider edge) and Wu et
    al., JSSC 2019 (K_slope, sampled by the divider edge). The on-time is the phase difference, dt = div - ref:

        v = v0 + (i / cs) * dt          clipped to v0 when dt <= 0 (the divider edge came first: no charge)
                                        and to vtop when the ramp reaches it (the source's headroom)

    The output is that sampled voltage. The loop locks where it equals the gm stage's reference gm.vref, so at
    lock the ramp has run t_res = (vref - v0) * cs / i, and the gain is K = i / cs volts per second of time error
    (Mercandelli et al.'s K_pd = I_spd / C1; Wu et al.'s K_SPD = K_slope / (2 pi f_ref) per rad, eq. 1).
    A falling ramp (i < 0, vtop < v0) is allowed: its gain is negative, so give the gm stage a negative gm.

    Each reference edge is paired with the divider edge of the same cycle. Far from lock dt grows past the ramp
    and the sample stays at a rail with the right sign, so this model acquires from any frequency offset; a real
    detector of this kind relies on a separate frequency-acquisition loop (Mercandelli et al.'s ADCFT).

Noise (always on; white from cycle to cycle, because the capacitor is reset before every ramp)
    reset   kT/cs left on cs by its reset switch: variance kT/cs.
    source  the current source's white noise, one-sided density S = 4 k T gn (gn = gamma gm, e.g. gamma 2i/V_eff
            for a MOS in saturation), integrated on cs over the on-time: variance 2 k T gn dt / cs^2.
            Mercandelli et al.'s eq. (3) and Liao and Dai's eq. (2) write S dt / cs^2, twice this; a 1:1 mirror that
            copies its reference device's noise would give theirs (set gn twice as large for that).
    sharing kT/C of the cs -> ch sharing switch (with ch > 0), below.
    The time-domain jitter per sample is var / K^2: kT/(i K) + 2 k T gn t_res / i^2. The noise components of a
    run show the three apart (`rst`, `src`, `ktc`: internal switches, not parameters); temp = 0 makes the block
    noiseless.
    Not modelled: flicker noise of the source, charge injection and clock feedthrough (a constant offset), the
    source's turn-on transient, hold droop and leakage, comparator noise.

Sampling and hold (two capacitors)
    cs      the sampling capacitor (Mercandelli et al.'s C1, Wu et al.'s CS1): charged by the ramp, holds the sample.
    ch      the hold capacitor (C2, CS2). 0: none, the gm stage reads cs. > 0: once per cycle cs shares its charge
            with ch, which drives the gm stage:
                v[k] = lam * sample[k] + (1 - lam) * v[k-1],    lam = cs / (cs + ch)
            a first-order IIR in the loop (Wu et al., eq. 5, without its half-cycle delay; Wu et al.: 200 fF and
            200 fF; Mercandelli et al.: 250 fF into the 750 fF loop-filter capacitor). The sharing switch opens
            between two otherwise floating capacitors, so its noise drives only their difference, kT over the two in
            series: lam kT/ch on ch, kT (1/cs + 1/ch) referred to the sample, set by the smaller capacitor.

Comparator
    e is the sign of this cycle's sample against vth (before the charge sharing): +1 when the divider edge is late,
    -1 when early. It is the phase-error sign the LMS calibration needs (Wu et al.'s comparator); a BBPD on the
    DTC and divider edges does not work here, because at lock the divider edge is t_res late.

Parameters
    i       charging current (A); negative for a discharge.
    cs      sampling capacitor (F).
    ch      hold capacitor (F); 0 = none.
    v0      reset (start) level of the ramp (V).
    vtop    the level where the ramp stops: the current source's compliance (V).
    vth     comparator threshold for e (V): set it to gm.vref.
    gn      noise conductance of the current source, gamma * gm (S): its noise density is 4 k T gn.
    temp    temperature (K).

Inputs
    ref     reference edge time, after the DTC if there is one (s): starts the ramp.
    div     divider edge time (s): stops it.

Outputs
    v       sampled voltage, held until the next sample (V).
    e       comparator sign, +1 late / -1 early.

State kept between cycles
    vh      the hold capacitor's voltage (with ch > 0).
    zs, zr, zh   one standard-normal draw per cycle for the source, reset and sharing noise, or None when that
            source is off. All three are always drawn, in this order, so switching one off leaves every other
            block's random numbers unchanged.
"""
import math

inputs = {"ref": "time", "div": "time"}
outputs = {"v": "voltage", "e": "digital"}
params = {"i": 5e-4, "cs": 1e-12, "ch": 0.0, "v0": 0.2, "vtop": 1.0, "vth": 0.5, "gn": 5e-3, "temp": 300.0}
noise = {"src": 0, "rst": 0, "ktc": 0}          # internal switches: always on, cleared one by one for the components

KB = 1.380649e-23


def reset(b):
    if not b.cs > 0 or b.i == 0:
        raise ValueError("slope_spd: need cs > 0 and i != 0")
    if (b.vtop - b.v0) * b.i <= 0:
        raise ValueError("slope_spd: vtop must lie on the side the current drives the ramp (above v0 for i > 0)")
    if b.ch < 0 or b.gn < 0 or b.temp < 0:
        raise ValueError("slope_spd: need ch, gn, temp >= 0")
    b.k = b.i / b.cs                                        # slope (V/s)
    b.t_end = (b.vtop - b.v0) / b.k                         # on-time at which the ramp reaches vtop
    b.s = 1.0 if b.i > 0 else -1.0                          # rising or falling ramp

    kT = KB * b.temp
    on = lambda k: getattr(b, k, None) != 0                 # internal noise switches (engine: None = on)
    b.var_r = kT / b.cs if on("rst") else 0.0               # reset kT/cs
    b.ks = 2 * (kT * b.gn / b.cs ** 2) if on("src") else 0.0     # source noise variance per second of on-time
    b.lam = b.cs / (b.cs + b.ch) if b.ch > 0 else 1.0
    sig_h = math.sqrt(b.lam * kT / b.ch) if (b.ch > 0 and on("ktc")) else 0.0     # kT over cs, ch in series: on ch
    b.vh = b.vth

    # all three are drawn, so the random stream of every other block is the same with a source on or off
    rng, n = b.sim.rng, b.sim.n
    zs, zr, zh = (rng.standard_normal(n) for _ in range(3))
    b.zs = zs.tolist() if b.ks > 0 else None
    b.zr = zr.tolist() if b.var_r > 0 else None
    b.zh = (zh * sig_h).tolist() if sig_h > 0 else None


def step(b, ref, div):
    k = b.sim.k
    dt = div - ref                                         # on-time: the phase difference
    t = min(dt, b.t_end) if dt > 0 else 0.0
    v = b.v0 + b.k * t
    if b.zr is not None:                                   # reset kT/cs
        v += math.sqrt(b.var_r) * b.zr[k]
    if b.zs is not None and t > 0:                         # the source's noise over the on-time
        v += math.sqrt(b.ks * t) * b.zs[k]
    e = 1 if (v - b.vth) * b.s >= 0 else -1
    if b.lam < 1.0:
        b.vh = b.lam * v + (1.0 - b.lam) * b.vh + (b.zh[k] if b.zh is not None else 0.0)
        return b.vh, e
    return v, e
