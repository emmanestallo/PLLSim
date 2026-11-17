"""Slope sampling phase detector: an edge starts a voltage ramp on a capacitor, the other edge samples it.

What it does in the PLL
    Drop-in for the sinusoidal `spd` (same `ref`, `div` inputs and `v` output). The reference-path edge (after the
    DTC) starts a ramp on the capacitor c from its reset level v0; the divider edge samples it. Two ramp circuits:

        shape "ic"  a current source charges c (Jin et al., RFIC 2021, Fig. 5; Liao and Dai, JSSC 2021):
                    slope i / c. A finite output resistance ro bends it (Liao and Dai, eq. 6): it charges
                    toward v0 + i ro with time constant ro c. It stops at vtop, where the source runs out of
                    headroom (the compliance limit).
        shape "rc"  a resistor r charges c toward vtop (the supply), as in Wu et al., JSSC 2019, Sec. IV-B, and
                    the RC sampler of Liu et al., JSSC 2026, eq. 1 (there a discharge, vtop < v0).

    Both are one exponential, t counted from the reference edge:

        v(t) = vf + (v0 - vf) exp(-t / tau)        ic: vf = v0 + i ro, tau = ro c (ro = 0: v0 + (i / c) t)
                                                   rc: vf = vtop,      tau = r c

    The output is the sampled voltage itself. The loop locks where it equals the gm stage's reference, so the
    lock level is gm.vref (set vth, the comparator threshold, to the same value) and the ramp has run

        t_res = tau ln((vf - v0) / (vf - vref))    (ic, ro = 0: (vref - v0) c / i)

    when it is sampled (Liao and Dai's t_res). The gain is the slope there, K = (vf - vref) / tau volts per second
    of time error (i / c for an ideal source): Wu et al.'s K_SPD = K_slope / (2 pi f_ref) per rad of reference
    phase, eq. 1. A larger vref - v0 buys a longer ramp and more source noise; it is a design choice, not a knob.

    A falling ramp (i < 0, or vtop < v0) is allowed: its gain is negative, so give the gm stage a negative gm.

The window (what happens far from lock)
    gate 1  sequential, with the timing logic of Jin et al. (Figs. 3, 4: a 3-state PFD, the ramp started by one
            edge, stopped at the other and reset after the sample) and the edge roles of Wu et al. and Liao and Dai
            (the reference edge starts the ramp; Jin et al.'s text has it both ways). A divider edge before the
            reference edge reads v0, a late one reads the ramp, and one later than the ramp's end reads the end
            (vtop for ic, the ramp value for rc). Like a 3-state PFD it slips a cycle when the error passes a full
            period: an edge at least T late reads the end of its ramp and the next reference edge is dropped, so
            the following cycles are measured from one period later (an edge at least T early likewise). Behind
            a slow VCO, drifting delta per cycle, the error after a slip restarts near 0, below the lock point
            t_res, for about t_res / delta cycles out of every T / delta: a fraction t_res / T of the time on the
            wrong side, as for a real 3-state PFD whose lock sits t_res off centre. The average stays strongly
            on the right side and the loop pulls in from any frequency offset. Checked cycle by cycle against an
            event-driven 3-state PFD in tests/test_slope_spd.py.
    gate 0  free-running: every reference edge starts a ramp that is reset win * T later, and the divider edge
            samples whatever is there: the phase (div - ref) mod T reads the ramp before win * T and v0 after it.
            A divider edge more than win * T late reads v0 and pushes the wrong way, so the capture range is finite.

Noise (all thermal, white from cycle to cycle because the ramp restarts from its reset every cycle)
    The ramp node is an Ornstein-Uhlenbeck process: current noise of one-sided density S into c, discharged by the
    node's resistance (time constant tau). At the sample, t after the start, its variance is

        var(t) = kT/c exp(-2t/tau)  +  (S tau / (4 c^2)) (1 - exp(-2t/tau))
                 `-- reset (rst) --'    `------- charging element (gamma) -------'

    rst     kT/c left on the ramp capacitor by its reset switch; it decays with the RC (for an ideal source it
            stays kT/c). 1 on, 0 off.
    gamma   the charging element: S = 4 k T gamma gsrc for the current source (gsrc its transconductance;
            ro is the slope of its I-V curve, not a resistor, and adds no noise of its own); S = 4 k T gamma / r for
            the resistor (gamma = 1 for a resistor). For an ideal source the second term is 2 k T gamma gsrc t / c^2
            (gsrc = 2 i / V_eff for a MOS in saturation). For the RC with gamma = 1 the two terms add to exactly
            kT/c at every t (equipartition; Liu et al., eq. 24).
    ktc     kT/C of the sampling stages (1 on, 0 off). Both switches open between two capacitors that are otherwise
            floating (for the tap: r or ro much larger than the switch resistance), so the charge on the pair is
            fixed and the switch's noise only drives their difference, whose variance is kT over the two in series:
              sampling   a switch taps cs off the ramp node (c includes cs): kT/cs - kT/c on cs. For the RC this
                         brings the sample to exactly kT/cs, the equilibrium value.
              sharing    cq then shares with ch: lam kT/ch on ch, lam = cq / (cq + ch); referred to the sample
                         (it enters after the factor lam) kT (1/cq + 1/ch), the series capacitance's kT/C.
    The time-domain noise is var / K^2: for the ideal source kT/(i SR) + 2 k T gamma gsrc t_res / i^2.
    Not modelled: flicker noise of the source (it would move the slope slowly), charge injection and clock
    feedthrough (a constant offset), the source's turn-on transient, hold droop and leakage, comparator noise.

Sampling and hold
    cs      0: the ramp capacitor holds the sample itself (the charging stops at the sample edge: Liao and Dai,
            Jin et al.). > 0: a switch samples the ramp onto cs (Wu et al.'s CS1); count cs in c, since it
            loads the ramp while it tracks.
    ch      0: the sample is the output. > 0: once per cycle the sample (on cq = cs, or c when cs = 0) shares its
            charge with the hold capacitor ch, which drives the gm stage:
                v[k] = lam * sample[k] + (1 - lam) * v[k-1],    lam = cq / (cq + ch)
            a first-order IIR in the loop (Wu et al., eq. 5, without its half-cycle delay, which would cost
            180 f_c / f_ref degrees of phase margin; Jin et al.: 1 pF into 0.17 pF). With cs = 0 the charging
            must have stopped at the sample edge (an RC ramp with its resistor switched off). The linear model
            includes the IIR. Jin et al. ground the hold capacitor when the divider edge comes first; here the
            reset level is shared as usual.

Comparator
    e is the sign of this cycle's sample against vth (before the charge sharing): +1 when the divider edge is late
    (the sample is past the lock level), -1 when early. It is the phase-error sign the LMS calibration needs; a
    BBPD on the DTC and divider edges does not work here, because at lock the divider edge is t_res late.

Parameters
    shape   "ic" (current source) or "rc" (resistor).
    i       ic: ramp current (A); negative for a discharge.
    ro      ic: output resistance of the current source (ohm); 0 = ideal (a straight ramp).
    r       rc: charging resistor (ohm).
    c       ramp capacitance (F), everything on the ramp node while it charges.
    v0      reset (start) level of the ramp (V).
    vtop    ic: the level where the source stops (compliance); rc: the supply the resistor charges toward (V).
    gate    1: sequential start/sample/reset with a PFD (monotonic); 0: free-running ramp reset win * T after it
            starts.
    win     gate 0: the fraction of the reference period the ramp runs before its reset (0 < win <= 1).
    cs, ch  sampling and hold capacitors (F), see above.
    vth     comparator threshold for e (V): set it to gm.vref.
    gsrc    ic: transconductance of the current source (S), for its noise.
    gamma   excess noise factor of the charging element; 0 = noiseless.
    rst     1: kT/c of the ramp reset; 0: off.
    ktc     1: kT/C of the sampling and hold stages (only with cs or ch > 0); 0: off.
    temp    temperature (K).

Inputs
    ref     reference edge time, after the DTC if there is one (s): starts the ramp.
    div     divider edge time (s): samples it.

Outputs
    v       sampled voltage, held until the next sample (V).
    e       comparator sign, +1 late / -1 early.

State kept between cycles
    vh      the hold capacitor's voltage (with ch > 0).
    nslip   gate 1: whole periods the PFD has slipped (an integer); the error it measures is div - ref - nslip T.
    zs, zr, zq, zh   one standard-normal draw per cycle for the source, reset, sampling and sharing noise, or
            None when that source is off. All four are always drawn, in this order, so switching one off leaves
            every other block's random numbers unchanged.

Per-cycle variables in step()
    dt      time from the ramp's start to the sample (s): div - ref - nslip T with gate 1, (div - ref) mod T with
            gate 0.
    vq      this cycle's sample, before the charge sharing (V).
"""
import math

inputs = {"ref": "time", "div": "time"}
outputs = {"v": "voltage", "e": "digital"}
params = {"shape": "ic", "i": 5e-4, "ro": 0.0, "r": 1e3, "c": 1e-12, "v0": 0.2, "vtop": 1.0,
          "gate": 1, "win": 0.5, "cs": 0.0, "ch": 0.0, "vth": 0.5,
          "gsrc": 5e-3, "gamma": 1.0, "rst": 1, "ktc": 1, "temp": 300.0}
noise = {"gamma": 0.0, "rst": 0, "ktc": 0}      # value that turns each noise source off (Contributions)

KB = 1.380649e-23


def reset(b):
    shape = str(b.shape).strip().lower()
    if shape not in ("ic", "rc"):
        raise ValueError(f"slope_spd: shape must be 'ic' or 'rc', not {b.shape!r}")
    if not b.c > 0:
        raise ValueError("slope_spd: need c > 0")
    if b.ro < 0 or b.gsrc < 0 or b.gamma < 0 or b.ch < 0 or not 0 <= b.cs < b.c or not b.temp > 0:
        raise ValueError("slope_spd: need ro, gsrc, gamma, ch >= 0, 0 <= cs < c (c includes cs) and temp > 0")
    if not b.gate and not 0 < b.win <= 1:
        raise ValueError("slope_spd: gate 0 needs 0 < win <= 1")
    b.ic = shape == "ic"
    if b.ic:
        if b.i == 0:
            raise ValueError("slope_spd: need i != 0")
        b.tau = b.ro * b.c if b.ro > 0 else 0.0            # 0: ideal source, straight ramp
        b.vf = b.v0 + b.i * b.ro if b.ro > 0 else math.copysign(math.inf, b.i)
        b.sr = b.i / b.c
        b.g = b.gsrc                                        # noise conductance: S = 4 k T gamma g
        if (b.vtop - b.v0) * b.i <= 0:
            raise ValueError("slope_spd: vtop must lie on the side the current drives the ramp (above v0 for i > 0)")
        if b.tau == 0:
            b.t_end = (b.vtop - b.v0) / b.sr                 # time to reach the compliance limit
        elif (b.vf - b.vtop) * b.i > 0:
            b.t_end = b.tau * math.log((b.vf - b.v0) / (b.vf - b.vtop))
        else:
            b.t_end = math.inf                              # the bend flattens the ramp before vtop
    else:
        if not b.r > 0 or b.vtop == b.v0:
            raise ValueError("slope_spd: rc needs r > 0 and vtop != v0")
        b.tau, b.vf, b.g, b.t_end = b.r * b.c, b.vtop, 1.0 / b.r, math.inf
    b.s = 1.0 if (b.vtop > b.v0) else -1.0                  # rising or falling ramp

    kT = KB * b.temp
    b.var_r = kT / b.c if b.rst else 0.0                    # reset kT/c at the start of the ramp
    b.kq = kT * b.gamma * b.g / b.c ** 2 if b.gamma > 0 else 0.0     # S / (4 c^2): source noise, V^2/s
    b.cq = b.cs if b.cs > 0 else b.c                        # the capacitor that carries the sample
    b.lam = b.cq / (b.cq + b.ch) if b.ch > 0 else 1.0
    # kT over the two capacitors in series drives their difference; this is its share on the one that is kept
    sig_q = math.sqrt(kT * (1 / b.cs - 1 / b.c)) if (b.cs > 0 and b.ktc) else 0.0      # cs tapped off c
    sig_h = math.sqrt(b.lam * kT / b.ch) if (b.ch > 0 and b.ktc) else 0.0             # cq shared into ch
    b.vh = b.vth
    b.nslip = 0

    # all four are drawn, so the random stream of every other block is the same with a source on or off; only the
    # lists of the sources that are on are kept
    rng, n = b.sim.rng, b.sim.n
    zs, zr, zq, zh = (rng.standard_normal(n) for _ in range(4))
    b.zs = zs.tolist() if b.kq > 0 else None
    b.zr = zr.tolist() if b.var_r > 0 else None
    b.zq = (zq * sig_q).tolist() if sig_q > 0 else None
    b.zh = (zh * sig_h).tolist() if sig_h > 0 else None


def ramp(b, t):
    """(value, reset-noise variance, source-noise variance) of the ramp t >= 0 after its start (t <= t_end)."""
    if b.tau == 0:                                         # ideal current source
        return b.v0 + b.sr * t, b.var_r, 2 * b.kq * t
    d = math.exp(-2 * t / b.tau)
    return b.v0 - (b.vf - b.v0) * math.expm1(-t / b.tau), b.var_r * d, -b.kq * b.tau * math.expm1(-2 * t / b.tau)


def step(b, ref, div):
    k = b.sim.k
    dt = div - ref
    T = b.sim.tref
    if not b.gate:
        dt %= T                                            # the ramp started by the latest reference edge
        running = dt < b.win * T
    else:
        dt -= b.nslip * T                                  # the PFD's pairing of the edges
        running = dt >= 0.0                                # the divider edge came after the start
        if dt >= T:                                        # a whole period late: the next reference edge is lost
            b.nslip += 1
        elif dt <= -T:                                     # a whole period early: a divider edge is lost
            b.nslip -= 1
    if running:
        v, var_r, var_s = ramp(b, min(dt, b.t_end))
        if b.zr is not None:                               # the two parts are independent: one draw each
            v += math.sqrt(var_r) * b.zr[k]
        if b.zs is not None:
            v += math.sqrt(var_s) * b.zs[k]
    else:                                                  # in reset: the start level and its kT/c
        v = b.v0 + (math.sqrt(b.var_r) * b.zr[k] if b.zr is not None else 0.0)
    if b.zq is not None:
        v += b.zq[k]                                       # kT/cs of the sampling switch
    e = 1 if (v - b.vth) * b.s >= 0 else -1
    if b.lam < 1.0:
        b.vh = b.lam * v + (1.0 - b.lam) * b.vh + (b.zh[k] if b.zh is not None else 0.0)
        return b.vh, e
    return v, e
