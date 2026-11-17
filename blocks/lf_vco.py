"""Pulsed gm current -> RC loop filter -> VCO (with its divider), solved exactly in continuous time (analog
sampling PLLs).

What it does in the PLL
    The transconductor's current charges the loop filter; the filter voltage tunes the VCO; the VCO phase is
    integrated exactly between sampling instants. Each step runs from one sampling instant to the next:
    - Sub-sampling: wire `stop` to the reference. The interval ends at the reference edge, and `phi` is the
      VCO phase there (cycles, 0..1; the VCO rising edge is at phi = 0). Feed phi to an sspd.
    - Reference sampling: leave `stop` unconnected. The block also acts as the divider: the interval ends at
      the N-th VCO edge, output on `t`; feed t to an spd as its div input. N may be a half-integer end phase
      (dsm with half = 1, DTC range reduction): the interval then ends on the VCO falling edge, duty * T after
      the rising edge (duty = 0.5: an ideal 50 % clock), and h = 1 flags that cycle for the LMS duty-cycle
      correction.
    The current i (from gm) flows for tp seconds from the sampling instant (tp = 0: the whole interval). Every
    VCO rising edge in the last pn_cycles cycles is kept for the phase-noise plot.

Parameters
    tp      gm current pulse width from the sampling instant (s); 0 = the current is held the whole interval.
    r, c1   series R-C1 branch of the type-II loop filter (ohm, F): the stabilizing zero.
    c2      shunt capacitor at the filter input (F): the ripple pole.
    r3, c3  optional extra R3-C3 low-pass in front of the VCO (r3 = 0: none).
    f0      VCO frequency at v = v0 (Hz).
    kvco    VCO tuning gain (Hz/V): f = f0 + kvco * (v - v0).
    v0      control voltage at f0, and the starting voltage of every capacitor (V).
    jitter  rms period jitter per VCO cycle (s): white FM, L(f) = f0^3 jitter^2 / f^2.
    phi0    starting VCO phase for sub-sampling (cycles).
    duty    fraction of each VCO period the output is high (0.5 = ideal); only used for half-integer N.

Inputs
    i       gm current of the previous sample (A); delayed one cycle, so the sample at one divider edge drives
            the current over the next interval.
    stop    reference edge time (s) for sub-sampling; unconnected for reference sampling.
    N       division ratio, or the end phase from dsm in half mode.

Outputs
    t       end of this interval (s): the divider edge (reference sampling) or the reference edge.
    phi     VCO phase at that instant (cycles, 0..1): 0 for a rising edge, duty for a falling edge.
    v       control voltage at the sampling instant (V).
    h       1 if the divider edge is a VCO falling edge (half-integer N), else 0.

State kept between cycles
    loop    the continuous-time filter + VCO solver (pllsim/ctloop.py).
    y       filter state: the capacitor voltages.
    t0      time of the last sampling instant (s).
    theta   VCO phase at t0 (cycles, in 0..1).
    rate    VCO phase diffusion rate, jitter^2 * f0^3 (cycles^2 per second).
    z       one standard-normal draw per cycle for that diffusion.
    slast   length of the last interval (s), a starting guess for the edge search.
    edges   VCO rising edges of the last pn_cycles cycles.

Per-cycle variables in step()
    ss      True for sub-sampling (stop connected).
    s1      length of this interval (s).
    theta1  VCO phase at the end of the interval (cycles from the start period's rising edge).
    dn      phase-noise increment over the interval (cycles).
"""
import math

import numpy as np

from pllsim.ctloop import CTLoop

inputs = {"i": "current", "stop": "time", "N": "digital"}
outputs = {"t": "time", "phi": "digital", "v": "voltage", "h": "digital"}
params = {"tp": 0.0, "r": 1e3, "c1": 400e-12, "c2": 25e-12, "r3": 0.0, "c3": 0.0,
          "f0": 6.45e9, "kvco": 50e6, "v0": 0.5, "jitter": 2e-15, "phi0": 0.5, "duty": 0.5}
defaults = {"stop": float("nan"), "N": 43}   # stop unconnected -> reference sampling
delayed = ["i"]                              # the current comes from the previous sample
noise = {"jitter": 0.0}


def reset(b):
    b.loop = CTLoop(b.r, b.c1, b.c2, b.r3, b.c3, 0.0, b.f0, b.kvco, b.v0)
    b.y = b.loop.state(b.v0)                 # every capacitor at v0, no current
    b.t0 = -b.sim.tref                       # the first interval ends at reference edge 0
    b.theta = None                           # VCO phase at t0, cycles in [0, 1)
    b.rate = b.jitter ** 2 * b.f0 ** 3       # phase diffusion, cycles^2 per second
    b.z = b.sim.rng.standard_normal(b.sim.n).tolist()
    b.slast = b.sim.tref
    b.edges = []


def step(b, i, stop, N):
    k, loop = b.sim.k, b.loop
    ss = stop == stop                         # NaN (unconnected) -> reference sampling
    if b.theta is None:
        b.theta = (b.phi0 % 1.0) if ss else 0.0
    tp = b.tp if b.tp > 0 else 0.0
    falling = False
    if ss:
        # sub-sampling: run the filter and VCO up to the reference edge, read the phase there
        s1 = stop - b.t0
        y1, dth, _ = loop.run(b.y, i, tp, s1)
        dn = b.z[k] * math.sqrt(b.rate * s1)
        theta1 = b.theta + dth + dn
    else:
        # reference sampling: find when the VCO phase reaches the end phase (the divider edge)
        whole = math.floor(N)
        falling = (N - whole) > 0.25          # a half-integer N ends on the falling edge
        theta1 = whole + b.duty if falling else float(N)
        s1 = loop.cross(b.y, i, tp, b.theta, theta1, b.slast, b.z[k], b.rate)
        y1, _, _ = loop.run(b.y, i, tp, s1)
        dn = b.z[k] * math.sqrt(b.rate * s1)
    if k >= b.sim.n - b.sim.pn_cycles:
        b.edges.append(b.t0 + loop.edge_times(b.y, i, tp, b.theta, theta1, s1, dn, b.rate, b.sim.rng))
    v = loop.vout(y1, i if (tp <= 0 or s1 <= tp) else 0.0)   # control voltage at the new sampling instant
    b.t0 = stop if ss else b.t0 + s1
    b.theta = theta1 - math.floor(theta1)
    b.y, b.slast = y1, s1
    return b.t0, b.theta, v, 1 if falling else 0
