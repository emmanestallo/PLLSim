"""Pulsed gm current -> RC loop filter -> VCO, solved exactly in continuous time (analog sampling PLLs).

Each step runs from one sampling instant to the next:
- Sub-sampling: wire `stop` to the reference. The interval ends at the reference edge, and `phi` is the VCO phase there (cycles, 0..1; the VCO edge is at phi = 0). Feed phi to an sspd.
- Reference sampling: leave `stop` unconnected. The interval ends at the N-th VCO edge, which is the divider edge on `t`. Feed t to an spd as its div input. N may be a half-integer (N + 0.5): the interval then ends half a period later, on the falling edge of an ideal 50 %-duty VCO (the half-period divider of DTC range reduction).
The current i (from gm) flows for tp seconds from the sampling instant (tp = 0: the whole interval). The filter is C2 in parallel with R + C1, plus an optional R3-C3 section in front of the VCO (r3 = 0: none). VCO: f = f0 + kvco (v - v0). jitter is the rms period jitter per VCO cycle (white FM, L = f0^3 jitter^2 / f^2).
Every VCO edge in the last pn_cycles cycles is kept for the phase-noise plot. v is the control voltage at the sampling instant.
"""
import math

import numpy as np

from pllsim.ctloop import CTLoop

inputs = {"i": "current", "stop": "time", "N": "digital"}
outputs = {"t": "time", "phi": "digital", "v": "voltage"}
params = {"tp": 0.0, "r": 1e3, "c1": 400e-12, "c2": 25e-12, "r3": 0.0, "c3": 0.0,
          "f0": 6.45e9, "kvco": 50e6, "v0": 0.5, "jitter": 2e-15, "phi0": 0.5}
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
    if ss:
        s1 = stop - b.t0
        y1, dth, _ = loop.run(b.y, i, tp, s1)
        dn = b.z[k] * math.sqrt(b.rate * s1)
        theta1 = b.theta + dth + dn
    else:
        theta1 = float(N)                     # a half-integer N ends on the falling edge (50 % duty)
        s1 = loop.cross(b.y, i, tp, b.theta, theta1, b.slast, b.z[k], b.rate)
        y1, _, _ = loop.run(b.y, i, tp, s1)
        dn = b.z[k] * math.sqrt(b.rate * s1)
    if k >= b.sim.n - b.sim.pn_cycles:
        b.edges.append(b.t0 + loop.edge_times(b.y, i, tp, b.theta, theta1, s1, dn, b.rate, b.sim.rng))
    v = loop.vout(y1, i if (tp <= 0 or s1 <= tp) else 0.0)
    b.t0 = stop if ss else b.t0 + s1
    b.theta = theta1 - math.floor(theta1)
    b.y, b.slast = y1, s1
    return b.t0, b.theta, v
