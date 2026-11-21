"""Doubled reference with a duty-cycle error (validation fixture for Wu et al., JSSC 2019, Sec. IV).

A clock doubler makes one output edge from each edge of the crystal clock, so every other doubled edge comes from
the crystal's falling edge and carries its duty-cycle error. Here edge k sits at

    t_k = k T + delta * (k odd) + white noise

(the noise drawn exactly as blocks/reference.py draws it: one normal per edge, same order). The output h is 1 on
the even (early) edges and 0 on the odd ones: wired to lms.h, the DCC term gdc * h delays the early edges and
settles at gdc = delta / T_vco (with a DTC gain of T_vco / fsr), cancelling the error at the phase detector.

Parameters
    pn_dbc  single-sided phase-noise floor of the doubled reference (dBc/Hz); -300 or lower turns it off.
    delta   delay of the odd edges (s): the duty-cycle error the doubler passes on. 0 = none.

Outputs
    t       reference edge time (s).
    h       1 on even (early) edges, 0 on odd ones.
"""
import math

inputs = {}
outputs = {"t": "time", "h": "digital"}
params = {"pn_dbc": -155.0, "delta": 0.0}
noise = {"pn_dbc": -400}       # value that turns this noise source off (Contributions)


def reset(b):
    n, fref = b.sim.n, b.sim.fref
    if b.pn_dbc > -300:
        phi_rms = math.sqrt(10 ** (b.pn_dbc / 10) * fref)             # rms phase per edge (rad)
        b.jit = (b.sim.rng.standard_normal(n) * phi_rms / (2 * math.pi * fref)).tolist()
    else:
        b.jit = [0.0] * n


def step(b):
    k = b.sim.k
    odd = k % 2
    return k * b.sim.tref + (b.delta if odd else 0.0) + b.jit[k], 0 if odd else 1
