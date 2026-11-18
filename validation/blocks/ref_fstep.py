"""Test reference with a frequency step: edge k at k*Tref until cycle k0, then the period becomes Tref*(1 + eps).

A locked loop then sees its oscillator off the new target by fe = eps * f_vco (eps > 0: the reference slows down,
so the oscillator is fast and the divider edges come early). No noise. Used for lock-in (cycle-slip) tests.
"""

inputs = {}
outputs = {"t": "time"}
params = {"eps": 0.0, "k0": 2000}


def step(b):
    k = b.sim.k
    T = b.sim.tref
    return k * T if k < b.k0 else b.k0 * T + (k - b.k0) * T * (1.0 + b.eps)
