"""Test reference: edge k at k*Tref, delayed by delta from cycle k0 on (a reference phase step). No noise."""

inputs = {}
outputs = {"t": "time"}
params = {"delta": 1e-15, "k0": 2000}


def step(b):
    k = b.sim.k
    return k * b.sim.tref + (b.delta if k >= b.k0 else 0.0)
