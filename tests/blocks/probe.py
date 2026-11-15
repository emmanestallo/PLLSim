"""Test probe: records an edge every cycle as its offset from k*Tref (s), on a digital wire."""

inputs = {"t": "time"}
outputs = {"x": "digital"}
params = {}


def step(b, t):
    return t - b.sim.k * b.sim.tref
