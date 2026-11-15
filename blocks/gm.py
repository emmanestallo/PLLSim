"""Transconductor: i = gm * (v - vref), clipped to +/- imax."""

inputs = {"v": "voltage"}
outputs = {"i": "current"}
params = {"gm": 1e-3, "vref": 0.5, "imax": 1e-3}


def step(b, v):
    i = b.gm * (v - b.vref)
    return min(max(i, -b.imax), b.imax)
