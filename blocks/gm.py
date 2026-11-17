"""Transconductor: turns the sampled phase-detector voltage into the loop filter's charging current.

What it does in the PLL
    i = gm * (v - vref), clipped to +-imax (the output stage's current limit, which slews the loop when far
    from lock).

Parameters
    gm      transconductance (A/V).
    vref    input voltage that gives zero current (V): the sampler's lock point.
    imax    largest output current in either direction (A).

Input
    v       sampled PD voltage (V).
Output
    i       current into the loop filter (A).
"""

inputs = {"v": "voltage"}
outputs = {"i": "current"}
params = {"gm": 1e-3, "vref": 0.5, "imax": 1e-3}


def step(b, v):
    i = b.gm * (v - b.vref)                  # small-signal current
    return min(max(i, -b.imax), b.imax)      # current limit
