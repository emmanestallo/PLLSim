"""Reference clock: edge k at k*Tref plus white phase noise (addRefNoise.m).

pn_dbc is the single-sided noise floor in dBc/Hz; -300 or lower turns it off.
"""
import math

inputs = {}
outputs = {"t": "time"}
params = {"pn_dbc": -155.0}
noise = {"pn_dbc": -400}       # value that turns this noise source off (Contributions)


def reset(b):
    n, fref = b.sim.n, b.sim.fref
    if b.pn_dbc > -300:
        phi_rms = math.sqrt(10 ** (b.pn_dbc / 10) * fref)
        b.jit = (b.sim.rng.standard_normal(n) * phi_rms / (2 * math.pi * fref)).tolist()
    else:
        b.jit = [0.0] * n


def step(b):
    k = b.sim.k
    return k * b.sim.tref + b.jit[k]
