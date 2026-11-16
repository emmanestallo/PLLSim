"""Test reference: edge k at k*Tref with sinusoidal phase modulation of amp radians (at fref) at fm Hz. No noise.

A phase tone of amplitude amp gives two spurs at +-fm, each at 20*log10(amp/2) dBc.
"""
import math

inputs = {}
outputs = {"t": "time"}
params = {"amp": 1e-3, "fm": 5e6}


def step(b):
    k, T = b.sim.k, b.sim.tref
    return k * T + b.amp / (2 * math.pi * b.sim.fref) * math.sin(2 * math.pi * b.fm * k * T)
