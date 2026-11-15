"""Sampling phase detector: the divider edge samples a sinusoidal reference.

v = vcm + amp * sin(2 pi fref (div - ref)) + kT/C noise, held for the cycle.
Gain near lock: 2 pi fref amp volts per second of time error. Set cs = 0 for a noiseless sampler.
"""
import math

inputs = {"ref": "time", "div": "time"}
outputs = {"v": "voltage"}
params = {"amp": 0.5, "vcm": 0.5, "cs": 1e-12, "temp": 300.0}
noise = {"cs": 0.0}             # value that turns this noise source off (Contributions)


def reset(b):
    sigma = math.sqrt(1.380649e-23 * b.temp / b.cs) if b.cs > 0 else 0.0
    b.noise = (b.sim.rng.standard_normal(b.sim.n) * sigma).tolist()


def step(b, ref, div):
    w = 2 * math.pi * b.sim.fref
    return b.vcm + b.amp * math.sin(w * (div - ref)) + b.noise[b.sim.k]
