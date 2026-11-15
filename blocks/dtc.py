"""Digital-to-time converter (DTCBlock.m).

The code (in units of the full-scale range) is scaled by gain, truncated to bits, bent by the INL polynomial x + a2 x^2 + a3 x^3, and times fsr is added to the edge.
Use gain = +0.5 on the reference path and -0.5 on the divider path for the pseudo-differential split of the thesis model.
"""
import math

inputs = {"t": "time", "code": "digital"}
outputs = {"t_d": "time"}
params = {"fsr": 190e-12, "bits": 10, "gain": 0.5, "a2": -8.65e-3, "a3": 0.0}


def step(b, t, code):
    L = 2 ** b.bits
    x = math.floor(b.gain * code * L) / L
    return t + (x + b.a2 * x * x + b.a3 * x * x * x) * b.fsr
