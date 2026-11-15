"""Digital-to-time converter (DTCBlock.m).

The code is scaled by gain, offset added (both in units of the full-scale range), truncated to bits, bent by the INL polynomial x + a2 x^2 + a3 x^3, and times fsr is added to the edge.
Use gain = +0.5 on the reference path and -0.5 on the divider path for the pseudo-differential split of the thesis model.
offset keeps x in 0..1 when the code is signed, e.g. gain = offset = Tvco/fsr for a code of -1..+1 VCO periods.
"""
import math

inputs = {"t": "time", "code": "digital"}
outputs = {"t_d": "time"}
params = {"fsr": 190e-12, "bits": 10, "gain": 0.5, "a2": -8.65e-3, "a3": 0.0, "offset": 0.0}


def step(b, t, code):
    L = 2 ** b.bits
    x = math.floor((b.gain * code + b.offset) * L) / L
    return t + (x + b.a2 * x * x + b.a3 * x * x * x) * b.fsr
