"""Digital-to-time converter (DTCBlock.m).

The code is scaled by gain, offset added (both in units of the full-scale range), truncated to bits, bent by the INL polynomial x + a2 x^2 + a3 x^3, and times fsr is added to the edge.
Use gain = +0.5 on the reference path and -0.5 on the divider path for the pseudo-differential split of the thesis model.
offset keeps x in 0..1 when the code is signed, e.g. gain = offset = Tvco/fsr for a code of -1..+1 VCO periods.
sat = 1 clips x to the physical range 0 .. 1 - 1/2^bits (a code past full scale gives the end delay); sat = 0 (default) lets x run past it, as the thesis model does.
jitter adds white Gaussian time noise (rms, s) to every output edge: the DTC's own thermal noise, independent of every other block.
"""
import math

inputs = {"t": "time", "code": "digital"}
outputs = {"t_d": "time"}
params = {"fsr": 190e-12, "bits": 10, "gain": 0.5, "a2": -8.65e-3, "a3": 0.0, "offset": 0.0,
          "sat": 0, "jitter": 0.0}
noise = {"jitter": 0.0}         # value that turns this noise source off (Contributions)


def reset(b):
    # draw only when the noise is on, so a DTC without jitter leaves the shared generator untouched
    b.nz = (b.sim.rng.standard_normal(b.sim.n) * b.jitter).tolist() if b.jitter > 0 else None


def step(b, t, code):
    L = 2 ** b.bits
    x = math.floor((b.gain * code + b.offset) * L) / L
    if b.sat:
        x = min(max(x, 0.0), 1.0 - 1.0 / L)
    d = t + (x + b.a2 * x * x + b.a3 * x * x * x) * b.fsr
    return d if b.nz is None else d + b.nz[b.sim.k]
