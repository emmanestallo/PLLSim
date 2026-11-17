"""Half-period MASH divider control (test fixture): the DTC range-reduction divider of W. Wu et al., ISSCC 2021
(Fig. 32.2.2): the divider output can be retimed by the VCO's falling edge, so the modulus has a resolution of
half a VCO period and the accumulated quantization error spans half the range of an ordinary MASH.

The MASH (order 1..3, bits-bit accumulators) runs on the fractional part of 2 * Nbar, Nbar = n_int + frac,
rounded to a bits-bit word (so 2 * frac can have its LSB set).
Each cycle it advances the target VCO phase by m/2 periods (m = integer half-period count). N is the phase,
from the previous interval's integer origin, at which the interval ends; it is a half-integer when the
edge falls on the VCO falling edge. Drive blocks/lf_vco.py with it (N input).
qnext: accumulated quantization error including this cycle, in VCO periods (range halved), for the DTC.
"""
import math

inputs = {}
outputs = {"N": "digital", "qnext": "digital"}
params = {"n_int": 40, "frac": 0.36458, "order": 2, "bits": 16}


def reset(b):
    b.M = 2 ** int(b.bits)
    two = 2 * b.frac
    b.I2 = 2 * int(b.n_int) + math.floor(two)
    b.F = round((two - math.floor(two)) * b.M)
    b.a1 = b.a2 = b.a3 = 0
    b.c2d = b.c3d = b.c3dd = 0
    b.phi = 0.0          # fractional part of the target phase (0 or 0.5)
    b.q = 0.0


def step(b):
    M, order = b.M, int(b.order)
    s = b.a1 + b.F
    c1, b.a1 = s // M, s % M
    s = b.a2 + b.a1
    c2, b.a2 = s // M, s % M
    s = b.a3 + b.a2
    c3, b.a3 = s // M, s % M
    if order == 1:
        y = c1
    elif order == 2:
        y = c1 + c2 - b.c2d
    else:
        y = c1 + c2 - b.c2d + c3 - 2 * b.c3d + b.c3dd
    b.c2d, b.c3dd, b.c3d = c2, b.c3d, c3
    m = b.I2 + y                       # half periods this cycle
    end = b.phi + 0.5 * m              # interval end, from the integer origin of its start
    b.phi = end - math.floor(end)
    b.q += 0.5 * (y - b.F / M)
    return end, b.q
