"""Digital PI loop filter in DCO LSBs (DLFBlock.m), with the thesis gear shifting.

integ += alpha * e and code = beta * e + integ, truncated to frac fractional bits and clipped to a signed bits-bit word.
If |terr| > th2 (th1) the gains are multiplied by ka2, kb2 (ka1, kb1). Leave terr unconnected to turn gear shifting off.
"""
import math

inputs = {"e": "digital", "terr": "time"}
outputs = {"code": "digital"}
params = {"alpha": 1.0, "beta": 32.0, "bits": 20, "frac": 0,
          "th1": 100e-12, "ka1": 128, "kb1": 32,
          "th2": 200e-12, "ka2": 4096, "kb2": 1024}
fullscale = {"code": lambda b: 2 ** (b.bits - 1)}


def reset(b):
    b.integ = 0.0


def step(b, e, terr):
    alpha, beta = b.alpha, b.beta
    if abs(terr) > b.th2:
        alpha, beta = alpha * b.ka2, beta * b.kb2
    elif abs(terr) > b.th1:
        alpha, beta = alpha * b.ka1, beta * b.kb1
    b.integ += alpha * e
    scale = 2 ** b.frac
    code = math.floor((beta * e + b.integ) * scale) / scale
    top = 2 ** (b.bits - 1)
    return min(max(code, -top), top - 1 / scale)
