"""Digital loop filter (DLFBlock.m): a proportional-integral (PI) filter in DCO LSBs, with the thesis's gear
shifting.

What it does in the PLL
    It turns the phase detector's +-1 decisions into the DCO frequency code. The proportional path (beta)
    gives the loop its bandwidth and phase margin; the integral path (alpha) removes any static frequency
    error (a type-II loop). Gear shifting multiplies both gains while the time error is large, for fast lock.

        integ <- integ + alpha * e
        code  =  beta * e + integ        (truncated to frac fractional bits, clipped to a signed bits-bit word)

Parameters
    alpha   integral gain (LSB per decision).
    beta    proportional gain (LSB per decision). Note: some papers swap the two names.
    bits    width of the output code (signed); the code is clipped to -2^(bits-1) .. 2^(bits-1) - 2^-frac.
    frac    fractional bits kept in the code (0 = integer code).
    th1, ka1, kb1   gear 1: while |terr| > th1 (s), alpha and beta are multiplied by ka1 and kb1.
    th2, ka2, kb2   gear 2: while |terr| > th2 (s), they are multiplied by ka2 and kb2 instead.

Inputs
    e       PD decision (+1 / -1).
    terr    ideal time error from the BBPD (s), used only to pick the gear; leave it unconnected to turn gear
            shifting off.

Output
    code    DCO frequency control word (LSBs).

State kept between cycles
    integ   the integral path's accumulator (LSBs).

Per-cycle variables in step()
    alpha, beta   this cycle's gains after gear shifting.
    scale         2^frac: the code resolution is 1/scale LSB.
    top           2^(bits-1): the clipping limit.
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
    # gear shifting: larger gains while far from lock
    alpha, beta = b.alpha, b.beta
    if abs(terr) > b.th2:
        alpha, beta = alpha * b.ka2, beta * b.kb2
    elif abs(terr) > b.th1:
        alpha, beta = alpha * b.ka1, beta * b.kb1
    # PI filter, then quantize to the code's resolution and clip to its width
    b.integ += alpha * e
    scale = 2 ** b.frac
    code = math.floor((beta * e + b.integ) * scale) / scale
    top = 2 ** (b.bits - 1)
    return min(max(code, -top), top - 1 / scale)
