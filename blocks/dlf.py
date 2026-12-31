"""Digital loop filter (DLFBlock.m): a proportional-integral (PI) filter in DCO LSBs, with the thesis's gear
shifting.

What it does in the PLL
    It turns the phase detector's +-1 decisions into the DCO frequency code. The proportional path (beta)
    gives the loop its bandwidth and phase margin; the integral path (alpha) removes any static frequency
    error (a type-II loop). Gear shifting multiplies both gains while the time error is large, for fast lock.

        integ <- integ + alpha * e
        code  =  beta * e + integ        (truncated to frac fractional bits, clipped to a signed bits-bit word)

    With latency = D the code computed in cycle k leaves the block in cycle k + D.

Parameters
    alpha   integral gain (LSB per decision).
    beta    proportional gain (LSB per decision). Note: some papers swap the two names.
    bits    width of the output code (signed); the code is clipped to -2^(bits-1) .. 2^(bits-1) - 2^-frac.
    frac    fractional bits kept in the code (0 = integer code).
    th1, ka1, kb1   gear 1: while |terr| > th1 (s), alpha and beta are multiplied by ka1 and kb1.
    th2, ka2, kb2   gear 2: while |terr| > th2 (s), they are multiplied by ka2 and kb2 instead.
    latency   delay of the output code in whole reference cycles (integer >= 0, default 0): the pipeline registers
            of a synthesized filter, or a retimed oscillator code. The code that leaves in cycle k is the one
            computed in cycle k - latency, and 0 for k < latency. Only the output is delayed: the integrator and
            the gear selection use this cycle's inputs. It counts the cycles beyond the smallest latency of a
            sampled loop, so it is the D of the bang-bang PLL literature: with 0 the decision taken at a
            reference edge sets the oscillator period that follows this edge. A negative or non-integer value
            stops the run with an error.

Inputs
    e       PD decision (+1 / -1).
    terr    ideal time error from the BBPD (s), used only to pick the gear; leave it unconnected to turn gear
            shifting off.

Output
    code    DCO frequency control word (LSBs).

State kept between cycles
    integ   the integral path's accumulator (LSBs).
    pipe    the last `latency` codes, computed but not yet sent out, oldest first (LSBs).

Per-cycle variables in step()
    alpha, beta   this cycle's gains after gear shifting.
    scale         2^frac: the code resolution is 1/scale LSB.
    top           2^(bits-1): the clipping limit.
"""
import math
from collections import deque

inputs = {"e": "digital", "terr": "time"}
outputs = {"code": "digital"}
params = {"alpha": 1.0, "beta": 32.0, "bits": 20, "frac": 0,
          "th1": 100e-12, "ka1": 128, "kb1": 32,
          "th2": 200e-12, "ka2": 4096, "kb2": 1024, "latency": 0}
fullscale = {"code": lambda b: 2 ** (b.bits - 1)}


def reset(b):
    if b.latency < 0 or b.latency != int(b.latency):
        raise ValueError(f"dlf: latency = {b.latency}: use an integer >= 0 (reference cycles)")
    b.integ = 0.0
    b.pipe = deque([0.0] * int(b.latency))     # an idle filter's code until the first one comes through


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
    b.pipe.append(min(max(code, -top), top - 1 / scale))
    return b.pipe.popleft()                    # the code of cycle k - latency (latency = 0: this cycle's)
